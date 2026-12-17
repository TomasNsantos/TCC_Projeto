"""Testes em escala mínima de `scripts/ablacao_c1_c7_m2.py`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.ablacao_c1_c7_m2 as abl
import scripts.features_agregadas_grid_completo as features_script
import scripts.rodar_m2_grid_completo as rodar_m2_script
from scripts.gerar_dataset_escala import escalar_stub
from scripts.gerar_dataset_producao_v4 import rodar_grade
from scripts.gerar_dataset_v5 import montar_populacionais_v5
from src.pipeline.config import GradeFatorial
from src.pipeline.geracao import gerar_par_de_classes_real

_N_JANELAS_TESTE = 20
_COLUNAS_REAIS = (
    ["classe", "window_id"]
    + [f"fonte_a_{i}" for i in range(3)]
    + [f"fonte_b_{i}" for i in range(2)]
    + [f"fonte_c_{i}" for i in range(2)]
    + list(abl._COLUNAS_CRUZADAS)
)


@pytest.fixture
def diretorio_features_pequeno(tmp_path, monkeypatch) -> Path:
    grade = GradeFatorial(g=["pool"], pi=[0.0, 0.5], delta_t=[0.0], recompensa=[1.0], rho=[0.5], beta=[1], seeds=[1])
    dataset = tmp_path / "dataset"
    rodar_grade(grade, dataset, str(tmp_path / "manifesto.db"), tmp_path / "mlflow.db",
                n_jobs=1, n_janelas_por_classe=_N_JANELAS_TESTE)
    saida = tmp_path / "features_agregadas_t"
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: saida)
    features_script.main(dataset)
    monkeypatch.setattr(abl, "_diretorio_saida_para", lambda _: tmp_path / "ablacao_t")
    return saida


def test_classificar_colunas_sem_coluna_orfa_e_exclui_rotulo_e_id() -> None:
    mapa = abl.classificar_colunas(_COLUNAS_REAIS)
    assert "classe" not in mapa and "window_id" not in mapa
    assert set(mapa) == set(_COLUNAS_REAIS) - {"classe", "window_id"}
    assert set(mapa.values()) == {"A", "B", "C", "cruzada"}


def test_classificar_colunas_falha_com_coluna_nova() -> None:
    with pytest.raises(SystemExit, match="coluna_nova"):
        abl.classificar_colunas(_COLUNAS_REAIS + ["coluna_nova"])


def test_configuracoes_e_c4_difere_de_c4_legado() -> None:
    cfg = abl.montar_configuracoes(abl.classificar_colunas(_COLUNAS_REAIS))
    assert set(cfg["C4"]).isdisjoint(abl._COLUNAS_CRUZADAS)
    assert set(cfg["C4_legado"]) == set(cfg["C4"]) | set(abl._COLUNAS_CRUZADAS)
    assert set(cfg["C4_legado"]) == set(cfg["C7"]) - set(cfg["C3"])
    assert len(cfg["C7"]) == len(_COLUNAS_REAIS) - 2


def test_diretorio_inexistente_ou_sem_parquet_levanta_systemexit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(abl, "_diretorio_saida_para", lambda _: tmp_path / "saida")
    with pytest.raises(SystemExit):
        abl.main(tmp_path / "nao_existe")
    vazio = tmp_path / "vazio"
    vazio.mkdir()
    with pytest.raises(SystemExit):
        abl.main(vazio)


def test_recusa_sobrescrita_antes_de_treinar(tmp_path, monkeypatch) -> None:
    saida = tmp_path / "saida"
    saida.mkdir()
    (saida / "metricas_c1_c7.csv").write_text("x", encoding="utf-8")
    monkeypatch.setattr(abl, "_diretorio_saida_para", lambda _: saida)

    def _nao_deve_treinar(*a, **k):
        raise AssertionError("treinou antes da recusa")

    monkeypatch.setattr(abl, "treinar_xgboost", _nao_deve_treinar)
    with pytest.raises(SystemExit, match="sobrescrever"):
        abl.main(tmp_path / "qualquer")


def test_mcnemar_exato_a_mao() -> None:
    assert abl.mcnemar_exato(5, 1) == pytest.approx(0.21875)
    assert abl.mcnemar_exato(0, 0) == 1.0


def test_resolver_pi_usa_isclose() -> None:
    assert abl.resolver_pi(np.array([0.0, 0.75 + 1e-12]), 0.75) == pytest.approx(0.75)
    assert abl.resolver_pi(np.array([0.0, 0.5]), 0.9) is None


def test_estrato_sem_positivos_da_nan() -> None:
    m = abl.metricas_binarias(np.zeros(4), np.array([0, 1, 0, 0]), np.array([0.1, 0.9, 0.2, 0.3]))
    assert np.isnan(m["recall"]) and np.isnan(m["f1"]) and np.isnan(m["auroc"])
    assert m["fpr"] == pytest.approx(0.25)


def test_empate_de_f1_nao_conta_como_maior() -> None:
    y = np.array([1, 1, 0, 0])
    pred = {n: y.copy() for n in (*abl.ISOLADAS, "C7")}
    proba = {n: y.astype(float) for n in pred}
    r = abl.comparar_c7(y, pred, proba)
    assert r["delta_f1"] == 0 and r["b"] == 0 and r["c"] == 0 and r["p"] == 1.0
    assert abl.avaliar_criterio([{"delta_f1": 0.0, "p": 1.0}] * 4) == "NÃO ATENDIDO"
    assert abl.avaliar_criterio([{"delta_f1": 0.1, "p": 0.001}] * 3) == "NÃO AVALIÁVEL"
    assert abl.avaliar_criterio([{"delta_f1": 0.1, "p": 0.001}] * 4) == "ATENDIDO"


def test_deduplicacao_duas_linhas_identicas_contam_uma_vez() -> None:
    x = pd.DataFrame({"a": [1.0, 1.0, 2.0, 1.0], "b": [np.nan, np.nan, 3.0, np.nan]})
    y = np.array([1, 1, 0, 0])  # linha 3 tem mesmo vetor das 0/1 mas y diferente
    unicos = abl.mascara_dedup(abl.hash_linhas(x), y)
    assert unicos.tolist() == [True, False, True, True]
    assert int(unicos.sum()) == 3


def test_relatorio_vazamento_e_duplicatas() -> None:
    md = pd.DataFrame({"grupo": ["negativa", "negativa", "positiva_ativa"], "pi": [0.5, 0.5, 0.5]})
    h_teste = np.array([1, 1, 7], dtype=np.uint64)
    h_treino = np.array([1, 9], dtype=np.uint64)
    vaz = abl.relatorio_vazamento(h_teste, h_treino, md).set_index("grupo")
    assert vaz.loc["negativa", "fracao_no_treino"] == 1.0
    assert vaz.loc["positiva_ativa", "fracao_no_treino"] == 0.0
    dup = abl.relatorio_duplicatas(h_teste, md).set_index("grupo")
    assert dup.loc["negativa", "n_duplicadas"] == 2 and dup.loc["positiva_ativa", "n_duplicadas"] == 0


def test_ponta_a_ponta_dataset_pequeno(diretorio_features_pequeno, tmp_path, capsys) -> None:
    abl.main(diretorio_features_pequeno)
    saida = capsys.readouterr().out
    pasta = tmp_path / "ablacao_t"
    for nome in ("metricas_c1_c7.csv", "mcnemar_c7_vs_melhor_isolada.csv", "mcnemar_dedup.csv",
                 "mapeamento_colunas.csv", "duplicatas_teste.csv", "vazamento_treino_teste.csv",
                 "descritivo_estrato_recompensa.csv", "descritivo_subgrupo.csv"):
        assert (pasta / nome).exists(), nome
    metricas = pd.read_csv(pasta / "metricas_c1_c7.csv")
    assert "C4_legado" in set(metricas["config"]) and set(metricas["config"]) >= {f"C{i}" for i in range(1, 8)}
    assert "NÃO AVALIÁVEL" in saida  # só π=0,5 e 0,0 no dataset pequeno
    assert "SENSIBILIDADE" in saida and "VAZAMENTO" in saida
    with pytest.raises(SystemExit):  # segunda execução recusa sem --sobrescrever
        abl.main(diretorio_features_pequeno)
    abl.main(diretorio_features_pequeno, sobrescrever=True)


# ---------------------------------------------------------------------------
# Fonte C da v5
# ---------------------------------------------------------------------------

_COLUNAS_V5 = [c for c in _COLUNAS_REAIS if not c.startswith("fonte_c_")] + [
    "fonte_c_max_desvio_ref_boa", "fonte_c_variacao_total_ref_boa",
    "fonte_c_max_desvio_ref_ruim", "fonte_c_variacao_total_ref_ruim",
    "fonte_c_antiga_media", "fonte_c_antiga_std",
]


@pytest.mark.parametrize("referencia", ["boa", "ruim"])
def test_v5_usa_uma_so_referencia_e_isola_a_antiga(referencia: str) -> None:
    cfg = abl.montar_configuracoes(abl.classificar_colunas(_COLUNAS_V5), referencia)
    nova = {f"fonte_c_max_desvio_ref_{referencia}", f"fonte_c_variacao_total_ref_{referencia}"}
    for nome in ("C3", "C5", "C6", "C7"):
        assert {c for c in cfg[nome] if c.startswith("fonte_c_")} == nova
    assert cfg["C3_antiga"] == ["fonte_c_antiga_media", "fonte_c_antiga_std"]
    assert "C3_antiga" not in abl.ISOLADAS and "C3_antiga" in abl.NOME_DESCRITIVAS
    assert abl.melhor_isolada({"C1": 0.1, "C3_antiga": 0.9}) == ("C1", 0.1)


def test_v4_nao_tem_c3_antiga_e_mistura_e_recusada() -> None:
    assert "C3_antiga" not in abl.montar_configuracoes(abl.classificar_colunas(_COLUNAS_REAIS))
    with pytest.raises(SystemExit, match="misturam"):
        abl.classificar_colunas(_COLUNAS_V5 + ["fonte_c_media"])


def test_v4_recusa_referencia_explicita(diretorio_features_pequeno) -> None:
    with pytest.raises(SystemExit, match="só vale para features da v5"):
        abl.main(diretorio_features_pequeno, referencia="ruim")


def test_ponta_a_ponta_v5(tmp_path, monkeypatch, capsys) -> None:
    dataset = tmp_path / "dataset"
    for pi in (0.0, 0.5):
        gerar_par_de_classes_real(
            {"g": "pool", "pi": pi, "delta_t": 24.0, "recompensa": 0.5, "rho": 0.5, "beta": 1}, seed=1,
            n_janelas=_N_JANELAS_TESTE, populacionais=montar_populacionais_v5("v5"), stub_geracao=escalar_stub(1),
            diretorio_output=dataset,
        )
    entrada = tmp_path / "features_agregadas_v5t"
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: entrada)
    monkeypatch.setattr(abl, "_diretorio_saida_para", lambda _: tmp_path / "ablacao_v5t")
    features_script.main(dataset, sigma_ruim=0.1)
    parametros = json.loads((entrada / "parametros_referencia.json").read_text(encoding="utf-8"))
    assert parametros["sigma"] == {"boa": 0.035, "ruim": 0.1} and parametros["kappa"]["ruim"] == pytest.approx(15.0)

    abl.main(entrada)
    abl.main(entrada, referencia="ruim")
    saida = capsys.readouterr().out
    assert "não o critério da v5" in saida and "vetor de 23 features" in saida
    tabelas = {}
    for pasta in ("ablacao_v5t", "ablacao_v5t_ref_ruim"):
        metricas = pd.read_csv(tmp_path / pasta / "metricas_c1_c7.csv")
        assert metricas.loc[metricas["config"] == "C3_antiga", "descritivo"].all()
        tabelas[pasta] = metricas.set_index(["config", "pi"])["auroc"]
    boa, ruim = tabelas.values()
    for nome in ("C1", "C2", "C4", "C4_legado", "C3_antiga"):  # não dependem da referência
        pd.testing.assert_series_equal(boa[nome], ruim[nome])

    with pytest.raises(SystemExit, match="ablacao_c1_c7_m2"):
        rodar_m2_script.main(entrada)


def test_features_recusa_pasta_que_mistura_versoes(tmp_path, monkeypatch) -> None:
    for versao, pi in (("v4", 0.0), ("v5", 0.5)):
        gerar_par_de_classes_real(
            {"g": "pool", "pi": pi, "delta_t": 24.0, "recompensa": 0.5, "rho": 0.5, "beta": 1}, seed=1, n_janelas=2,
            populacionais=montar_populacionais_v5(versao), stub_geracao=escalar_stub(1), diretorio_output=tmp_path / "d",
        )
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: tmp_path / "saida")
    with pytest.raises(SystemExit, match="mistura"):
        features_script.main(tmp_path / "d")
    assert not (tmp_path / "saida").exists()
