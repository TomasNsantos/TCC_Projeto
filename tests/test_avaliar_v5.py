"""Execução da avaliação da v5. Os testes com dados do gerador só conferem
arquivos e colunas: nenhum valor de desempenho é verificado nem impresso."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.avaliar_v5 as script
import scripts.features_agregadas_grid_completo as features_script
from scripts.gerar_dataset_escala import escalar_stub
from scripts.gerar_dataset_v5 import montar_grade_v5, montar_populacionais_v5
from src.pipeline.config import expandir_grade
from src.pipeline.geracao import gerar_par_de_classes_real

_PIS = (0.0, 0.5, 0.75, 0.9, 0.95)
_CENARIO = {"modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": "leitura_unica",
            "escala": 1, "escala_fundo_b": 1}
_PARAMETROS = {"referencia_fonte_c": "boa", "modo_delta": "teto", "nivel_ic": 0.9875, "n_bootstrap": 2000,
               "semente_bootstrap": script.SEMENTE_BOOTSTRAP}
_SIGMAS = {"boa": 0.035, "ruim": 0.07}


@pytest.fixture(scope="module")
def pasta_features(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """2 sementes × 5 níveis de π × 20 janelas por classe, pelo caminho real:
    geração e script de features."""
    raiz = tmp_path_factory.mktemp("v5")
    dataset, saida = raiz / "dataset_producao_mini", raiz / "features_agregadas_mini"
    dataset.mkdir()
    for seed in (1, 2):
        for pi in _PIS:
            r = gerar_par_de_classes_real(
                {"g": "pool", "pi": pi, "delta_t": 24.0, "recompensa": 0.5, "rho": 0.5, "beta": 1}, seed=seed,
                n_janelas=20, populacionais=montar_populacionais_v5("v5", "leitura_unica"),
                stub_geracao=escalar_stub(1), diretorio_output=dataset)
            assert r["n_janelas_falha"] == 0
    (dataset / "METADATA.json").write_text(json.dumps(_CENARIO), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(features_script, "_diretorio_saida_para", lambda _: saida)
        features_script.main(dataset)
    return saida


@pytest.fixture(scope="module")
def pasta_saida(pasta_features: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    saida = tmp_path_factory.mktemp("avaliacao") / "nova"
    script.avaliar(pasta_features, saida, n_bootstrap=20)
    return saida


# --- (j) ponta a ponta -----------------------------------------------------

_ID = {"modo_fonte_b", "escala", "escala_fundo_b", "referencia_fonte_c"}


@pytest.mark.parametrize("arquivo, n_linhas, colunas", [
    ("principal", 5, _ID | {"pi", "tipo_pi", "melhor_isolada", "ap_best_validacao", "delta_minimo", "ap_c7_teste",
                            "ap_melhor_teste", "ap_c7_teste_1_1", "ap_melhor_teste_1_1", "diferenca", "ic_inferior",
                            "ic_superior", "categoria", "delta_fora_do_ic"}),
    ("regra_por_escala", 1, _ID | {"regra", "papel", "n_superior", "n_equivalente", "n_inferior", "n_inconclusivo"}),
    ("secundarias", 45, _ID | {"pi", "config", "descritiva", "ap_validacao", "ap_teste", "ap_teste_1_1", "auroc",
                               "f1", "recall_positiva_ativa", "recall_positiva_inativa"}),
    ("ponto_de_operacao", 90, _ID | {"pi", "config", "fpr_alvo", "limiar", "tpr", "fpr_realizada",
                                     "alarmes_falsos_por_1000", "precisao_prev_0.01", "precisao_prev_0.001"}),
    ("dispersao_por_semente", 10, _ID | {"seed", "pi", "melhor_isolada", "diferenca"}),
    ("portao", 6, {"verificacao", "n_linhas", "aborta"}),
])
def test_saidas_existem_com_as_colunas(pasta_saida: Path, arquivo: str, n_linhas: int, colunas: set[str]) -> None:
    df = pd.read_csv(pasta_saida / f"{arquivo}.csv")
    assert colunas <= set(df.columns)
    assert len(df) == n_linhas


def test_pi_zero_e_c3_antiga_ficam_fora_do_criterio(pasta_saida: Path) -> None:
    principal = pd.read_csv(pasta_saida / "principal.csv").set_index("pi")["tipo_pi"]
    assert principal[0.0] == "referencia" and (principal.drop(0.0) == "criterio").all()
    secundarias = pd.read_csv(pasta_saida / "secundarias.csv")
    assert set(secundarias.loc[secundarias["descritiva"], "config"]) == {"C4_legado", "C3_antiga"}
    assert set(secundarias["config"]) == {*(f"C{i}" for i in range(1, 8)), "C4_legado", "C3_antiga"}


# --- (i) JSON ---------------------------------------------------------------


def test_json_tem_todos_os_parametros_e_o_commit(pasta_saida: Path) -> None:
    registro = json.loads((pasta_saida / "parametros.json").read_text(encoding="utf-8"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert registro["git_commit"] == commit
    assert {k: registro[k] for k in _PARAMETROS} == {**_PARAMETROS, "n_bootstrap": 20}
    assert registro["estratos_bootstrap"] == ["classe", "seed", "recompensa", "rho"]
    assert registro["prevalencia_primaria"] == 0.01 and registro["prevalencias_operacao"] == [0.01, 0.001]
    assert registro["cenario"] == _CENARIO and registro["parametros_referencia"]["sigma"] == _SIGMAS
    assert {"eval_metric", "max_depth", "early_stopping_rounds"} <= set(registro["hiperparametros"])
    assert set(registro["melhor_iteracao"]) == set(registro["configuracoes"])
    assert registro["papel"] == "descritivo"
    assert {"B não é 2.000", "grade incompleta"} <= set(registro["motivos_descritivo"])


def test_papel_confirmatorio_so_com_todos_os_padroes() -> None:
    def motivos(cenario=None, parametros=None, sigmas=_SIGMAS, completa=True, commit="abc", sujo=False) -> list[str]:
        return script.motivos_descritivo(
            {**_CENARIO, **(cenario or {})}, {**_PARAMETROS, **(parametros or {})}, sigmas, completa, commit, sujo)

    assert motivos() == []
    assert motivos({"escala": 100, "escala_fundo_b": 100.0}) == []
    for desvio in (
        {"cenario": {"modo": "teste"}}, {"cenario": {"status": "em_andamento"}}, {"cenario": {"status": None}},
        {"cenario": {"modo_fonte_b": "por_desembolso"}}, {"cenario": {"versao_sementes": "v4"}},
        {"cenario": {"escala_fundo_b": 0.1}}, {"parametros": {"referencia_fonte_c": "ruim"}},
        {"parametros": {"modo_delta": "relativo"}}, {"parametros": {"nivel_ic": 0.95}},
        {"parametros": {"n_bootstrap": 100}}, {"parametros": {"semente_bootstrap": 1}},
        {"sigmas": None}, {"completa": False}, {"commit": "desconhecido"}, {"sujo": True},
    ):
        assert len(motivos(**desvio)) == 1, desvio


def test_grade_completa() -> None:
    linhas = [{**c, "classe": classe} for c in expandir_grade(montar_grade_v5()) for classe in ("positiva", "negativa")]
    md = pd.DataFrame(linhas)
    cheia = md.loc[md.index.repeat(1000)].reset_index(drop=True)
    assert script._grade_completa(cheia)
    assert not script._grade_completa(cheia.iloc[1:])
    assert not script._grade_completa(cheia[cheia["seed"] != 10])


# --- (f, g) o que sai da validação e o que sai do teste ---------------------


def _nivel_sintetico() -> tuple[np.ndarray, dict[str, np.ndarray], pd.DataFrame]:
    """200 janelas na validação e 200 no teste. C2 é a melhor isolada na
    validação e inútil no teste; C3_antiga é perfeita nas duas."""
    md = pd.DataFrame([
        {"classe": c, "seed": 1, "recompensa": 0.5, "rho": 0.5, "window_id": w, "split": s,
         "grupo": "negativa" if c == "negativa" else "positiva_ativa" if w % 2 else "positiva_inativa"}
        for s in ("val", "test") for c in ("negativa", "positiva") for w in range(100)
    ])
    y = (md["classe"] == "positiva").to_numpy().astype(int)
    val = (md["split"] == "val").to_numpy()
    ruido = np.random.default_rng(3).random((4, len(md)))
    escores = {
        "C1": ruido[0] + 0.5 * y, "C2": np.where(val, ruido[1] + 0.95 * y, ruido[1]), "C3": ruido[2],
        "C7": ruido[3] + 0.8 * y, "C3_antiga": y.astype(float),
    }
    return y, escores, md


def test_melhor_isolada_e_delta_saem_da_validacao() -> None:
    y, escores, md = _nivel_sintetico()
    parametros = {**_PARAMETROS, "n_bootstrap": 50}
    principal, secundarias, _ = script.avaliar_nivel(y, escores, md, parametros)
    sec = {linha["config"]: linha for linha in secundarias}
    assert sec["C1"]["ap_teste"] > sec["C2"]["ap_teste"]  # no teste, a escolha seria C1
    assert principal["melhor_isolada"] == "C2"
    assert principal["ap_best_validacao"] == sec["C2"]["ap_validacao"]
    assert principal["delta_minimo"] == script.calcular_delta_minimo(sec["C2"]["ap_validacao"])
    assert principal["diferenca"] == pytest.approx(sec["C7"]["ap_teste"] - sec["C2"]["ap_teste"])


def test_limiar_de_fpr_sai_da_validacao_e_o_resultado_nao_depende_da_ordem() -> None:
    y, escores, md = _nivel_sintetico()
    parametros = {**_PARAMETROS, "n_bootstrap": 50}
    principal, _, operacao = script.avaliar_nivel(y, escores, md, parametros)

    teste_neg = (md["split"] == "test").to_numpy() & (y == 0)
    deslocados = {n: np.where(teste_neg, e + 10, e) for n, e in escores.items()}
    _, _, operacao_2 = script.avaliar_nivel(y, deslocados, md, parametros)
    assert [l["limiar"] for l in operacao] == [l["limiar"] for l in operacao_2]
    assert all(l["fpr_realizada"] == 1.0 and l["alarmes_falsos_por_1000"] == 1000 for l in operacao_2)

    perm = np.random.default_rng(4).permutation(len(md))
    principal_2, _, _ = script.avaliar_nivel(
        y[perm], {n: e[perm] for n, e in escores.items()}, md.iloc[perm].reset_index(drop=True), parametros)
    assert principal == principal_2


def test_recall_separado_por_grupo() -> None:
    y, escores, md = _nivel_sintetico()
    escores["C7"] = (md["grupo"] == "positiva_ativa").to_numpy().astype(float)
    _, secundarias, _ = script.avaliar_nivel(y, escores, md, {**_PARAMETROS, "n_bootstrap": 10})
    c7 = next(l for l in secundarias if l["config"] == "C7")
    assert (c7["recall_positiva_ativa"], c7["recall_positiva_inativa"], c7["recall"]) == (1.0, 0.0, 0.5)


# --- recusas ----------------------------------------------------------------


@pytest.fixture
def copia(pasta_features: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Cópia editável das features; treinar aqui seria um erro."""
    def proibido(*args, **kwargs):
        raise AssertionError("treinou apesar da recusa")

    monkeypatch.setattr(script, "treinar_xgboost", proibido)
    return Path(shutil.copytree(pasta_features, tmp_path / "features"))


def test_recusa_sobrescrever(copia: Path, tmp_path: Path) -> None:
    (tmp_path / "saida").mkdir()
    with pytest.raises(SystemExit, match="nunca sobrescreve"):
        script.avaliar(copia, tmp_path / "saida")


def test_recusa_sem_metadata(copia: Path, tmp_path: Path) -> None:
    (copia / "METADATA_dataset.json").unlink()
    with pytest.raises(SystemExit, match="ausente"):
        script.avaliar(copia, tmp_path / "saida")


@pytest.mark.parametrize("conteudo, mensagem", [({**_CENARIO, "modo": "piloto"}, "piloto"), ({"modo": "x"}, "não é da v5")])
def test_recusa_piloto_e_dataset_de_outra_rodada(copia: Path, tmp_path: Path, conteudo: dict, mensagem: str) -> None:
    (copia / "METADATA_dataset.json").write_text(json.dumps(conteudo), encoding="utf-8")
    with pytest.raises(SystemExit, match=mensagem):
        script.avaliar(copia, tmp_path / "saida")


def test_recusa_features_sem_a_fonte_c_nova(copia: Path, tmp_path: Path) -> None:
    f = pd.read_parquet(copia / "features.parquet")
    f = f.drop(columns=[c for c in f if c.startswith("fonte_c_")]).assign(fonte_c_media=0.2)
    f.to_parquet(copia / "features.parquet", index=False)
    with pytest.raises(SystemExit, match="não são da v5"):
        script.avaliar(copia, tmp_path / "saida")


def test_portao_aborta_antes_do_treino_e_reporta(copia: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    for nome in ("features", "metadados"):
        df = pd.read_parquet(copia / f"{nome}.parquet")
        df["window_id"] = df["window_id"].replace(19, 18)
        df.to_parquet(copia / f"{nome}.parquet", index=False)
    with pytest.raises(SystemExit, match="janela_repetida_no_mesmo_pi"):
        script.avaliar(copia, tmp_path / "saida")
    assert "teste_vetor_presente_no_treino" in capsys.readouterr().out
    assert not (tmp_path / "saida").exists()


def test_pasta_de_saida_padrao_distingue_as_analises() -> None:
    entrada = Path("output/features_agregadas_v5_x")
    pastas = {script.diretorio_saida_padrao(entrada, r, d, n).name
              for r in ("boa", "ruim") for d in ("teto", "relativo") for n in (0.9875, 0.95)}
    assert len(pastas) == 8 and "avaliacao_v5_x_ref_boa_delta_teto_ic_98.75" in pastas
