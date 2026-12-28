"""Testes de ``scripts/split_entre_cenarios_v5.py``, com features sintéticas."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.avaliar_v5 as avaliar_script
import scripts.split_entre_cenarios_v5 as script
from scripts.features_agregadas_grid_completo import NOME_METADATA_DATASET
from src.pipeline.storage import calcular_split

_PIS = (0.0, 0.5, 0.75, 0.9, 0.95)
_NIVEIS = (0.5, 1.0, 1.5), (0.0, 0.5, 1.0)
_CENARIO = {"modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": "leitura_unica",
            "escala": 1, "escala_fundo_b": 1}
_N_JANELAS = 40
_CONFIGS = [*(f"C{i}" for i in range(1, 8)), "C4_legado", "C3_antiga"]


def _metadados() -> pd.DataFrame:
    linhas = [
        {"classe": classe, "window_id": w, "split": calcular_split(w, _N_JANELAS), "g": "pool", "pi": pi, "delta_t": 24.0,
         "recompensa": r, "rho": rho, "beta": 1, "seed": 1,
         "grupo": "negativa" if classe == "negativa" else
                  "positiva_inativa" if r == 0.5 and w % 2 else "positiva_ativa"}
        for pi, r, rho, classe, w in itertools.product(_PIS, *_NIVEIS, ("positiva", "negativa"), range(_N_JANELAS))
    ]
    return pd.DataFrame(linhas)


@pytest.fixture(scope="module")
def md() -> pd.DataFrame:
    return _metadados()


@pytest.fixture(scope="module")
def pastas(md: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Features e avaliação confirmatória, esta feita pelo próprio ``avaliar``.
    Na Fonte A, o sinal de recompensa 0,5 é o oposto dos outros níveis: quem não
    a viu no treino erra nela."""
    raiz = tmp_path_factory.mktemp("split")
    entrada, avaliacao = raiz / "features_agregadas_mini", raiz / "avaliacao"
    entrada.mkdir()
    rng = np.random.default_rng(0)
    positiva = (md["classe"] == "positiva").to_numpy()
    sinal = np.where(md["recompensa"] == 0.5, -4.0, 4.0) * positiva

    def ruido() -> np.ndarray:
        return rng.normal(size=len(md))

    features = pd.DataFrame({
        "classe": md["classe"], "window_id": md["window_id"],
        "fonte_a_volume_total": sinal + ruido(), "fonte_a_iet_media": ruido(), "fonte_b_iet_media": positiva + ruido(),
        "tau_kendall_ab": ruido(), "fonte_c_max_desvio_ref_boa": 0.5 * positiva + ruido(),
        "fonte_c_max_desvio_ref_ruim": ruido(), "fonte_c_antiga_media": positiva + ruido(),
    })
    features.to_parquet(entrada / "features.parquet")
    md.to_parquet(entrada / "metadados.parquet")
    (entrada / NOME_METADATA_DATASET).write_text(json.dumps(_CENARIO), encoding="utf-8")
    avaliar_script.avaliar(entrada, avaliacao, n_bootstrap=2)
    return entrada, avaliacao


@pytest.fixture(autouse=True)
def _repositorio_limpo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "_git_commit_atual", lambda: "abc")
    monkeypatch.setattr(script, "_git_dirty", lambda: False)


@pytest.fixture
def treinos(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Linhas de treino e validação de cada modelo treinado."""
    registrados = []
    original = script._treinar

    def espiao(x, y, treino, validacao, colunas):
        registrados.append((treino, validacao))
        return original(x, y, treino, validacao, colunas)

    monkeypatch.setattr(script, "_treinar", espiao)
    return registrados


@pytest.fixture(scope="module")
def execucao(pastas: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory):
    saida = tmp_path_factory.mktemp("saida") / "nova"
    treinos: list[tuple[np.ndarray, np.ndarray]] = []
    original = script._treinar

    def espiao(x, y, treino, validacao, colunas):
        treinos.append((treino, validacao))
        return original(x, y, treino, validacao, colunas)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(script, "_git_commit_atual", lambda: "abc")
        mp.setattr(script, "_git_dirty", lambda: False)
        mp.setattr(script, "_treinar", espiao)
        script.executar(*pastas, saida, n_jobs=1, n_bootstrap=20)
    return saida, treinos


# --- partições -------------------------------------------------------------


def _celulas(md: pd.DataFrame, mascara: np.ndarray) -> set[tuple[float, float]]:
    return set(md.loc[mascara, ["recompensa", "rho"]].itertuples(index=False, name=None))


def test_as_6_particoes_excluem_3_celulas_cada(md: pd.DataFrame) -> None:
    assert script.PARTICOES == (("recompensa", 0.5), ("recompensa", 1.0), ("recompensa", 1.5),
                                ("rho", 0.0), ("rho", 0.5), ("rho", 1.0))
    todas = set(itertools.product(*_NIVEIS))
    for eixo, nivel in script.PARTICOES:
        m = script.mascaras_fora(md, eixo, nivel)
        excluidas = {c for c in todas if c[0 if eixo == "recompensa" else 1] == nivel}
        assert len(excluidas) == 3
        assert _celulas(md, m.teste) == excluidas
        assert _celulas(md, m.treino) == _celulas(md, m.validacao) == todas - excluidas
        for mascara, split in zip(m, ("train", "val", "test")):
            assert set(md.loc[mascara, "split"]) == {split}


def test_particao_recusa_grade_com_celula_faltando(md: pd.DataFrame) -> None:
    incompleta = md[(md["recompensa"] != 0.5) | (md["rho"] != 0.0)]
    with pytest.raises(SystemExit, match="3 de 9"):
        script.mascaras_fora(incompleta, "recompensa", 0.5)


def test_controle_tem_todas_as_celulas_e_dois_tercos_das_janelas(md: pd.DataFrame) -> None:
    m, ref = script.mascaras_controle(md), script.mascaras_referencia(md)
    for nome in ("treino", "validacao"):
        mascara, completa = getattr(m, nome), getattr(ref, nome)
        assert len(_celulas(md, mascara)) == 9
        assert (md.loc[mascara, "window_id"] % 3 != 0).all()
        assert (md.loc[completa & ~mascara, "window_id"] % 3 == 0).all()
    assert (m.teste == ref.teste).all()


def test_linhas_usadas_em_cada_treino(execucao, md: pd.DataFrame) -> None:
    _, treinos = execucao
    esperadas = [script.mascaras_referencia(md), script.mascaras_controle(md),
                 *(script.mascaras_fora(md, *p) for p in script.PARTICOES)]
    assert len(treinos) == 72
    for i, (treino, validacao) in enumerate(treinos):
        m = esperadas[i // len(_CONFIGS)]
        assert (treino == m.treino).all() and (validacao == m.validacao).all()


# --- trava -----------------------------------------------------------------


def _estragar(avaliacao: Path, destino: Path, estrago) -> Path:
    destino.mkdir()
    estrago(pd.read_csv(avaliacao / "secundarias.csv")).to_csv(destino / "secundarias.csv", index=False)
    return destino


def _somar(valor: float):
    def estrago(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[7, "ap_teste"] += valor
        return df
    return estrago


@pytest.mark.parametrize("estrago", [
    _somar(2e-6), _somar(-2e-6), _somar(float("nan")), lambda df: df.drop(index=7),
    lambda df: pd.concat([df, df.iloc[[7]]]),
], ids=["maior", "menor", "nan", "linha_faltando", "linha_duplicada"])
def test_trava_aborta_antes_de_outro_treino(pastas, tmp_path: Path, treinos, estrago) -> None:
    entrada, avaliacao = pastas
    with pytest.raises(SystemExit, match="1 de 45 linhas"):
        script.executar(entrada, _estragar(avaliacao, tmp_path / "av", estrago), tmp_path / "saida", 1, 2)
    assert len(treinos) == len(_CONFIGS)  # só a referência
    assert not (tmp_path / "saida").exists()


def test_trava_tolera_1e_6_e_pi_aproximado() -> None:
    ref = pd.DataFrame({"config": ["C1"], "pi": [0.9], "ap_teste": [0.5]})
    confirmatorio = pd.DataFrame({"config": ["C1", "C2"], "pi": [0.9 + 1e-12, 0.9], "ap_teste": [0.5 + 5e-7, 0.1]})
    assert script.conferir_trava(ref, confirmatorio)["ok"].all()


def test_trava_reproduz_o_confirmatorio(execucao) -> None:
    trava = pd.read_csv(execucao[0] / "trava.csv")
    assert len(trava) == 45 and trava["ok"].all()


# --- medidas ---------------------------------------------------------------


def _nivel(seed: int = 0) -> tuple[np.ndarray, dict, pd.DataFrame, dict]:
    """Um nível de π, partição recompensa = 0,5, com escores de puro ruído."""
    md = _metadados().query("pi == 0.5").reset_index(drop=True)
    y = (md["classe"] == "positiva").to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    escores = {m: {c: rng.random(len(md)) for c in _CONFIGS} for m in script.MODELOS}
    mascaras = {"referencia": script.mascaras_referencia(md), "controle": script.mascaras_controle(md),
                "fora": script.mascaras_fora(md, "recompensa", 0.5)}
    return y, escores, md, mascaras


def test_melhor_isolada_so_entre_c1_c2_e_c3() -> None:
    y, escores, md, mascaras = _nivel()
    fora, teste = escores["fora"], mascaras["fora"].teste
    fora["C2"] = np.where(teste, fora["C2"] + 0.8 * y, fora["C2"])  # a melhor só no teste
    fora["C3"] = np.where(teste, fora["C3"], fora["C3"] + 0.8 * y)  # a melhor só na validação
    fora["C7"], fora["C3_antiga"] = y.astype(float), y.astype(float)
    escores["referencia"]["C1"] = y.astype(float)  # outro modelo não pode influir
    aps, _, _, ganhos = script.medir_nivel(y, escores, md, mascaras)
    ap = {(l["modelo"], l["config"]): l["ap_teste"] for l in aps}
    assert max(("C1", "C2", "C3"), key=lambda c: ap["fora", c]) == "C2"
    assert {l["isolada_escolhida_em"]: l["melhor_isolada"] for l, _ in ganhos} == {"teste": "C2", "validacao": "C3"}
    for linha, _ in ganhos:
        assert linha["ganho"] == ap["fora", "C7"] - ap["fora", linha["melhor_isolada"]]


def test_melhor_isolada_e_escolhida_por_pi_e_por_particao(execucao) -> None:
    ap = pd.read_csv(execucao[0] / "ap_por_config.csv")
    ganho = pd.read_csv(execucao[0] / "ganho_integracao.csv")
    chave = ["eixo", "nivel_excluido", "pi"]
    isoladas = ap[(ap["modelo"] == "fora") & ap["config"].isin(["C1", "C2", "C3"])]
    assert len(ganho) == 6 * 5 * 2
    for onde, coluna in (("teste", "ap_teste"), ("validacao", "ap_validacao")):
        esperada = isoladas.loc[isoladas.groupby(chave)[coluna].idxmax()].set_index(chave)["config"]
        obtida = ganho[ganho["isolada_escolhida_em"] == onde].set_index(chave)["melhor_isolada"]
        pd.testing.assert_series_equal(obtida.sort_index(), esperada.sort_index(), check_names=False)
    no_teste = ganho[ganho["isolada_escolhida_em"] == "teste"]
    # os dados sintéticos têm escolhas diferentes, senão o teste acima não provaria nada
    assert (no_teste.groupby(["eixo", "nivel_excluido"])["melhor_isolada"].nunique() > 1).any()
    assert (no_teste.groupby("pi")["melhor_isolada"].nunique() > 1).any()


def test_queda_positiva_quando_fora_e_pior() -> None:
    y, escores, md, mascaras = _nivel()
    escores["referencia"]["C1"] = escores["referencia"]["C1"] + 2.0 * y
    escores["controle"]["C1"] = escores["controle"]["C1"] + 0.7 * y
    escores["fora"]["C2"] = escores["fora"]["C2"] + 2.0 * y  # aqui "fora" é melhor
    _, _, quedas, _ = script.medir_nivel(y, escores, md, mascaras)
    linhas = {(l["comparacao"], l["config"]): l for l in script._com_ic(quedas, 200, 1)}
    for comparacao in ("referencia_menos_fora", "controle_menos_fora"):
        assert linhas[comparacao, "C1"]["queda"] > 0 and linhas[comparacao, "C1"]["ic_inferior"] > 0
        assert linhas[comparacao, "C2"]["queda"] < 0 and linhas[comparacao, "C2"]["ic_superior"] < 0


def test_queda_positiva_com_modelos_treinados(execucao) -> None:
    """A recompensa 0,5 tem o sinal da Fonte A invertido: não vê-la no treino custa caro."""
    quedas = pd.read_csv(execucao[0] / "quedas.csv")
    c1 = quedas[(quedas["eixo"] == "recompensa") & (quedas["nivel_excluido"] == 0.5) & (quedas["config"] == "C1")]
    assert len(c1) == 10 and (c1["queda"] > 0.3).all() and (c1["ic_inferior"] > 0).all()


def test_limiar_vem_da_validacao_do_proprio_modelo_e_recall_ausente_e_nan() -> None:
    y, escores, md, mascaras = _nivel()
    _, operacao, _, _ = script.medir_nivel(y, escores, md, mascaras)
    for linha in operacao:
        e, val = escores[linha["modelo"]][linha["config"]], mascaras[linha["modelo"]].validacao
        assert linha["limiar"] == script.limiar_fpr(e[val & (y == 0)], 0.01)
        assert not np.isnan(linha["recall_positiva_inativa"])
    mascaras["fora"] = script.mascaras_fora(md, "recompensa", 1.0)
    aps, operacao, _, _ = script.medir_nivel(y, escores, md, mascaras)
    assert all(np.isnan(l["recall_positiva_inativa"]) and l["recall_positiva_ativa"] >= 0 for l in operacao)
    assert all(l["n_positiva_inativa"] == 0 for l in aps)


# --- saídas ----------------------------------------------------------------


def test_ap_por_config_tem_os_tres_modelos_nas_mesmas_janelas(execucao, md: pd.DataFrame) -> None:
    ap = pd.read_csv(execucao[0] / "ap_por_config.csv")
    contagens = ["n_positiva_ativa", "n_positiva_inativa", "n_negativa"]
    assert len(ap) == 6 * 5 * 3 * 9
    por_linha = ap.groupby(["eixo", "nivel_excluido", "pi"])
    assert (por_linha[["modelo", "config"]].nunique() == [3, 9]).all().all()
    assert (por_linha[contagens].nunique() == 1).all().all()
    for (eixo, nivel, pi), linhas in por_linha:
        teste = md[(md["split"] == "test") & (md[eixo] == nivel) & (md["pi"] == pi)]["grupo"].value_counts()
        assert linhas[contagens].iloc[0].tolist() == [teste.get(c[2:], 0) for c in contagens]


def test_saidas_batem_com_as_ap(execucao) -> None:
    saida, _ = execucao
    chave = ["eixo", "nivel_excluido", "pi", "config"]
    ap = pd.read_csv(saida / "ap_por_config.csv").pivot(index=chave, columns="modelo", values="ap_teste")
    quedas = pd.read_csv(saida / "quedas.csv")
    assert len(quedas) == 6 * 5 * 9 * 2
    for modelo in ("referencia", "controle"):
        obtida = quedas[quedas["comparacao"] == f"{modelo}_menos_fora"].set_index(chave)["queda"].sort_index()
        np.testing.assert_allclose(obtida, (ap[modelo] - ap["fora"]).sort_index(), atol=1e-12)
    assert len(pd.read_csv(saida / "ponto_de_operacao.csv")) == 6 * 5 * 3 * 9
    assert len(pd.read_csv(saida / "portao.csv")) == 6


def test_parametros_e_ausencia_de_criterio(execucao) -> None:
    saida, _ = execucao
    registro = json.loads((saida / "parametros.json").read_text(encoding="utf-8"))
    assert registro["papel"] == "descritivo" and registro["git_commit"] == "abc"
    assert len(registro["particoes"]) == 6 and set(registro["configuracoes"]) == set(_CONFIGS)
    assert len(registro["melhor_iteracao"]) == 8 and {"versoes", "data", "duracoes_s"} <= set(registro)
    for csv in saida.glob("*.csv"):
        assert not {"delta_minimo", "categoria", "regra", "rotulo"} & set(pd.read_csv(csv).columns)


def test_n_jobs_nao_muda_o_resultado() -> None:
    _, _, quedas, ganhos = script.medir_nivel(*_nivel())
    assert script._com_ic([*quedas[:3], *ganhos], 20, 1) == script._com_ic([*quedas[:3], *ganhos], 20, 2)


# --- recusas ---------------------------------------------------------------


def test_nunca_sobrescreve(pastas, tmp_path: Path, treinos) -> None:
    (tmp_path / "saida").mkdir()
    with pytest.raises(SystemExit, match="nunca sobrescreve"):
        script.executar(*pastas, tmp_path / "saida")
    assert not treinos and not list((tmp_path / "saida").iterdir())


@pytest.mark.parametrize("campos, mensagem", [
    ({"modo": "piloto"}, "piloto"),
    ({"status": "em_andamento"}, "concluída"),
    ({"versao_sementes": "v4"}, "da v5"),
    ({"modo_fonte_b": "por_desembolso"}, "Só leitura única"),
    ({"escala_fundo_b": 0.1}, "Só leitura única"),
    ({"escala": 50, "escala_fundo_b": 50}, "Só leitura única"),
])
def test_recusa_cenario(tmp_path: Path, campos: dict, mensagem: str) -> None:
    (tmp_path / NOME_METADATA_DATASET).write_text(json.dumps(_CENARIO | campos), encoding="utf-8")
    with pytest.raises(SystemExit, match=mensagem):
        script.executar(tmp_path, tmp_path, tmp_path / "saida")


@pytest.mark.parametrize("nome, valor", [("_git_dirty", True), ("_git_commit_atual", "desconhecido")])
def test_recusa_repositorio(pastas, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nome: str, valor) -> None:
    monkeypatch.setattr(script, nome, lambda: valor)
    with pytest.raises(SystemExit, match="mudanças locais"):
        script.executar(*pastas, tmp_path / "saida")


def test_recusa_sem_avaliacao_confirmatoria(pastas, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="secundarias.csv ausente"):
        script.executar(pastas[0], tmp_path, tmp_path / "saida")


def test_main_usa_as_pastas_padrao(monkeypatch: pytest.MonkeyPatch) -> None:
    chamadas = []
    monkeypatch.setattr(script, "executar", lambda *a: chamadas.append(a))
    entrada = Path("output/features_agregadas_v5_leitura_unica_A1_B1")
    script.main(["--diretorio-entrada", str(entrada)])
    assert chamadas == [(entrada, Path("output/avaliacao_v5_leitura_unica_A1_B1_ref_boa_delta_teto_ic_98.75"),
                         Path("output/split_cenarios_v5_leitura_unica_A1_B1"), 4)]
