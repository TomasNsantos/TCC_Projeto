"""Testes de ``scripts/regressao_logistica_v5.py``, com features sintéticas."""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.avaliar_v5 as avaliar_script
import scripts.regressao_logistica_v5 as script
from scripts.features_agregadas_grid_completo import NOME_METADATA_DATASET
from src.pipeline.storage import calcular_split

_CENARIO = {"modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": "leitura_unica",
            "escala": 1, "escala_fundo_b": 1}
_N_JANELAS = 40
_IND_A, _IND_B, _IND_COORD = "ind_a_iet_indefinido", "ind_b_iet_indefinido", "ind_coordenacao_indefinida"


def _dados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features e metadados; ausentes nos três blocos e uma coluna constante."""
    md = pd.DataFrame([
        {"classe": classe, "window_id": w, "split": calcular_split(w, _N_JANELAS), "g": "pool", "pi": pi, "delta_t": 24.0,
         "recompensa": r, "rho": 0.5, "beta": 1, "seed": 1,
         "grupo": "negativa" if classe == "negativa" else
                  "positiva_inativa" if r == 0.5 and w % 2 else "positiva_ativa"}
        for pi, r, classe, w in itertools.product(
            (0.0, 0.5, 0.75, 0.9, 0.95), (0.5, 1.0), ("positiva", "negativa"), range(_N_JANELAS))
    ])
    rng = np.random.default_rng(0)
    positiva = (md["classe"] == "positiva").to_numpy()

    def ruido() -> np.ndarray:
        return rng.normal(size=len(md))

    a_vazia, b_vazia = rng.random(len(md)) < 0.1, rng.random(len(md)) < 0.1
    a_curta, b_curta = a_vazia | (rng.random(len(md)) < 0.2), b_vazia | (rng.random(len(md)) < 0.2)
    features = pd.DataFrame({
        "classe": md["classe"], "window_id": md["window_id"],
        "fonte_a_volume_total": np.where(a_vazia, np.nan, positiva + ruido()), "fonte_a_vazia": a_vazia,
        "fonte_a_iet_media": np.where(a_curta, np.nan, ruido()),
        "fonte_b_iet_media": np.where(b_curta, np.nan, positiva + ruido()), "fonte_b_vazia": b_vazia,
        "tau_kendall_ab": np.where(a_vazia | b_vazia, np.nan, ruido()),
        "fonte_c_max_desvio_ref_boa": 0.5 * positiva + ruido(), "fonte_c_max_desvio_ref_ruim": ruido(),
        "fonte_c_antiga_media": positiva + ruido(), "fonte_c_antiga_n_unidades": 5,
    })
    return features, md


def _gravar(pasta: Path, features: pd.DataFrame, md: pd.DataFrame, **campos) -> Path:
    pasta.mkdir()
    features.to_parquet(pasta / "features.parquet")
    md.to_parquet(pasta / "metadados.parquet")
    (pasta / NOME_METADATA_DATASET).write_text(json.dumps(_CENARIO | campos), encoding="utf-8")
    return pasta


@pytest.fixture(autouse=True)
def _repositorio_limpo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "_git_commit_atual", lambda: "abc")
    monkeypatch.setattr(script, "_git_dirty", lambda: False)


@pytest.fixture(scope="module")
def execucao(tmp_path_factory: pytest.TempPathFactory):
    """Execução completa, com as chamadas de ``avaliar_nivel`` e do treino."""
    raiz = tmp_path_factory.mktemp("logistica")
    entrada = _gravar(raiz / "features_agregadas_mini", *_dados())
    chamadas: dict[str, list] = {"nivel": [], "treino": []}
    nivel, treinar = script.avaliar_nivel, script.treinar_logistica

    def espiao_nivel(y, escores, md, parametros):
        chamadas["nivel"].append((y, escores, md, parametros))
        return nivel(y, escores, md, {**parametros, "n_bootstrap": 5})

    def espiao_treino(z, y, nome):
        chamadas["treino"].append((nome, z, y))
        return treinar(z, y, nome)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(script, "_git_commit_atual", lambda: "abc")
        mp.setattr(script, "_git_dirty", lambda: False)
        mp.setattr(script, "avaliar_nivel", espiao_nivel)
        mp.setattr(script, "treinar_logistica", espiao_treino)
        script.executar(entrada, raiz / "saida")
    return raiz, chamadas


def _registro(execucao) -> dict:
    return json.loads((execucao[0] / "saida" / "parametros.json").read_text(encoding="utf-8"))


# --- pré-processamento -----------------------------------------------------


def test_mediana_e_escala_nao_mudam_com_val_e_test(execucao, tmp_path: Path) -> None:
    features, md = _dados()
    fora = (md["split"] != "train").to_numpy()
    for coluna in ("fonte_a_volume_total", "fonte_b_iet_media", "fonte_c_max_desvio_ref_boa"):
        features.loc[fora, coluna] = features.loc[fora, coluna] * 50 + 1000
    script.executar(_gravar(tmp_path / "outra", features, md), tmp_path / "saida")
    outro = json.loads((tmp_path / "saida" / "parametros.json").read_text(encoding="utf-8"))
    original = _registro(execucao)
    assert outro["preprocessamento"] == original["preprocessamento"]
    assert outro["n_iter"] == original["n_iter"]
    antes, depois = (pd.read_csv(p / "secundarias.csv")["ap_teste"] for p in (execucao[0] / "saida", tmp_path / "saida"))
    assert not np.allclose(antes, depois)  # val e test mudaram de fato


def test_mediana_ignora_nan_e_e_a_do_treino(execucao) -> None:
    features, md = _dados()
    treino = (md["split"] == "train").to_numpy()
    p = _registro(execucao)["preprocessamento"]["C1"]["fonte_a_volume_total"]
    coluna = features.loc[treino, "fonte_a_volume_total"]
    imputada = coluna.fillna(np.nanmedian(coluna))
    assert p["mediana"] == pytest.approx(np.nanmedian(coluna))
    assert (p["media"], p["escala"]) == pytest.approx((imputada.mean(), imputada.std(ddof=0)))


def test_indicadores_so_nas_configuracoes_certas(execucao) -> None:
    colunas = {n: set(c) for n, c in _registro(execucao)["preprocessamento"].items()}
    esperado = {"C1": {_IND_A}, "C2": {_IND_B}, "C3": set(), "C4": {_IND_A, _IND_B}, "C5": {_IND_A}, "C6": {_IND_B},
                "C7": {_IND_A, _IND_B, _IND_COORD}, "C4_legado": {_IND_A, _IND_B, _IND_COORD}, "C3_antiga": set()}
    assert {n: {c for c in cs if c.startswith("ind_")} for n, cs in colunas.items()} == esperado
    configs = _registro(execucao)["configuracoes"]
    assert all(colunas[n] - esperado[n] == set(configs[n]) for n in configs)


def test_indicadores_marcam_os_nan_e_flags_viram_0_1() -> None:
    features, _ = _dados()
    x = features.drop(columns=["classe", "window_id"])
    saida = script.com_indicadores(x)
    for indicador, origem in ((_IND_A, "fonte_a_iet_media"), (_IND_B, "fonte_b_iet_media"), (_IND_COORD, "tau_kendall_ab")):
        assert (saida[indicador] == x[origem].isna()).all() and 0 < saida[indicador].mean() < 1
    assert set(saida["fonte_a_vazia"]) == {0.0, 1.0} and (saida.dtypes == float).all()
    assert not {_IND_A, _IND_B, _IND_COORD} & set(x.columns)  # a entrada não é alterada


def _linha(**valores) -> pd.DataFrame:
    base = {"fonte_a_volume_total": 1.0, "fonte_a_iet_media": 1.0, "fonte_a_vazia": False, "fonte_b_volume": 1.0,
            "fonte_b_iet_media": 1.0, "fonte_b_vazia": False, "tau_kendall_ab": 0.1, "correlacao_cruzada_maxima": 0.1,
            "fonte_c_max_desvio_ref_boa": 0.1}
    return pd.DataFrame([base, base | valores])


_NAN = float("nan")


@pytest.mark.parametrize("valores, coluna", [
    ({"fonte_a_volume_total": _NAN}, "fonte_a_volume_total"),
    ({"fonte_b_volume": _NAN, "fonte_a_iet_media": _NAN}, "fonte_b_volume"),  # só o indicador de A
    ({"fonte_b_volume": _NAN, "fonte_a_vazia": True}, "fonte_b_volume"),
    ({"fonte_a_volume_total": _NAN, "fonte_b_iet_media": _NAN}, "fonte_a_volume_total"),
    ({"fonte_a_volume_total": _NAN, "tau_kendall_ab": _NAN}, "fonte_a_volume_total"),
    ({"correlacao_cruzada_maxima": _NAN, "fonte_a_vazia": True, "fonte_a_iet_media": _NAN}, "correlacao_cruzada_maxima"),
    ({"fonte_c_max_desvio_ref_boa": _NAN, "fonte_a_vazia": True}, "fonte_c_max_desvio_ref_boa"),
])
def test_cobertura_e_por_bloco(valores: dict, coluna: str) -> None:
    with pytest.raises(SystemExit) as erro:
        script.com_indicadores(_linha(**valores))
    assert f"{{'{coluna}': 1}}" in str(erro.value)


@pytest.mark.parametrize("valores", [
    {"fonte_a_volume_total": _NAN, "fonte_a_iet_media": _NAN},
    {"fonte_a_volume_total": _NAN, "fonte_a_vazia": True},
    {"fonte_b_volume": _NAN, "fonte_b_vazia": True},
    {"correlacao_cruzada_maxima": _NAN, "tau_kendall_ab": _NAN},
])
def test_cobertura_aceita_o_proprio_bloco(valores: dict) -> None:
    script.com_indicadores(_linha(**valores))


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_nan_nao_coberto_aborta_a_execucao_em_qualquer_particao(tmp_path: Path, split: str) -> None:
    features, md = _dados()
    livre = (md["split"] == split) & features["fonte_b_iet_media"].notna()
    features["fonte_b_offset_primeiro_evento"] = 1.0
    features.loc[livre.idxmax(), "fonte_b_offset_primeiro_evento"] = np.nan
    with pytest.raises(SystemExit, match="fonte_b_offset_primeiro_evento"):
        script.executar(_gravar(tmp_path / "e", features, md), tmp_path / "saida")
    assert not (tmp_path / "saida").exists()


def test_coluna_constante_nao_gera_nan() -> None:
    x = pd.DataFrame({"constante": [5.0] * 4, "so_um_valor": [np.nan, 0.1, 0.1, np.nan], "varia": [0.0, 1.0, 2.0, 3.0]})
    z = script.ajustar_preprocessador(x).aplicar(x)
    assert np.isfinite(z).all() and (z[:, :2] == 0).all() and z[:, 2].std() == pytest.approx(1)


def test_coluna_toda_nan_no_treino_aborta() -> None:
    with pytest.raises(SystemExit, match="'b'"):
        script.ajustar_preprocessador(pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]}))


# --- modelo ----------------------------------------------------------------


def test_falta_de_convergencia_aborta(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(script, "HIPERPARAMETROS", script.HIPERPARAMETROS | {"max_iter": 1})
    with pytest.raises(SystemExit, match="C1: a regressão logística não convergiu"):
        script.executar(_gravar(tmp_path / "e", *_dados()), tmp_path / "saida")
    assert not (tmp_path / "saida").exists()


def test_modelo_e_l2_sem_aviso_e_com_os_hiperparametros_do_registro() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 3))
    y = (z[:, 0] + rng.normal(size=200) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modelo = script.treinar_logistica(z, y, "C1")
    p = modelo.get_params()
    assert (p["C"], p["l1_ratio"], p["solver"], p["max_iter"], p["tol"], p["class_weight"]) == (
        1.0, 0.0, "lbfgs", 5000, 1e-4, None)
    # condição de ótimo da perda logística com 0,5·||w||²: gradiente nulo
    gradiente = modelo.coef_[0] + z.T @ (modelo.predict_proba(z)[:, 1] - y)
    assert np.abs(gradiente).max() < 0.05


def test_treino_so_com_train(execucao) -> None:
    _, chamadas = execucao
    _, md = _dados()
    treino = md["split"] == "train"
    assert [n for n, _, _ in chamadas["treino"]] == [*(f"C{i}" for i in range(1, 8)), "C4_legado", "C3_antiga"]
    for _, z, y in chamadas["treino"]:
        assert len(z) == treino.sum() and (y == (md.loc[treino, "classe"] == "positiva")).all()
        assert np.abs(z.mean(axis=0)).max() < 1e-9


# --- avaliação e saídas ----------------------------------------------------


def test_chamada_de_avaliar_nivel(execucao) -> None:
    _, chamadas = execucao
    assert [md["pi"].unique().tolist() for _, _, md, _ in chamadas["nivel"]] == [[0.5], [0.75], [0.9], [0.95], [0.0]]
    for y, escores, md, p in chamadas["nivel"]:
        assert md.index.equals(pd.RangeIndex(len(md))) and set(md["split"]) == {"val", "test"}
        assert (y == (md["classe"] == "positiva")).all() and all(len(e) == len(md) for e in escores.values())
        assert all((e >= 0).all() and (e <= 1).all() for e in escores.values())
        assert (p["modo_delta"], p["nivel_ic"], p["n_bootstrap"], p["semente_bootstrap"]) == (
            "teto", avaliar_script.NIVEL_IC, avaliar_script.N_BOOTSTRAP, avaliar_script.SEMENTE_BOOTSTRAP)


def test_colunas_iguais_as_do_confirmatorio_mais_detector(execucao, tmp_path: Path) -> None:
    raiz, _ = execucao
    avaliar_script.avaliar(raiz / "features_agregadas_mini", tmp_path / "av", n_bootstrap=2)
    for nome in ("principal", "regra_por_escala", "secundarias", "ponto_de_operacao"):
        obtida, confirmatorio = (pd.read_csv(p / f"{nome}.csv") for p in (raiz / "saida", tmp_path / "av"))
        assert obtida.columns.tolist() == [*confirmatorio.columns, "detector"]
        assert len(obtida) == len(confirmatorio) and (obtida["detector"] == "logistica").all()


def test_regra_usa_so_os_niveis_do_criterio(execucao) -> None:
    saida = execucao[0] / "saida"
    principal, regra = pd.read_csv(saida / "principal.csv"), pd.read_csv(saida / "regra_por_escala.csv")
    categorias = principal.loc[principal["tipo_pi"] == "criterio", "categoria"].tolist()
    assert len(principal) == 5 and len(categorias) == 4
    assert regra["regra"].tolist() == [script.regra_da_escala(categorias)] and regra["papel"].tolist() == ["descritivo"]


def test_ausentes(execucao) -> None:
    features, md = _dados()
    ausentes = pd.read_csv(execucao[0] / "saida" / "ausentes.csv")
    assert len(ausentes) == 9 * 3 * 5 and not ausentes["coluna"].str.contains("ruim|ind_").any()
    for linha in ausentes[ausentes["coluna"] == "fonte_a_iet_media"].itertuples():
        m = (md["split"] == "train") & (md["grupo"] == linha.grupo) & (md["pi"] == linha.pi)
        assert linha.n_linhas == m.sum()
        assert linha.fracao_nan == pytest.approx(features.loc[m, "fonte_a_iet_media"].isna().mean())


def test_parametros(execucao) -> None:
    raiz, _ = execucao
    registro = _registro(execucao)
    assert {p.name for p in (raiz / "saida").iterdir()} == {
        "principal.csv", "regra_por_escala.csv", "secundarias.csv", "ponto_de_operacao.csv", "ausentes.csv", "portao.csv",
        "parametros.json"}
    assert registro["papel"] == "descritivo" and registro["git_commit"] == "abc"
    assert registro["hiperparametros"] == script.HIPERPARAMETROS and {"versoes", "data"} <= set(registro)
    assert set(registro["n_iter"]) == set(registro["configuracoes"]) and min(registro["n_iter"].values()) >= 1
    conferencia = pd.DataFrame(registro["conferencia_escores"])
    sec = pd.read_csv(raiz / "saida" / "secundarias.csv")
    assert conferencia[["pi", "config"]].equals(sec[["pi", "config"]])
    np.testing.assert_allclose(conferencia["ap_teste_probabilidade"], sec["ap_teste"])
    np.testing.assert_allclose(conferencia["ap_teste_decision_function"], sec["ap_teste"])  # aqui nada satura


def test_conferencia_conta_escores_iguais_a_1() -> None:
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    split = np.array(["val"] * 4 + ["test"] * 4)
    margem = np.array([50.0, 1.0, 45.0, 0.0, 60.0, 50.0, 40.0, -1.0])
    linha, = script.conferir_saturacao(y, split, {"C1": 1 / (1 + np.exp(-margem))}, {"C1": margem})
    assert [linha[f"n_{c}_escore_1_{s}"] for s in ("val", "test") for c in ("positivas", "negativas")] == [1, 1, 2, 1]
    assert linha["ap_teste_decision_function"] == 1.0 > linha["ap_teste_probabilidade"]


# --- recusas ---------------------------------------------------------------


def test_nunca_sobrescreve(tmp_path: Path) -> None:
    (tmp_path / "saida").mkdir()
    with pytest.raises(SystemExit, match="nunca sobrescreve"):
        script.executar(_gravar(tmp_path / "e", *_dados()), tmp_path / "saida")
    assert not list((tmp_path / "saida").iterdir())


@pytest.mark.parametrize("campos, mensagem", [
    ({"modo": "piloto"}, "piloto"),
    ({"status": "em_andamento"}, "concluída"),
    ({"versao_sementes": "v4"}, "da v5"),
    ({"modo_fonte_b": "por_desembolso"}, "Só leitura única"),
    ({"escala": 10, "escala_fundo_b": 0.1}, "Só leitura única"),
    ({"escala": 50, "escala_fundo_b": 50}, "Só leitura única"),
])
def test_recusa_cenario(tmp_path: Path, campos: dict, mensagem: str) -> None:
    (tmp_path / NOME_METADATA_DATASET).write_text(json.dumps(_CENARIO | campos), encoding="utf-8")
    with pytest.raises(SystemExit, match=mensagem):
        script.executar(tmp_path, tmp_path / "saida")


@pytest.mark.parametrize("escalas", [(1, 1), (10, 10.0), (100, 100), (1, 0.1)])
def test_aceita_os_quatro_cenarios(escalas: tuple[float, float]) -> None:
    script.validar_cenario(_CENARIO | {"escala": escalas[0], "escala_fundo_b": escalas[1]})


@pytest.mark.parametrize("nome, valor", [("_git_dirty", True), ("_git_commit_atual", "desconhecido")])
def test_recusa_repositorio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nome: str, valor) -> None:
    monkeypatch.setattr(script, nome, lambda: valor)
    with pytest.raises(SystemExit, match="mudanças locais"):
        script.executar(_gravar(tmp_path / "e", *_dados()), tmp_path / "saida")


def test_portao_aborta_antes_do_treino(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    features, md = _dados()
    i, j = md.index[(md["split"] == "test") & (md["pi"] == 0.5)][:2]
    features.loc[j, features.columns[2:]] = features.loc[i, features.columns[2:]]
    monkeypatch.setattr(script, "treinar_logistica", lambda *a: pytest.fail("treinou"))
    with pytest.raises(SystemExit, match="Portão"):
        script.executar(_gravar(tmp_path / "e", features, md), tmp_path / "saida")


def test_main_usa_a_pasta_padrao(monkeypatch: pytest.MonkeyPatch) -> None:
    chamadas = []

    def falso(entrada: Path, saida: Path) -> dict[str, pd.DataFrame]:
        chamadas.append((entrada, saida))
        return {"principal": pd.DataFrame(), "regra_por_escala": pd.DataFrame()}

    monkeypatch.setattr(script, "executar", falso)
    entrada = Path("output/features_agregadas_v5_leitura_unica_A1_B0.1")
    script.main(["--diretorio-entrada", str(entrada)])
    assert chamadas == [(entrada, Path("output/logistica_v5_leitura_unica_A1_B0.1"))]
