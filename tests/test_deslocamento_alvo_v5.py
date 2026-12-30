"""Testes de ``scripts/deslocamento_alvo_v5.py``, com janelas montadas à mão."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.deslocamento_alvo_v5 as script
from src.pipeline.storage import calcular_split

_PIS = (0.0, 0.5, 0.75, 0.9, 0.95)


def _janela(classe: str, window_id: int, ativado: float, alvo: int, p: list[float], votos: list[list[int]]):
    """``votos[secao][candidato]``."""
    split = calcular_split(window_id, 1000)
    md = {"window_id": window_id, "classe": classe, "split": split, "contrato_ativado": ativado,
          "popularidade_alvo": p[alvo], "candidato_alvo": alvo,
          **{f"popularidade_candidato_{i}": x for i, x in enumerate(p)}}
    linhas = [{"window_id": window_id, "classe": classe, "split": split, "unidade": u, "candidato": c, "votos": n}
              for u, secao in enumerate(votos) for c, n in enumerate(secao)]
    return md, linhas


def _tabelas(*janelas) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.DataFrame([md for md, _ in janelas]), pd.DataFrame([l for _, linhas in janelas for l in linhas])


def _exemplo() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seções de tamanhos diferentes; o mesmo ``window_id`` nas duas classes."""
    return _tabelas(
        _janela("positiva", 0, 1.0, 1, [0.5, 0.25, 0.25], [[2, 8, 0], [60, 20, 10]]),
        _janela("negativa", 0, np.nan, 2, [0.5, 0.25, 0.25], [[5, 3, 2], [40, 20, 30]]),
        _janela("positiva", 900, 0.0, 0, [0.5, 0.25, 0.25], [[6, 4, 0], [44, 26, 20]]),
    )


# --- por janela ------------------------------------------------------------


def test_janela_montada_a_mao() -> None:
    d = script.deslocamento_por_janela(*_exemplo()).set_index(["classe", "window_id"])
    ativa = d.loc[("positiva", 0)]
    assert (ativa["votos_alvo"], ativa["votos_total"], ativa["grupo"]) == (28, 100, "positiva_ativa")
    # 28/100 − 0,25; a média das duas seções daria (0,8 + 0,222)/2
    assert ativa["deslocamento"] == pytest.approx(0.03)
    assert d.loc[("negativa", 0), "deslocamento"] == pytest.approx(32 / 100 - 0.25)
    assert d.loc[("negativa", 0), "grupo"] == "negativa"
    assert d.loc[("positiva", 900), "deslocamento"] == pytest.approx(0.0)
    assert d.loc[("positiva", 900), "grupo"] == "positiva_inativa"


def test_alvo_com_zero_votos_e_valido() -> None:
    d = script.deslocamento_por_janela(*_tabelas(_janela("negativa", 0, np.nan, 2, [0.5, 0.3, 0.2], [[6, 4, 0]])))
    assert d["deslocamento"].tolist() == [pytest.approx(-0.2)]


def test_popularidade_inconsistente_aborta_e_mostra_a_diferenca() -> None:
    md, votos = _exemplo()
    md.loc[0, "popularidade_alvo"] += 1e-12
    with pytest.raises(SystemExit, match=r"em 1 janelas; diferença máxima 1\.000e-12"):
        script.deslocamento_por_janela(md, votos)


def test_split_diferente_votos_ausentes_e_repetidos_abortam() -> None:
    md, votos = _exemplo()
    with pytest.raises(SystemExit, match="calcular_split"):
        script.deslocamento_por_janela(md.assign(split="train"), votos)
    with pytest.raises(SystemExit, match="sem votos"):
        script.deslocamento_por_janela(md, votos[votos["window_id"] != 900])
    with pytest.raises(SystemExit, match="repetida"):
        script.deslocamento_por_janela(md, pd.concat([votos, votos.iloc[[0]]]))


# --- níveis de π -----------------------------------------------------------


def _em_todos_os_pi() -> pd.DataFrame:
    d = script.deslocamento_por_janela(*_exemplo())
    return pd.concat([d.assign(recompensa=0.5, rho=0.0, seed=1, pi=pi) for pi in _PIS], ignore_index=True)


def test_usa_so_um_nivel_de_pi() -> None:
    unicas = script.conferir_niveis_de_pi(_em_todos_os_pi())
    assert len(unicas) == 3 and set(unicas["pi"]) == {0.5}


@pytest.mark.parametrize("coluna", ["votos_alvo", "votos_total", "popularidade_alvo", "deslocamento"])
def test_diferenca_entre_niveis_de_pi_aborta(coluna: str) -> None:
    janelas = _em_todos_os_pi()
    janelas[coluna] = janelas[coluna].astype(float)
    janelas.loc[janelas.index[-1], coluna] += 1e-12
    with pytest.raises(SystemExit, match=f"π = 0.95: {coluna} difere.*em 1 janelas; diferença máxima"):
        script.conferir_niveis_de_pi(janelas)


def test_grupo_diferente_ou_janela_faltando_em_um_pi_aborta() -> None:
    janelas = _em_todos_os_pi()
    with pytest.raises(SystemExit, match="não são as mesmas"):
        script.conferir_niveis_de_pi(janelas.iloc[:-1])
    janelas.loc[janelas.index[-1], "grupo"] = "positiva_ativa"
    with pytest.raises(SystemExit, match="grupo difere"):
        script.conferir_niveis_de_pi(janelas)


# --- resumo ----------------------------------------------------------------


def _sintetico() -> pd.DataFrame:
    linhas = [("train", "negativa", 0.5, 0.0), ("test", "negativa", 0.5, 0.1), ("test", "negativa", 1.0, 0.5),
              ("train", "positiva_ativa", 1.5, 0.6), ("test", "positiva_inativa", 0.5, 0.2)]
    df = pd.DataFrame(linhas, columns=["split", "grupo", "recompensa", "deslocamento"])
    return df.assign(popularidade_alvo=0.2, fracao_alvo=df["deslocamento"] + 0.2)


def test_resumo_por_recorte_grupo_e_recompensa() -> None:
    resumo = script.resumir(_sintetico())
    assert resumo.columns.tolist() == [
        "recorte", "grupo", "recompensa", "n_janelas", "media", "desvio_padrao", "p05", "p25", "mediana", "p75", "p95",
        "media_fracao_alvo", "media_popularidade_alvo"]
    assert len(resumo) == 2 * 3 * 4
    d = np.array([0.0, 0.1, 0.5])
    total = script._celula(resumo, "todas", "negativa", "total")
    assert total["n_janelas"] == 3
    assert (total["media"], total["desvio_padrao"]) == pytest.approx((d.mean(), d.std(ddof=1)))
    assert total[["p05", "p25", "mediana", "p75", "p95"]].tolist() == pytest.approx(
        np.percentile(d, [5, 25, 50, 75, 95]).tolist())
    assert (total["media_fracao_alvo"], total["media_popularidade_alvo"]) == pytest.approx((d.mean() + 0.2, 0.2))
    assert script._celula(resumo, "todas", "negativa", 0.5)["n_janelas"] == 2
    assert script._celula(resumo, "teste", "negativa", 0.5)["media"] == pytest.approx(0.1)


def test_grupo_vazio_tem_n_zero_e_nan() -> None:
    linha = script._celula(script.resumir(_sintetico()), "todas", "positiva_inativa", 1.0)
    assert linha["n_janelas"] == 0 and linha.drop(["recorte", "grupo", "recompensa", "n_janelas"]).isna().all()


def test_contagens_e_comparacao_com_o_v4() -> None:
    resumo = script.resumir(_sintetico())
    contagens = {(l["recorte"], l["grupo"], l["recompensa"]): l for l in script.conferir_contagens(resumo)}
    assert contagens["todas", "positivas", "total"]["obtido"] == 2
    assert contagens["todas", "positivas", "total"]["esperado"] == contagens["todas", "negativa", "total"]["esperado"] == 90_000
    assert contagens["teste", "negativa", "total"]["esperado"] == 13_500 and not contagens["teste", "negativa", "total"]["ok"]
    comparacao = script.comparar_com_anotados(resumo)
    assert len(comparacao) == 6 and {l["origem_anotado"] for l in comparacao} == {"v4, semente 1"}
    negativa = next(l for l in comparacao if l["grupo"] == "negativa")
    assert negativa["diferenca_todas"] == pytest.approx(0.2 - 0.08) and negativa["media_v5_teste"] == pytest.approx(0.3)
    assert "diferenca_teste" not in negativa


# --- execução --------------------------------------------------------------


@pytest.fixture
def raiz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Uma célula nos 5 níveis de π, em ``.h5`` de verdade."""
    nomes = [f"beta-1_delta_t-24.0000_g-pool_pi-{pi:.4f}_recompensa-0.5000_rho-0.0000_seed-1.h5" for pi in _PIS]
    pasta = tmp_path / "dataset_producao_v5_leitura_unica_A1_B1"
    pasta.mkdir()
    for nome in nomes:
        with pd.HDFStore(str(pasta / nome), mode="w") as store:
            for tabela, df in zip(("metadados_janela", "votos_candidato"), _exemplo()):
                store.put(tabela, df, format="table")
    (pasta / "METADATA.json").write_text(json.dumps({
        "modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": "leitura_unica",
        "escala": 1, "escala_fundo_b": 1}), encoding="utf-8")
    monkeypatch.setattr(script, "nomes_esperados", lambda: nomes)
    monkeypatch.setattr(script, "_git_commit_atual", lambda: "abc")
    monkeypatch.setattr(script, "_git_dirty", lambda: False)
    return tmp_path


def test_execucao_grava_csv_e_parametros_sem_tocar_na_entrada(raiz: Path) -> None:
    entrada = sorted((raiz / "dataset_producao_v5_leitura_unica_A1_B1").iterdir())
    antes = [p.read_bytes() for p in entrada]
    script.executar(raiz)
    assert [p.read_bytes() for p in entrada] == antes
    csv = pd.read_csv(raiz / "deslocamento_alvo_v5" / "deslocamento_alvo.csv")
    totais = csv[csv["recompensa"] == "total"].set_index(["recorte", "grupo"])["n_janelas"]
    assert totais["todas"].tolist() == [1, 1, 1] and totais["teste"].tolist() == [0, 0, 1]
    registro = json.loads((raiz / "deslocamento_alvo_v5" / "parametros.json").read_text(encoding="utf-8"))
    assert registro["git_commit"] == "abc" and registro["git_dirty"] is False
    assert registro["n_inativas_por_recompensa_todas"] == {"1.0": 0, "1.5": 0}
    assert registro["comparacao_com_v4"]["origem_dos_valores_anotados"] == "v4, semente 1"
    assert {"pasta_entrada", "definicao", "data", "versoes"} <= set(registro)


def test_nunca_sobrescreve(raiz: Path) -> None:
    (raiz / "deslocamento_alvo_v5").mkdir()
    with pytest.raises(SystemExit, match="nunca sobrescreve"):
        script.executar(raiz)
    assert not list((raiz / "deslocamento_alvo_v5").iterdir())


def test_arquivo_faltando_aborta_com_o_nome(raiz: Path) -> None:
    faltante = next((raiz / "dataset_producao_v5_leitura_unica_A1_B1").glob("*pi-0.9000*"))
    faltante.unlink()
    with pytest.raises(SystemExit) as erro:
        script.executar(raiz)
    assert "1 arquivo(s) faltando" in str(erro.value) and faltante.name in str(erro.value)
    assert not (raiz / "deslocamento_alvo_v5").exists()


def test_grade_esperada_tem_450_arquivos() -> None:
    assert len(set(script.nomes_esperados())) == 450
