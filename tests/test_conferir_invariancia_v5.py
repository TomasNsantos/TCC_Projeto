"""Testes de ``scripts/conferir_invariancia_v5.py``, com arquivos pequenos do gerador real."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

import scripts.conferir_invariancia_v5 as script
from scripts.gerar_dataset_escala import escalar_stub, run_id_da_combinacao
from scripts.gerar_dataset_v5 import montar_populacionais_v5
from src.pipeline.config import GradeFatorial, expandir_grade
from src.pipeline.geracao import gerar_par_de_classes_real

_GRADE = GradeFatorial(g=["pool"], pi=[0.5], delta_t=[24.0], recompensa=[0.5, 1.0], rho=[0.5], beta=[1], seeds=[1])
_NOMES = sorted(f"{run_id_da_combinacao(c)}.h5" for c in expandir_grade(_GRADE))
_CENARIOS = [script.REFERENCIA, *(c for c, _ in script.COMPARACOES.values())]
_X10 = "leitura_unica_x1 vs leitura_unica_x10"
_X100 = "leitura_unica_x1 vs leitura_unica_x100"
_DESEMBOLSO = "leitura_unica_x1 vs por_desembolso_x1"
_ESPARSO = "leitura_unica_x1 vs oraculo_esparso"


@pytest.fixture(scope="module")
def originais(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Os 5 cenários, 2 células, 8 janelas por classe."""
    raiz = tmp_path_factory.mktemp("originais")
    for cenario in _CENARIOS:
        modo, escala, escala_b = cenario
        pasta = script.pasta_do_cenario(raiz, cenario)
        pasta.mkdir()
        for combinacao in expandir_grade(_GRADE):
            params = {k: v for k, v in combinacao.items() if k != "seed"}
            r = gerar_par_de_classes_real(
                params, seed=combinacao["seed"], n_janelas=8, populacionais=montar_populacionais_v5("v5", modo),
                stub_geracao=escalar_stub(escala, escala_b), diretorio_output=pasta)
            assert r["n_janelas_falha"] == 0
        metadata = {"modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": modo,
                    "escala": escala, "escala_fundo_b": escala_b}
        (pasta / "METADATA.json").write_text(json.dumps(metadata), encoding="utf-8")
    return raiz


@pytest.fixture
def raiz(originais: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(script, "montar_grade_v5", lambda: _GRADE)
    return Path(shutil.copytree(originais, tmp_path / "output"))


def _pasta(raiz: Path, comparacao: str) -> Path:
    return script.pasta_do_cenario(raiz, script.COMPARACOES[comparacao][0])


def _editar(caminho: Path, tabela: str, edicao: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    editada = edicao(pd.read_hdf(caminho, tabela))
    with pd.HDFStore(str(caminho), mode="a") as store:
        store.put(tabela, editada, format="table")


def _alterar(coluna: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def edicao(df: pd.DataFrame) -> pd.DataFrame:
        valor = df.loc[0, coluna]
        # a menor mudança possível em float: a conferência não tem tolerância
        df.loc[0, coluna] = f"{valor}x" if isinstance(valor, str) else valor + (1 if df[coluna].dtype == int else 1e-15)
        return df
    return edicao


def _divergencias(resumo: pd.DataFrame) -> dict[tuple[str, str], int]:
    com = resumo[resumo["divergencias"] > 0]
    return {(c, t): int(n) for c, t, n in zip(com["comparacao"], com["tabela"], com["divergencias"])}


def test_caso_identico(raiz: Path) -> None:
    resumo = script.conferir(raiz)
    assert script.resumo_aprovado(resumo)
    assert len(resumo) == 22
    assert (resumo["arquivos"] == 2).all()
    linhas = resumo.groupby("tabela")["linhas_comparadas"].first()
    assert linhas["metadados_janela"] == 2 * 16
    assert linhas["votos_candidato"] == 2 * 16 * 5 * 5
    gravado = pd.read_csv(raiz / script.PASTA_SAIDA / "resumo.csv")
    assert list(gravado.columns) == ["comparacao", "tabela", "arquivos", "linhas_comparadas", "divergencias"]
    pd.testing.assert_frame_equal(gravado, resumo)


@pytest.mark.parametrize("comparacao, tabela, coluna", [
    (_X10, "fonte_c_secao", "fracao_candidato_alvo"),
    (_X100, "fonte_c_municipio", "fracao_candidato_alvo"),
    (_DESEMBOLSO, "fonte_c_estado", "fracao_candidato_alvo"),
    (_X100, "votos_candidato", "votos"),
    (_X10, "metadados_janela", "candidato_alvo"),
    (_X10, "metadados_janela", "popularidade_alvo"),
    (_X100, "metadados_janela", "popularidade_candidato_3"),
    (_X100, "metadados_janela", "seed_modelo"),
    (_ESPARSO, "metadados_janela", "seed_fonte_b"),
    (_DESEMBOLSO, "fonte_a", "volume"),
    (_ESPARSO, "fonte_a", "n_eventos"),
])
def test_valor_alterado(raiz: Path, comparacao: str, tabela: str, coluna: str) -> None:
    _editar(_pasta(raiz, comparacao) / _NOMES[1], tabela, _alterar(coluna))
    resumo = script.conferir(raiz)
    assert _divergencias(resumo) == {(comparacao, tabela): 1}
    assert not script.resumo_aprovado(resumo)


@pytest.mark.parametrize("classe, valor", [("positiva", float("nan")), ("negativa", 0.0)])
def test_contrato_ativado_nan_contra_valor_diverge(raiz: Path, classe: str, valor: float) -> None:
    def edicao(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[df.index[df["classe"] == classe][0], "contrato_ativado"] = valor
        return df

    _editar(_pasta(raiz, _X10) / _NOMES[0], "metadados_janela", edicao)
    assert _divergencias(script.conferir(raiz)) == {(_X10, "metadados_janela"): 1}


@pytest.mark.parametrize("edicao, esperado", [
    (lambda df: df.iloc[1:].reset_index(drop=True), 1),
    (lambda df: df.drop(columns="votos"), 16 * 25),
    (lambda df: df.astype({"votos": float}), 16 * 25),
], ids=["linha_removida", "coluna_a_menos", "tipo_diferente"])
def test_estrutura_alterada(raiz: Path, edicao: Callable[[pd.DataFrame], pd.DataFrame], esperado: int) -> None:
    _editar(_pasta(raiz, _X10) / _NOMES[0], "votos_candidato", edicao)
    assert _divergencias(script.conferir(raiz)) == {(_X10, "votos_candidato"): esperado}


def test_tabela_ausente_diverge(raiz: Path) -> None:
    with pd.HDFStore(str(_pasta(raiz, _X10) / _NOMES[0]), mode="a") as store:
        store.remove("fonte_c_estado")
    assert _divergencias(script.conferir(raiz)) == {(_X10, "fonte_c_estado"): 16}


def test_tabela_sem_linha_comparada_reprova() -> None:
    assert not script.resumo_aprovado(pd.DataFrame({"divergencias": [0, 0], "linhas_comparadas": [10, 0]}))


# --- chave da Fonte A ------------------------------------------------------


def test_chave_da_fonte_a_e_unica_nos_dados_do_gerador(originais: Path) -> None:
    for cenario in _CENARIOS:
        for nome in _NOMES:
            fonte_a = pd.read_hdf(script.pasta_do_cenario(originais, cenario) / nome, "fonte_a")
            assert not fonte_a.duplicated(["classe", "window_id", "timestep"]).any()


def _fonte_a(volumes: list[float]) -> pd.DataFrame:
    """Uma janela com o timestep 3 repetido e outra com o timestep 0."""
    return pd.DataFrame({"window_id": [0, 0, 0, 1], "classe": "positiva", "timestep": [3, 3, 5, 0], "volume": volumes})


@pytest.mark.parametrize("volumes, divergencias", [
    ([1.0, 2.0, 3.0, 4.0], 0),
    ([2.0, 1.0, 3.0, 4.0], 2),
    ([1.0, 9.0, 3.0, 4.0], 1),
])
def test_chave_repetida_compara_na_ordem_da_janela(volumes: list[float], divergencias: int) -> None:
    """Por junção, as duas linhas do timestep 3 virariam quatro pares."""
    r = script.comparar_tabela(_fonte_a([1.0, 2.0, 3.0, 4.0]), _fonte_a(volumes), script._CHAVES["fonte_a"])
    assert r == script.Resultado(linhas=4, divergencias=divergencias, chave_unica=False)


def test_chave_repetida_ainda_compara_o_timestep() -> None:
    base = _fonte_a([1.0, 2.0, 3.0, 4.0])
    outra = base.assign(timestep=[3, 3, 6, 0])
    assert script.comparar_tabela(base, outra, script._CHAVES["fonte_a"]).divergencias == 1


def test_linha_duplicada_em_um_lado_diverge(raiz: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _editar(_pasta(raiz, _DESEMBOLSO) / _NOMES[0], "fonte_a",
            lambda df: pd.concat([df, df.iloc[[-1]]], ignore_index=True))
    assert _divergencias(script.conferir(raiz)) == {(_DESEMBOLSO, "fonte_a"): 1}
    assert "pareadas pela ordem na janela: 1" in capsys.readouterr().out


# --- leitura e recusas -----------------------------------------------------


def test_le_so_o_necessario(raiz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lidas: set[tuple[str, str]] = set()
    original = script.ler_tabela

    def espiao(caminho: Path, tabela: str) -> pd.DataFrame | None:
        lidas.add((caminho.parent.name, tabela))
        return original(caminho, tabela)

    monkeypatch.setattr(script, "ler_tabela", espiao)
    # uma mudança na Fonte A de ×10 é esperada (o fundo tem outra escala) e não conta
    _editar(_pasta(raiz, _X10) / _NOMES[0], "fonte_a", _alterar("volume"))
    assert script.resumo_aprovado(script.conferir(raiz))
    assert "fonte_b" not in {tabela for _, tabela in lidas}
    assert {pasta for pasta, tabela in lidas if tabela == "fonte_a"} == {
        script.pasta_do_cenario(raiz, c).name for c in _CENARIOS if c[1] == 1}


def _mudar_metadata(**campos: object) -> Callable[[Path], None]:
    def mudar(pasta: Path) -> None:
        caminho = pasta / "METADATA.json"
        caminho.write_text(json.dumps(json.loads(caminho.read_text(encoding="utf-8")) | campos), encoding="utf-8")
    return mudar


@pytest.mark.parametrize("estrago, mensagem", [
    (lambda p: (p / _NOMES[0]).unlink(), r"1 arquivo\(s\) faltando"),
    (lambda p: shutil.copy(p / _NOMES[0], p / "extra.h5"), r"1 arquivo\(s\) fora da grade"),
    (lambda p: (p / "METADATA.json").unlink(), "sem METADATA"),
    (_mudar_metadata(status="em_andamento"), "status = 'em_andamento'"),
    (_mudar_metadata(modo="piloto"), "modo = 'piloto'"),
    (_mudar_metadata(escala=100), "escala = 100"),
])
def test_recusa_antes_de_abrir_os_arquivos(
    raiz: Path, monkeypatch: pytest.MonkeyPatch, estrago: Callable[[Path], None], mensagem: str
) -> None:
    def proibido(*args: object) -> None:
        raise AssertionError("abriu um .h5 apesar da recusa")

    monkeypatch.setattr(script, "ler_tabela", proibido)
    estrago(_pasta(raiz, _X10))
    with pytest.raises(SystemExit, match=mensagem):
        script.conferir(raiz)
    assert not (raiz / script.PASTA_SAIDA).exists()


def test_recusa_sobrescrever(raiz: Path) -> None:
    (raiz / script.PASTA_SAIDA).mkdir()
    with pytest.raises(SystemExit, match="nunca sobrescreve"):
        script.conferir(raiz)


def test_main_sai_com_erro_se_divergir(raiz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(raiz.parent)
    script.main([])
    shutil.rmtree(raiz / script.PASTA_SAIDA)
    _editar(_pasta(raiz, _X100) / _NOMES[0], "votos_candidato", _alterar("votos"))
    with pytest.raises(SystemExit) as erro:
        script.main([])
    assert erro.value.code not in (None, 0)
    assert (raiz / script.PASTA_SAIDA / "resumo.csv").exists()
