"""Leitura única do oráculo e escala própria do fundo da Fonte B
(docs/desenho_v5.md, §2 e §3). Nenhuma métrica de detecção é calculada aqui."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.generator.adversarial_mode.cenario as cenario_module
import src.pipeline.geracao as geracao
from scripts.gerar_dataset_escala import escalar_stub
from scripts.gerar_dataset_v5 import montar_populacionais_v5
from src.generator.adversarial_mode import gerar_cenario_adversarial
from src.generator.adversarial_mode.cenario import sortear_leitura
from src.generator.layer1_abm import ElectionModel
from src.pipeline.binning import bin_janelas
from src.pipeline.config import (
    ROTULO_LEITURA,
    ROTULO_REFERENCIA,
    ParametrosPopulacionaisStub,
    derivar_seeds,
    semente_rotulada,
)
from src.pipeline.features_agregadas import montar_vetor_features_agregadas
from src.pipeline.loader import carregar_arquivo

_N = 15
_MODOS = ("por_desembolso", "leitura_unica")
_RHOS = (0.0, 0.5, 1.0)
_TABELAS_SEM_B = ("fonte_a", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "votos_candidato", "metadados_janela")


def _gerar(
    diretorio: Path, modo: str, rho: float = 0.5, pi: float = 0.0, escala_b: float | None = None, n: int = _N
) -> Path:
    """Célula com recompensa 0,5: tem positivas ativas e inativas."""
    resultado = geracao.gerar_par_de_classes_real(
        {"g": "pool", "pi": pi, "delta_t": 24.0, "recompensa": 0.5, "rho": rho, "beta": 1}, seed=1, n_janelas=n,
        populacionais=montar_populacionais_v5("v5", modo), stub_geracao=escalar_stub(1, escala_b), diretorio_output=diretorio,
    )
    assert resultado["n_janelas_falha"] == 0
    return Path(resultado["caminho_output"])


def _fonte_b(caminho: Path) -> dict[tuple[str, int], np.ndarray]:
    b = pd.read_hdf(caminho, "fonte_b")
    md = pd.read_hdf(caminho, "metadados_janela")
    por_janela = {chave: grupo["timestamp"].to_numpy() for chave, grupo in b.groupby(["classe", "window_id"])}
    return {chave: por_janela.get(chave, np.array([])) for chave in zip(md["classe"], md["window_id"])}


def _ativacao(caminho: Path) -> dict[int, bool]:
    md = pd.read_hdf(caminho, "metadados_janela").query("classe == 'positiva'")
    return dict(zip(md["window_id"], md["contrato_ativado"] == 1.0))


@pytest.fixture(scope="module")
def grade(tmp_path_factory: pytest.TempPathFactory) -> dict[float, dict]:
    """Por ρ: os arquivos dos dois modos e os pagamentos reais por janela
    positiva, capturados do próprio modelo durante a geração."""
    saida: dict[float, dict] = {}
    original = gerar_cenario_adversarial
    with pytest.MonkeyPatch.context() as mp:
        for rho in _RHOS:
            pagamentos: dict[str, list] = {modo: [] for modo in _MODOS}

            def espiao(modelo, *args, **kwargs):
                cenario = original(modelo, *args, **kwargs)
                pagamentos[kwargs["modo_fonte_b"]].append([t for t, _ in modelo.eventos_desembolso])
                return cenario

            mp.setattr(geracao, "gerar_cenario_adversarial", espiao)
            saida[rho] = {m: _gerar(tmp_path_factory.mktemp(f"{m}_{rho}"), m, rho) for m in _MODOS}
            saida[rho]["pagamentos"] = pagamentos
    return saida


# --- (a, b) pareamento e número de eventos --------------------------------


@pytest.mark.parametrize("rho", _RHOS)
def test_so_os_eventos_do_contrato_em_b_mudam_entre_modos(grade: dict, rho: float) -> None:
    antigo, novo = (grade[rho][m] for m in _MODOS)
    for tabela in _TABELAS_SEM_B:
        pd.testing.assert_frame_equal(pd.read_hdf(antigo, tabela), pd.read_hdf(novo, tabela), check_exact=True)
    pagamentos = grade[rho]["pagamentos"]
    assert pagamentos["por_desembolso"] == pagamentos["leitura_unica"]

    ativas = _ativacao(novo)
    assert any(ativas.values()) and not all(ativas.values())
    b_antigo, b_novo = _fonte_b(antigo), _fonte_b(novo)
    for (classe, window_id), b in b_novo.items():
        anterior = b_antigo[(classe, window_id)]
        if classe == "negativa":
            np.testing.assert_array_equal(b, anterior)
            continue
        # o fundo vem primeiro (fundir_fonte_b); a leitura é o último evento
        fundo, leitura = b[:-1], b[-1]
        np.testing.assert_array_equal(fundo, anterior[: len(fundo)])
        pagos = pagamentos["leitura_unica"][window_id]
        assert len(anterior) - len(fundo) == len(pagos)  # 0 nas inativas
        assert bool(pagos) == ativas[window_id]
        assert leitura not in anterior
        assert 0.0 <= leitura < 1.0
        if pagos:
            assert leitura <= min(pagos)


@pytest.mark.parametrize(
    ("pagamentos", "limite"), [([], 1.0), ([5.0, 12.0], 1.0), ([3.0, 0.25], 0.25), ([0.0, 2.0], 0.0)]
)
def test_limites_da_leitura(pagamentos: list[float], limite: float) -> None:
    instantes = np.array([sortear_leitura(np.array(pagamentos), seed) for seed in range(500)])
    assert (instantes >= 0).all() and (instantes <= limite).all()
    if limite > 0:
        assert instantes.max() < limite and instantes.max() > 0.95 * limite and instantes.min() < 0.05 * limite


# --- (c) binning -----------------------------------------------------------


def test_leitura_cai_no_balde_zero(grade: dict) -> None:
    for rho in _RHOS:
        dados = carregar_arquivo(grade[rho]["leitura_unica"])
        fonte_b, md = dados["fonte_b"], dados["metadados_janela"]
        leituras = fonte_b[fonte_b["classe"] == "positiva"].drop_duplicates("window_id", keep="last").index
        chave = ["classe", "window_id", "timestep"]
        com = bin_janelas(dados["fonte_a"], fonte_b, md).set_index(chave)["contagem_b"]
        sem = bin_janelas(dados["fonte_a"], fonte_b.drop(leituras), md).set_index(chave)["contagem_b"]
        diferenca = (com - sem).reset_index()
        esperado = (diferenca["classe"] == "positiva") & (diferenca["timestep"] == 0)
        np.testing.assert_array_equal(diferenca["contagem_b"], esperado.astype(int))


# --- (d) isolamento de RNG -------------------------------------------------


def _modelo(recompensa: float = 1.5) -> ElectionModel:
    return ElectionModel(
        n_agentes=100, n_candidatos=5, recompensa=recompensa, resultado_alvo=0.4, delta_t=24.0, rho=0.5, seed=7
    )


@pytest.mark.parametrize("recompensa", [1.5, 0.0])
def test_leitura_nao_consome_o_rng_do_modelo(monkeypatch: pytest.MonkeyPatch, recompensa: float) -> None:
    estados = []

    def vigiado(pagamentos, random_state):
        antes = modelo.rng.bit_generator.state
        instante = sortear_leitura(pagamentos, random_state)
        assert modelo.rng.bit_generator.state == antes
        estados.append(antes)
        return instante

    monkeypatch.setattr(cenario_module, "sortear_leitura", vigiado)
    finais = []
    for modo in _MODOS:
        modelo = _modelo(recompensa)
        cenario = gerar_cenario_adversarial(modelo, 0.5, 1, modo_fonte_b=modo, random_state_leitura=2)
        assert cenario.contrato_ativado == (recompensa > 0)
        finais.append(modelo.rng.bit_generator.state)
    assert len(estados) == 1 and finais[0] == finais[1]


def test_semente_da_leitura_nao_gasta_spawns_nem_colide() -> None:
    seed_modelo, seed_fonte_b = derivar_seeds(
        1, 1, "positiva", versao_sementes="v5", idx_recompensa=0, idx_rho=0, delta_t=24.0
    )[0]
    leitura = semente_rotulada(seed_fonte_b, ROTULO_LEITURA)
    assert seed_fonte_b.n_children_spawned == 0
    assert ROTULO_LEITURA != ROTULO_REFERENCIA
    outras = [seed_modelo, seed_fonte_b, semente_rotulada(seed_modelo, ROTULO_REFERENCIA), *seed_modelo.spawn(10)]
    assert tuple(leitura.generate_state(4)) not in {tuple(s.generate_state(4)) for s in outras}


def test_sementes_gravadas_nao_registram_spawn_de_seed_fonte_b(grade: dict) -> None:
    for modo in _MODOS:
        textos = pd.read_hdf(grade[0.5][modo], "metadados_janela")["seed_fonte_b"]
        assert not textos.str.contains("n_children_spawned").any()


# --- (e) modos -------------------------------------------------------------


def test_padrao_e_por_desembolso_e_modo_invalido_e_recusado() -> None:
    assert ParametrosPopulacionaisStub().modo_fonte_b == "por_desembolso"
    with pytest.raises(ValueError, match="modo_fonte_b"):
        ParametrosPopulacionaisStub(modo_fonte_b="outro")
    with pytest.raises(ValueError, match="modo_fonte_b"):
        gerar_cenario_adversarial(_modelo(), 0.5, modo_fonte_b="outro")
    sem_argumento = gerar_cenario_adversarial(_modelo(), 0.5, 1)
    explicito = gerar_cenario_adversarial(_modelo(), 0.5, 1, modo_fonte_b="por_desembolso", random_state_leitura=9)
    np.testing.assert_array_equal(sem_argumento.fonte_b, explicito.fonte_b)
    assert len(sem_argumento.fonte_b) > 1


def test_leitura_unica_nao_chama_a_copula(monkeypatch: pytest.MonkeyPatch) -> None:
    def proibida(*args, **kwargs):
        raise AssertionError("cópula chamada em leitura_unica")

    monkeypatch.setattr(cenario_module, "gerar_fonte_b", proibida)
    cenario = gerar_cenario_adversarial(_modelo(), 0.5, 1, modo_fonte_b="leitura_unica", random_state_leitura=2)
    assert cenario.contrato_ativado and len(cenario.fonte_b) == 1


def test_fonte_b_identica_entre_pi(grade: dict, tmp_path: Path) -> None:
    com_pi = _gerar(tmp_path, "leitura_unica", pi=0.95)
    sem_pi = grade[0.5]["leitura_unica"]
    pd.testing.assert_frame_equal(pd.read_hdf(com_pi, "fonte_b"), pd.read_hdf(sem_pi, "fonte_b"), check_exact=True)
    assert len(pd.read_hdf(com_pi, "fonte_a")) < len(pd.read_hdf(sem_pi, "fonte_a"))


# --- (f) oráculo esparso ---------------------------------------------------


def test_fundo_de_b_em_um_decimo(grade: dict, tmp_path: Path) -> None:
    n = 100
    x1 = _gerar(tmp_path / "x1", "leitura_unica", n=n)
    esparso = _gerar(tmp_path / "esparso", "leitura_unica", escala_b=0.1, n=n)
    for tabela in _TABELAS_SEM_B:  # inclui contrato_ativado, votos e p
        pd.testing.assert_frame_equal(pd.read_hdf(x1, tabela), pd.read_hdf(esparso, tabela), check_exact=True)

    for caminho, media in ((x1, 24.0), (esparso, 2.4)):
        fundo = np.array([len(b) - (classe == "positiva") for (classe, _), b in _fonte_b(caminho).items()])
        assert len(fundo) == 2 * n and (fundo >= 0).all()
        assert abs(fundo.mean() - media) < 4 * np.sqrt(media / len(fundo))

    resultado = montar_vetor_features_agregadas(esparso)
    features, grupo = resultado["features"], resultado["metadados"]["grupo"]
    vazia = features["fonte_b_vazia"].astype(bool)
    assert vazia.any() and (grupo[vazia] == "negativa").all()  # toda positiva tem ao menos a leitura
    continuas = [c for c in features if c.startswith("fonte_b_") and c not in ("fonte_b_n_eventos_total", "fonte_b_vazia")]
    continuas += ["tau_kendall_ab", "lag_correlacao_cruzada_otimo", "correlacao_cruzada_maxima"]
    assert features.loc[vazia, continuas].isna().all().all()
    assert (features.loc[vazia, "fonte_b_n_eventos_total"] == 0).all()
    assert features.loc[~vazia, "fonte_b_offset_primeiro_evento"].notna().all()
    assert len(features) == 2 * n


def test_stub_da_v5_preserva_os_demais_parametros() -> None:
    assert montar_populacionais_v5("v5", "leitura_unica") == dataclasses.replace(
        montar_populacionais_v5("v5"), modo_fonte_b="leitura_unica"
    )
