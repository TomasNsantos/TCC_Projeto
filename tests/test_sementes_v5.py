"""Sementes por célula (versao_sementes="v5") e reprodutibilidade do modo "v4"."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.gerar_dataset_escala import checar_invariancia, escalar_stub
from scripts.gerar_dataset_producao_v4 import montar_populacionais
from src.pipeline.config import (
    RECOMPENSAS_V5,
    RHOS_V5,
    SEEDS_PRODUCAO_V5,
    ParametrosPopulacionaisStub,
    derivar_seeds,
    indices_celula_v5,
    run_id,
)
from src.pipeline.geracao import gerar_par_de_classes_real

_N_JANELAS = 5
_PIS = (0.0, 0.5)
_COLUNAS_VETOR = {
    "fonte_a": ["timestep", "n_eventos", "volume", "timestamp_medio", "dispersao_timestamp"],
    "fonte_b": ["timestamp"],
    "fonte_c_secao": ["unidade", "fracao_candidato_alvo"],
}
_TABELAS_C = ("fonte_c_secao", "fonte_c_municipio", "fonte_c_estado")
_COLUNAS_VOTO_BASE = ["candidato_alvo", *(f"popularidade_candidato_{i}" for i in range(5))]
_DIRETORIO_V4 = Path("output/dataset_producao_v4")


def _params(recompensa: float, rho: float, pi: float = 0.0, delta_t: float = 24.0) -> dict:
    return {"g": "pool", "pi": pi, "delta_t": delta_t, "recompensa": recompensa, "rho": rho, "beta": 1}


def _gerar(diretorio: Path, versao: str, params: dict, seed: int, escala: float = 1, n_janelas: int = _N_JANELAS) -> Path:
    populacionais = dataclasses.replace(montar_populacionais(), versao_sementes=versao)
    resultado = gerar_par_de_classes_real(
        params, seed=seed, n_janelas=n_janelas, populacionais=populacionais,
        stub_geracao=escalar_stub(escala), diretorio_output=diretorio,
    )
    assert resultado["n_janelas_falha"] == 0
    return Path(resultado["caminho_output"])


def _hashes(caminho: Path, tabela: str, classe: str) -> list[str]:
    """Um hash por janela, sobre os valores brutos da fonte."""
    df = pd.read_hdf(caminho, tabela)
    df = df[df["classe"] == classe]
    hashes = [
        hashlib.sha256(grupo[_COLUNAS_VETOR[tabela]].to_numpy(dtype=float).tobytes()).hexdigest()
        for _, grupo in df.groupby("window_id")
    ]
    assert len(hashes) == df["window_id"].nunique() == _N_JANELAS  # nenhuma janela vazia escapa da checagem
    return hashes


def _n_repetidos(caminhos: list[Path], tabela: str, classe: str) -> int:
    contagem = Counter(h for caminho in caminhos for h in _hashes(caminho, tabela, classe))
    return sum(n - 1 for n in contagem.values())


def _estado(semente: np.random.SeedSequence) -> tuple[int, ...]:
    return tuple(semente.generate_state(4).tolist())


def _derivar_v5(seed: int, classe: str, i: int, j: int, n_janelas: int = _N_JANELAS):
    return derivar_seeds(seed, n_janelas, classe, versao_sementes="v5", idx_recompensa=i, idx_rho=j, delta_t=24.0)


@pytest.fixture(scope="module")
def grade_v5(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple, Path]:
    """2 seeds × 3 recompensas × 3 ρ × 2 π, Δt=24, ×1. Chave: (seed, r, ρ, π)."""
    diretorio = tmp_path_factory.mktemp("grade_v5")
    return {
        (seed, r, rho, pi): _gerar(diretorio, "v5", _params(r, rho, pi), seed)
        for seed, r, rho, pi in itertools.product((1, 2), RECOMPENSAS_V5, RHOS_V5, _PIS)
    }


# --- (a) duplicatas -------------------------------------------------------


@pytest.mark.parametrize("pi", _PIS)
@pytest.mark.parametrize("classe", ["positiva", "negativa"])
@pytest.mark.parametrize("tabela", list(_COLUNAS_VETOR))
def test_v5_nao_repete_janelas_entre_celulas(grade_v5: dict, tabela: str, classe: str, pi: float) -> None:
    """Dentro de cada π: entre π, Fontes B e C são iguais de propósito."""
    caminhos = [c for (_, _, _, p), c in grade_v5.items() if p == pi]
    assert len(caminhos) == 18
    assert _n_repetidos(caminhos, tabela, classe) == 0


def test_detector_de_repeticao_acusa_o_modo_v4(tmp_path: Path) -> None:
    """Controle positivo: no v4, as negativas se repetem entre células."""
    caminhos = [_gerar(tmp_path, "v4", _params(r, 0.0), seed=1) for r in (0.5, 1.5)]
    for tabela in _COLUNAS_VETOR:
        assert _n_repetidos(caminhos, tabela, "negativa") == _N_JANELAS


# --- (b) pareamento de π --------------------------------------------------


def test_v5_preserva_o_pareamento_de_pi(grade_v5: dict) -> None:
    chave = ["classe", "window_id", "timestep"]
    for seed, r, rho in itertools.product((1, 2), RECOMPENSAS_V5, RHOS_V5):
        sem, com = grade_v5[(seed, r, rho, 0.0)], grade_v5[(seed, r, rho, 0.5)]
        for tabela in ("fonte_b", *_TABELAS_C, "votos_candidato"):
            pd.testing.assert_frame_equal(pd.read_hdf(sem, tabela), pd.read_hdf(com, tabela), check_exact=True)
        colunas = ["classe", "window_id", "contrato_ativado", "popularidade_alvo", *_COLUNAS_VOTO_BASE]
        pd.testing.assert_frame_equal(
            pd.read_hdf(sem, "metadados_janela")[colunas], pd.read_hdf(com, "metadados_janela")[colunas], check_exact=True
        )
        a = pd.read_hdf(com, "fonte_a").merge(pd.read_hdf(sem, "fonte_a"), on=chave, how="left", suffixes=("_com", "_sem"))
        assert (a["n_eventos_com"] <= a["n_eventos_sem"]).all()  # NaN (evento inexistente sem máscara) também falha
        assert a["n_eventos_com"].sum() < pd.read_hdf(sem, "fonte_a")["n_eventos"].sum()


# --- (c) invariância entre escalas ----------------------------------------


@pytest.mark.parametrize(("recompensa", "rho"), [(0.5, 0.0), (0.5, 1.0), (1.5, 0.5)])
def test_v5_fonte_c_e_ativacao_iguais_entre_escalas(grade_v5: dict, tmp_path: Path, recompensa: float, rho: float) -> None:
    x1 = grade_v5[(1, recompensa, rho, 0.0)]
    x10 = _gerar(tmp_path, "v5", _params(recompensa, rho), seed=1, escala=10)
    assert checar_invariancia(x10, x1) == (2 * _N_JANELAS, 0)
    pd.testing.assert_frame_equal(pd.read_hdf(x10, "votos_candidato"), pd.read_hdf(x1, "votos_candidato"), check_exact=True)
    pd.testing.assert_frame_equal(
        pd.read_hdf(x10, "metadados_janela")[_COLUNAS_VOTO_BASE],
        pd.read_hdf(x1, "metadados_janela")[_COLUNAS_VOTO_BASE],
        check_exact=True,
    )
    # a escala precisa ter tido efeito, senão a igualdade acima não prova nada
    assert len(pd.read_hdf(x10, "fonte_b")) > len(pd.read_hdf(x1, "fonte_b"))
    assert pd.read_hdf(x10, "fonte_a")["n_eventos"].sum() > pd.read_hdf(x1, "fonte_a")["n_eventos"].sum()


# --- (d) modo v4 ----------------------------------------------------------


@pytest.mark.parametrize(("classe", "flag"), [("positiva", 0), ("negativa", 1)])
def test_v4_e_o_padrao_e_segue_a_formula_antiga(classe: str, flag: int) -> None:
    esperado = [tuple(s.spawn(2)) for s in np.random.SeedSequence([7, flag]).spawn(4)]
    for obtido in (derivar_seeds(7, 4, classe), derivar_seeds(7, 4, classe, versao_sementes="v4")):
        assert [[repr(s) for s in par] for par in obtido] == [[repr(s) for s in par] for par in esperado]
    assert ParametrosPopulacionaisStub().versao_sementes == "v4"


@pytest.mark.parametrize(
    ("params", "seed"),
    [(_params(0.5, 0.5, 0.5), 1), (_params(1.5, 1.0, 0.95, delta_t=2.0), 2), (_params(1.0, 0.0, 0.0, delta_t=0.0), 5)],
)
def test_v4_reproduz_o_dataset_de_producao(tmp_path: Path, params: dict, seed: int) -> None:
    """Primeiras janelas de arquivos reais do v4. ``split`` fica de fora
    porque depende de n_janelas (1000 no dataset)."""
    referencia = _DIRETORIO_V4 / f"{run_id(params, seed)}.h5"
    if not referencia.exists():
        pytest.skip("output/dataset_producao_v4 ausente")
    novo = _gerar(tmp_path, "v4", params, seed)
    for tabela in ("fonte_a", "fonte_b", *_TABELAS_C, "metadados_janela"):
        esperado = pd.read_hdf(referencia, tabela)
        esperado = esperado[esperado["window_id"] < _N_JANELAS].drop(columns="split").reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.read_hdf(novo, tabela).drop(columns="split"), esperado, check_exact=True)


# --- (e) sementes distintas -----------------------------------------------


def test_todas_as_sementes_da_v5_sao_distintas_entre_si_e_das_do_v4() -> None:
    """Sem o +1 nos índices, a célula (0, 0) repetiria o v4 (SeedSequence
    completa entropia curta com zeros)."""
    estados = []
    for seed, classe in itertools.product(SEEDS_PRODUCAO_V5, ("positiva", "negativa")):
        estados += [_estado(s) for par in derivar_seeds(seed, _N_JANELAS, classe) for s in par]
        for i, j in itertools.product(range(3), range(3)):
            estados += [_estado(s) for par in _derivar_v5(seed, classe, i, j) for s in par]
    assert len(estados) == 10 * 2 * 10 * _N_JANELAS * 2
    assert len(set(estados)) == len(estados)


def test_completamento_com_zeros_do_seedsequence() -> None:
    """Documenta o motivo do +1. Se falhar, o NumPy mudou esse comportamento."""
    assert _estado(np.random.SeedSequence([1, 0, 0, 0])) == _estado(np.random.SeedSequence([1, 0]))


def test_indices_seguem_as_tuplas_canonicas() -> None:
    assert [indices_celula_v5(r, rho) for r in RECOMPENSAS_V5 for rho in RHOS_V5] == list(
        itertools.product(range(3), range(3))
    )


# --- (f, g) recusas -------------------------------------------------------


def test_versao_invalida_e_recusada() -> None:
    with pytest.raises(ValueError, match="versao_sementes"):
        derivar_seeds(1, 2, "positiva", versao_sementes="v6")
    with pytest.raises(ValueError, match="versao_sementes"):
        ParametrosPopulacionaisStub(versao_sementes="v6")


@pytest.mark.parametrize("faltando", ["idx_recompensa", "idx_rho", "delta_t"])
def test_v5_exige_a_celula_completa(faltando: str) -> None:
    celula = {"idx_recompensa": 0, "idx_rho": 0, "delta_t": 24.0}
    del celula[faltando]
    with pytest.raises(ValueError, match="exige"):
        derivar_seeds(1, 2, "positiva", versao_sementes="v5", **celula)


@pytest.mark.parametrize("extra", [{"idx_recompensa": 0}, {"idx_rho": 0}, {"delta_t": 24.0}])
def test_v4_recusa_argumentos_da_v5(extra: dict) -> None:
    with pytest.raises(ValueError, match="só valem"):
        derivar_seeds(1, 2, "positiva", **extra)


def test_indice_negativo_e_recusado() -> None:
    """-1 viraria 0 com o +1 e reabriria a colisão."""
    with pytest.raises(ValueError, match=">= 0"):
        _derivar_v5(1, "positiva", -1, 0)


def test_nivel_fora_das_tuplas_e_recusado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="recompensa"):
        _gerar(tmp_path, "v5", _params(0.75, 0.0), seed=1)
    with pytest.raises(ValueError, match="rho"):
        _gerar(tmp_path, "v5", _params(0.5, 0.25), seed=1)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("delta_t", [0.0, 2.0])
def test_v5_recusa_delta_t_diferente_de_24(tmp_path: Path, delta_t: float) -> None:
    with pytest.raises(ValueError, match="mudança explícita"):
        derivar_seeds(1, 2, "positiva", versao_sementes="v5", idx_recompensa=0, idx_rho=0, delta_t=delta_t)
    with pytest.raises(ValueError, match="mudança explícita"):
        _gerar(tmp_path, "v5", _params(0.5, 0.0, delta_t=delta_t), seed=1)
    assert list(tmp_path.iterdir()) == []
