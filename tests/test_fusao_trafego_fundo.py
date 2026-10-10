"""T1: testes do helper puro de fusão de tráfego de fundo (confundidor
(b), ver CLAUDE.md) -- src/generator/adversarial_mode/fusao_trafego_fundo.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.generator.adversarial_mode import fundir_fonte_a, fundir_fonte_b


def _fonte_a_de_timestamps(timestamps: list[float], volume_por_evento: float = 1.0) -> pd.DataFrame:
    """Recalcula timestep/n_eventos/volume/timestamp_medio/dispersao_timestamp
    a partir de timestamps BRUTOS -- mesma lógica de
    ElectionModel.fonte_a_eventos_fronteira/gerar_fonte_a_normal, usada
    aqui só para a propriedade de fusão (comparar fundir() com recalcular
    dos brutos concatenados)."""
    if not timestamps:
        return pd.DataFrame(
            {
                "timestep": pd.Series(dtype="int64"),
                "n_eventos": pd.Series(dtype="int64"),
                "volume": pd.Series(dtype="float64"),
                "timestamp_medio": pd.Series(dtype="float64"),
                "dispersao_timestamp": pd.Series(dtype="float64"),
            }
        )
    timesteps = [int(np.floor(t)) for t in timestamps]
    contagem = (
        pd.Series(timesteps)
        .value_counts()
        .sort_index()
        .rename_axis("timestep")
        .reset_index(name="n_eventos")
    )
    contagem["volume"] = contagem["n_eventos"] * volume_por_evento
    grupo = pd.Series(timestamps).groupby(pd.Series(timesteps))
    contagem["timestamp_medio"] = contagem["timestep"].map(grupo.mean()).to_numpy()
    contagem["dispersao_timestamp"] = contagem["timestep"].map(grupo.std(ddof=0)).to_numpy()
    contagem["timestep"] = contagem["timestep"].astype("int64")
    contagem["n_eventos"] = contagem["n_eventos"].astype("int64")
    return contagem.reset_index(drop=True)


def test_fundir_fonte_a_propriedade_igual_a_recalcular_dos_brutos() -> None:
    """fundir(A_timestamps, B_timestamps) == recalcular(A+B concatenados)
    -- propriedade central da fórmula de variância combinada."""
    timestamps_fundo = [0.1, 0.3, 0.3, 2.5, 2.9]
    timestamps_csc = [0.2, 0.4, 2.7]

    fundo = _fonte_a_de_timestamps(timestamps_fundo)
    csc = _fonte_a_de_timestamps(timestamps_csc)
    resultado = fundir_fonte_a(fundo, csc)

    esperado = _fonte_a_de_timestamps(timestamps_fundo + timestamps_csc)

    pd.testing.assert_frame_equal(
        resultado.sort_values("timestep").reset_index(drop=True),
        esperado.sort_values("timestep").reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
    )


def test_fundir_fonte_a_identidade_fundo_vazio() -> None:
    csc = _fonte_a_de_timestamps([1.1, 1.2, 5.5])
    vazia = _fonte_a_de_timestamps([])

    resultado = fundir_fonte_a(vazia, csc)

    pd.testing.assert_frame_equal(resultado, csc)


def test_fundir_fonte_a_identidade_csc_vazio() -> None:
    fundo = _fonte_a_de_timestamps([1.1, 1.2, 5.5])
    vazia = _fonte_a_de_timestamps([])

    resultado = fundir_fonte_a(fundo, vazia)

    pd.testing.assert_frame_equal(resultado, fundo)


def test_fundir_fonte_a_ambas_vazias() -> None:
    vazia = _fonte_a_de_timestamps([])

    resultado = fundir_fonte_a(vazia, vazia)

    assert resultado.empty
    assert list(resultado.columns) == ["timestep", "n_eventos", "volume", "timestamp_medio", "dispersao_timestamp"]


def test_fundir_fonte_a_preserva_dtypes_inteiros_mesmo_com_lado_vazio() -> None:
    """Ajuste (2) do usuário: timestep/n_eventos permanecem int64, não
    promovidos para float/object por concatenacao com tabela vazia."""
    csc = _fonte_a_de_timestamps([1.1, 1.2])
    vazia = _fonte_a_de_timestamps([])

    resultado_fundo_vazio = fundir_fonte_a(vazia, csc)
    resultado_csc_vazio = fundir_fonte_a(csc, vazia)
    resultado_ambas_vazias = fundir_fonte_a(vazia, vazia)

    for resultado in (resultado_fundo_vazio, resultado_csc_vazio):
        assert resultado["timestep"].dtype == np.int64
        assert resultado["n_eventos"].dtype == np.int64
        assert resultado["volume"].dtype == np.float64
        assert resultado["timestamp_medio"].dtype == np.float64
        assert resultado["dispersao_timestamp"].dtype == np.float64

    assert resultado_ambas_vazias["timestep"].dtype == np.int64
    assert resultado_ambas_vazias["n_eventos"].dtype == np.int64


def test_fundir_fonte_a_dispersao_eh_desvio_padrao_nao_variancia() -> None:
    """Caso concreto onde elevar ao quadrado antes de combinar importa --
    se a fórmula usasse dispersao_timestamp diretamente (sem elevar ao
    quadrado), o resultado divergiria da propriedade de recalcular dos
    brutos."""
    timestamps_fundo = [0.05, 0.1, 0.9]  # dispersão não-trivial dentro do timestep 0
    timestamps_csc = [0.5]

    fundo = _fonte_a_de_timestamps(timestamps_fundo)
    csc = _fonte_a_de_timestamps(timestamps_csc)
    resultado = fundir_fonte_a(fundo, csc)
    esperado = _fonte_a_de_timestamps(timestamps_fundo + timestamps_csc)

    pd.testing.assert_frame_equal(
        resultado.sort_values("timestep").reset_index(drop=True),
        esperado.sort_values("timestep").reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
    )


def test_fundir_fonte_a_timesteps_disjuntos_sao_copiados_sem_alteracao() -> None:
    fundo = _fonte_a_de_timestamps([0.1, 0.2])  # timestep 0
    csc = _fonte_a_de_timestamps([5.5])  # timestep 5

    resultado = fundir_fonte_a(fundo, csc)

    assert len(resultado) == 2
    linha_0 = resultado[resultado["timestep"] == 0].iloc[0]
    linha_5 = resultado[resultado["timestep"] == 5].iloc[0]
    assert linha_0["n_eventos"] == 2
    assert linha_5["n_eventos"] == 1
    assert linha_5["timestamp_medio"] == pytest.approx(5.5)
    assert linha_5["dispersao_timestamp"] == pytest.approx(0.0)


def test_fundir_fonte_b_concatena_timestamps() -> None:
    fundo = np.array([1.0, 2.0, 3.0])
    csc = np.array([4.0, 5.0])

    resultado = fundir_fonte_b(fundo, csc)

    assert sorted(resultado.tolist()) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert resultado.dtype == np.float64


def test_fundir_fonte_b_identidade_fundo_vazio() -> None:
    csc = np.array([1.0, 2.0])
    resultado = fundir_fonte_b(np.array([]), csc)
    np.testing.assert_array_equal(resultado, csc.astype(float))


def test_fundir_fonte_b_identidade_csc_vazio() -> None:
    fundo = np.array([1.0, 2.0])
    resultado = fundir_fonte_b(fundo, np.array([]))
    np.testing.assert_array_equal(resultado, fundo.astype(float))


def test_fundir_fonte_b_ambas_vazias() -> None:
    resultado = fundir_fonte_b(np.array([]), np.array([]))
    assert resultado.size == 0
