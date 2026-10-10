r"""Fusão pura de tráfego de fundo (classe negativa, ``normal_mode``) com
Fonte A/B do CSC (classe positiva, ``adversarial_mode``) — mecanismo do
confundidor (b), ver CLAUDE.md.

Funções puras: sem RNG, sem IO, sem conhecimento de ``ElectionModel`` ou
``CenarioAdversarial`` — recebem e devolvem só os DataFrames/arrays já
materializados. A decisão de QUANDO chamar (flag
``ParametrosPopulacionaisStub.superpor_trafego_fundo_positiva``) e COM
QUE SEEDS fica inteiramente em ``src/pipeline/geracao.py`` — este módulo
não sabe que existe uma flag, só sabe fundir duas tabelas/dois arrays.
``gerar_cenario_adversarial`` (``cenario.py``) permanece intocada e pura
(decisão D5 do usuário), para que os testes já existentes sobre ela
continuem válidos sem nenhuma mudança.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_DTYPES_FONTE_A = {
    "timestep": "int64",
    "n_eventos": "int64",
    "volume": "float64",
    "timestamp_medio": "float64",
    "dispersao_timestamp": "float64",
}
_COLUNAS_FONTE_A = list(_DTYPES_FONTE_A)


def _fonte_a_vazia() -> pd.DataFrame:
    return pd.DataFrame({coluna: pd.Series(dtype=dtype) for coluna, dtype in _DTYPES_FONTE_A.items()})


def fundir_fonte_a(fundo: pd.DataFrame, csc: pd.DataFrame) -> pd.DataFrame:
    r"""União externa de duas tabelas de Fonte A (mesmo schema de
    ``gerar_fonte_a_normal``/``ElectionModel.fonte_a_eventos_fronteira``)
    por ``timestep`` — soma ``n_eventos``/``volume``; ``timestamp_medio``
    combinado é a média ponderada por ``n_eventos``; ``dispersao_timestamp``
    combinada usa a lei da variância total sobre as VARIÂNCIAS (cada
    desvio-padrão elevado ao quadrado antes de entrar na fórmula, raiz
    quadrada no final — ``dispersao_timestamp`` é um desvio-padrão, não
    uma variância).

    Para um timestep com dois grupos de tamanho ``n1``/``n2``, médias
    ``m1``/``m2`` e desvios-padrão (``ddof=0``) ``d1``/``d2``:
        ``n = n1 + n2``
        ``media = (n1*m1 + n2*m2) / n``
        ``var = (n1*(d1**2 + (m1-media)**2) + n2*(d2**2 + (m2-media)**2)) / n``
        ``dispersao_fundida = sqrt(var)``
    Essa fórmula é matematicamente equivalente a recalcular
    média/desvio-padrão a partir dos timestamps brutos dos dois grupos
    concatenados — não uma aproximação algébrica. Na prática, o
    resultado é NUMERICAMENTE IDÊNTICO ao recálculo direto, até
    arredondamento de ponto flutuante (a média ponderada e a fórmula de
    variância combinada podem divergir do recálculo em até 1 ULP —
    unit in the last place — por causa da ordem diferente de operações
    de soma/multiplicação em float64; os testes em
    ``tests/test_fusao_trafego_fundo.py`` já usam tolerância
    (``rtol=1e-9``), não comparação bit-a-bit, exatamente por isso).

    Timesteps presentes em só uma das duas tabelas são copiados sem
    alteração (equivalente a fundir com uma tabela vazia naquele
    timestep, operação que NÃO passa pela fórmula de variância
    combinada — é cópia direta de linha) — por isso
    ``fundir_fonte_a(vazia, csc) == csc`` e
    ``fundir_fonte_a(fundo, vazia) == fundo`` são identidade EXATA
    (bit-a-bit), caso diferente do recálculo com dois grupos não-vazios
    acima.

    Parameters
    ----------
    fundo : pd.DataFrame
        Tráfego de fundo (``gerar_fonte_a_normal``) — colunas
        ``timestep, n_eventos, volume, timestamp_medio, dispersao_timestamp``.
    csc : pd.DataFrame
        Fonte A do CSC (``ElectionModel.fonte_a_eventos_fronteira``) —
        mesmo schema.

    Returns
    -------
    pd.DataFrame
        Mesmo schema de entrada, ordenada por ``timestep``, índice
        resetado. ``timestep``/``n_eventos`` permanecem ``int64`` (nunca
        promovidos para ``float``/``object`` por concatenação com uma
        tabela vazia) — dtypes reforçados explicitamente no retorno, não
        deixados para inferência do pandas.
    """
    fundo = fundo if not fundo.empty else _fonte_a_vazia()
    csc = csc if not csc.empty else _fonte_a_vazia()

    if fundo.empty and csc.empty:
        return _fonte_a_vazia()

    fundo_indexado = fundo.set_index("timestep")
    csc_indexado = csc.set_index("timestep")

    todos_timesteps = fundo_indexado.index.union(csc_indexado.index)
    fundo_r = fundo_indexado.reindex(todos_timesteps)
    csc_r = csc_indexado.reindex(todos_timesteps)

    n1 = fundo_r["n_eventos"].fillna(0.0).to_numpy()
    n2 = csc_r["n_eventos"].fillna(0.0).to_numpy()
    n = n1 + n2

    volume = fundo_r["volume"].fillna(0.0).to_numpy() + csc_r["volume"].fillna(0.0).to_numpy()

    # Médias/desvios de um grupo ausente naquele timestep não entram na
    # combinação (peso n=0 nesse grupo) -- substituídos por 0.0 só para a
    # aritmética não produzir NaN*0; o termo correspondente já é zerado
    # pelo peso n1/n2==0.
    m1 = fundo_r["timestamp_medio"].fillna(0.0).to_numpy()
    m2 = csc_r["timestamp_medio"].fillna(0.0).to_numpy()
    d1 = fundo_r["dispersao_timestamp"].fillna(0.0).to_numpy()
    d2 = csc_r["dispersao_timestamp"].fillna(0.0).to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        media = (n1 * m1 + n2 * m2) / n
        var = (n1 * (d1**2 + (m1 - media) ** 2) + n2 * (d2**2 + (m2 - media) ** 2)) / n
    dispersao = np.sqrt(var)

    resultado = pd.DataFrame(
        {
            "timestep": todos_timesteps.to_numpy(),
            "n_eventos": n,
            "volume": volume,
            "timestamp_medio": media,
            "dispersao_timestamp": dispersao,
        }
    )
    resultado = resultado.sort_values("timestep").reset_index(drop=True)
    for coluna, dtype in _DTYPES_FONTE_A.items():
        resultado[coluna] = resultado[coluna].astype(dtype)
    return resultado[_COLUNAS_FONTE_A]


def fundir_fonte_b(fundo: np.ndarray, csc: np.ndarray) -> np.ndarray:
    r"""Concatenação de timestamps de Fonte B — fundo (tráfego de fundo
    independente) + CSC (cópula Clayton), SEM ordenar.

    Sem ordenar deliberadamente: nenhum consumidor a jusante depende de
    ordem — ``contagem_por_timestep`` (``normal_mode/trafego.py``,
    usado por ``binning.py`` para binar Fonte B) bina por VALOR, não por
    posição; ``storage._linhas_fonte_b`` itera e grava uma linha por
    timestamp, também sem depender de ordem.

    Parameters
    ----------
    fundo : np.ndarray
        Timestamps do tráfego de fundo (``gerar_fonte_b_normal``).
    csc : np.ndarray
        Timestamps da Fonte B do CSC (``layer2_copula.gerar_fonte_b``).

    Returns
    -------
    np.ndarray
        ``np.concatenate([fundo, csc])``, dtype ``float64``. Identidade:
        ``fundir_fonte_b(vazio, csc) == csc`` e
        ``fundir_fonte_b(fundo, vazio) == fundo`` exatamente.
    """
    return np.concatenate([np.asarray(fundo, dtype=float), np.asarray(csc, dtype=float)])
