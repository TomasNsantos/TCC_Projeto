r"""Métricas, incerteza e critério da rodada v5 (``docs/desenho_v5.md``, §4, §5
e ajustes 1, 2, 3 e 5). Só funções puras; a execução fica em
``scripts/avaliar_v5.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PREVALENCIA_PRIMARIA = 0.01
ISOLADAS = ("C1", "C2", "C3")
PI_CRITERIO = (0.5, 0.75, 0.9, 0.95)
MINIMO_NIVEIS = 3
MODOS_DELTA = ("teto", "relativo")
FRACAO_DELTA = 0.10
FRACAO_MARGEM = 0.25

COLUNAS_ESTRATO = ("classe", "seed", "recompensa", "rho")
"""Estrato do bootstrap (ajuste 3): classe × semente × célula."""
COLUNAS_JANELA = ("g", "delta_t", "beta", "recompensa", "rho", "seed", "classe", "window_id")
"""Identifica a janela; a mesma janela existe em todos os níveis de π."""


# --- Average precision -----------------------------------------------------


def peso_negativas(y: np.ndarray, prevalencia: float | None) -> float:
    """Peso das negativas que simula ``prevalencia`` (positivas têm peso 1).
    Em 1%, é 99·N₊/N₋. ``None``: sem pesos."""
    if prevalencia is None:
        return 1.0
    n_pos = int(np.sum(y == 1))
    return (1 - prevalencia) / prevalencia * n_pos / (len(y) - n_pos)


def ap_ponderada(y: np.ndarray, escore: np.ndarray, prevalencia: float | None = PREVALENCIA_PRIMARIA) -> float:
    """Average precision em degraus, sem interpolação."""
    pesos = np.where(y == 1, 1.0, peso_negativas(y, prevalencia))
    return float(average_precision_score(y, escore, sample_weight=pesos))


class _APReamostrada:
    """A mesma AP de ``ap_ponderada`` para linhas repetidas ``contagens`` vezes.
    Ordena os escores uma única vez; o sklearn reordenaria a cada réplica."""

    def __init__(self, y: np.ndarray, escore: np.ndarray, prevalencia: float | None) -> None:
        self._ordem = np.argsort(-escore, kind="stable")
        ordenado = escore[self._ordem]
        # empates formam um único limiar: só a última linha de cada grupo conta
        self._fins = np.r_[np.flatnonzero(np.diff(ordenado)), len(ordenado) - 1]
        positivas = y[self._ordem] == 1
        self._w_pos = positivas.astype(float)
        self._w_neg = np.where(positivas, 0.0, peso_negativas(y, prevalencia))

    def __call__(self, contagens: np.ndarray) -> float:
        c = contagens[self._ordem]
        vp = np.cumsum(c * self._w_pos)[self._fins]
        fp = np.cumsum(c * self._w_neg)[self._fins]
        total = vp + fp
        precisao = np.divide(vp, total, out=np.zeros_like(vp), where=total > 0)
        return float(np.sum(np.diff(vp, prepend=0.0) * precisao) / vp[-1])


# --- Bootstrap pareado -----------------------------------------------------


def estratos_bootstrap(metadados: pd.DataFrame) -> np.ndarray:
    """Código do estrato de cada linha: classe × semente × recompensa × ρ."""
    return metadados.groupby(list(COLUNAS_ESTRATO), sort=True).ngroup().to_numpy()


def indices_bootstrap(estratos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reamostra com reposição dentro de cada estrato; o índice na posição i vem
    sempre do estrato da linha ``ordem[i]``, então as contagens não mudam."""
    ordem = np.argsort(estratos, kind="stable")
    _, inicio, tamanho = np.unique(estratos[ordem], return_index=True, return_counts=True)
    sorteio = rng.integers(0, np.repeat(tamanho, tamanho))
    return ordem[np.repeat(inicio, tamanho) + sorteio]


def bootstrap_pareado(
    y: np.ndarray,
    escore_c7: np.ndarray,
    escore_isolada: np.ndarray,
    estratos: np.ndarray,
    n_replicas: int,
    semente: int,
    prevalencia: float | None = PREVALENCIA_PRIMARIA,
) -> np.ndarray:
    """Δ = AP(C7) − AP(isolada) em cada réplica, com as mesmas janelas
    reamostradas para os dois modelos."""
    rng = np.random.default_rng(semente)
    ap_c7 = _APReamostrada(y, escore_c7, prevalencia)
    ap_isolada = _APReamostrada(y, escore_isolada, prevalencia)
    deltas = np.empty(n_replicas)
    for i in range(n_replicas):
        contagens = np.bincount(indices_bootstrap(estratos, rng), minlength=len(y))
        deltas[i] = ap_c7(contagens) - ap_isolada(contagens)
    return deltas


def ic_percentil(valores: np.ndarray, nivel: float) -> tuple[float, float]:
    cauda = (1 - nivel) / 2
    inferior, superior = np.quantile(valores, [cauda, 1 - cauda])
    return float(inferior), float(superior)


# --- Critério --------------------------------------------------------------


def escolher_melhor_isolada(ap_validacao: dict[str, float]) -> str:
    """C1, C2 ou C3 de maior AP na validação (empate: C1, C2, C3 nesta ordem).
    Outras configurações do dicionário são ignoradas."""
    return max(ISOLADAS, key=lambda nome: ap_validacao[nome])


def calcular_delta_minimo(ap_best: float, modo: str = "teto") -> float:
    """Efeito mínimo relevante δ. ``"teto"`` limita os 10% a 1/4 da margem até 1.

    O teto passa a valer a partir de ``ap_best`` ≈ 0,714, onde
    0,10·AP = 0,25·(1 − AP); por exemplo, 0,90 dá δ = 0,025. O 0,909 do desenho
    é outro ponto: acima dele, os 10% sozinhos passariam da margem até 1, e
    "superior" seria impossível. ``ap_best`` = 1 dá δ = 0 no modo ``"teto"``, e
    "equivalente" fica impossível.
    """
    relativo = FRACAO_DELTA * ap_best
    if modo == "relativo":
        return relativo
    if modo == "teto":
        return min(relativo, FRACAO_MARGEM * (1 - ap_best))
    raise ValueError(f"modo_delta deve ser um de {MODOS_DELTA}, recebido {modo!r}.")


def categoria(diferenca: float, inferior: float, superior: float, delta: float) -> str:
    """Categoria de um nível de π. São disjuntas se L ≤ Δ ≤ U; como o IC
    percentil não garante isso, a ordem dos testes faz parte da regra."""
    if inferior > 0 and diferenca >= delta:
        return "superior"
    if superior < 0 and diferenca <= -delta:
        return "inferior"
    if -delta < inferior and superior < delta:
        return "equivalente"
    return "inconclusivo"


def regra_da_escala(categorias: list[str]) -> str:
    """Rótulo da escala a partir dos 4 níveis de π do critério."""
    if len(categorias) != len(PI_CRITERIO):
        return "não avaliável"
    if categorias.count("superior") >= MINIMO_NIVEIS:
        return "ajuda"
    if categorias.count("equivalente") + categorias.count("inferior") >= MINIMO_NIVEIS:
        return "não ajuda"
    return "misto"


# --- Ponto de operação -----------------------------------------------------


def limiar_fpr(escores_negativas: np.ndarray, fpr_alvo: float) -> float:
    """Percentil (1 − ``fpr_alvo``) das negativas. A detecção é escore > limiar;
    com ``method="higher"``, a FPR nestas negativas nunca passa do alvo."""
    return float(np.quantile(escores_negativas, 1 - fpr_alvo, method="higher"))


def precisao_na_prevalencia(tpr: float, fpr: float, prevalencia: float) -> float:
    """NaN se nada é detectado."""
    vp, fp = prevalencia * tpr, (1 - prevalencia) * fpr
    return vp / (vp + fp) if vp + fp > 0 else float("nan")


# --- Portão de duplicatas --------------------------------------------------


def portao_duplicatas(hashes: np.ndarray, metadados: pd.DataFrame) -> pd.DataFrame:
    """Conta repetições antes do treino (§3). ``aborta`` marca as que impedem a
    avaliação.

    A mesma janela pode ter o mesmo vetor em dois níveis de π, quando a máscara
    deixa a Fonte A vazia nos dois. Isso é esperado e só é reportado: nenhuma
    métrica junta níveis de π.

    Parameters
    ----------
    hashes : np.ndarray
        Hash das colunas de C7, na ordem de ``metadados``.
    metadados : pd.DataFrame
        Precisa de ``COLUNAS_JANELA``, ``pi`` e ``split``.
    """
    janela = metadados.groupby(list(COLUNAS_JANELA), sort=False).ngroup().to_numpy()
    tabela = pd.DataFrame({"h": hashes, "pi": metadados["pi"].to_numpy(), "janela": janela})
    split = metadados["split"].to_numpy()
    teste = tabela[split == "test"]
    janelas_por_vetor = teste.groupby("h")["janela"].transform("nunique")

    def no_teste(origem: str) -> int:
        return int(np.isin(teste["h"], tabela.loc[split == origem, "h"]).sum())

    contagens = [
        ("janela_repetida_no_mesmo_pi", int(tabela.duplicated(["janela", "pi"], keep=False).sum()), True),
        ("teste_vetor_repetido_no_mesmo_pi", int(teste.duplicated(["h", "pi"], keep=False).sum()), True),
        ("teste_vetor_repetido_em_janelas_distintas", int((janelas_por_vetor > 1).sum()), True),
        ("teste_vetor_presente_no_treino", no_teste("train"), True),
        ("teste_vetor_presente_na_validacao", no_teste("val"), False),
        ("teste_mesma_janela_repetida_entre_pi",
         int((teste.duplicated("h", keep=False) & (janelas_por_vetor == 1)).sum()), False),
    ]
    saida = pd.DataFrame(contagens, columns=["verificacao", "n_linhas", "impede_avaliacao"])
    saida["aborta"] = saida["impede_avaliacao"] & (saida["n_linhas"] > 0)
    return saida
