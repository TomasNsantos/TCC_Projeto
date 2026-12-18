"""Critério da v5 (docs/desenho_v5.md, §4 e §5) com escores sintéticos."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

import src.pipeline.avaliacao_v5 as av


def _ap_manual(y: np.ndarray, escore: np.ndarray, peso_neg: float) -> float:
    """Soma em degraus, limiar a limiar."""
    ap = recall_anterior = 0.0
    for limiar in sorted(set(escore), reverse=True):
        vp = np.sum((escore >= limiar) & (y == 1))
        fp = peso_neg * np.sum((escore >= limiar) & (y == 0))
        recall = vp / np.sum(y == 1)
        ap += (recall - recall_anterior) * vp / (vp + fp)
        recall_anterior = recall
    return ap


@pytest.fixture
def dados() -> tuple[np.ndarray, np.ndarray]:
    """60 positivas e 40 negativas, com muitos empates."""
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60, int), np.zeros(40, int)]
    return y, np.round(rng.random(100) + 0.4 * y, 1)


# --- (a) average precision -------------------------------------------------


def test_ap_de_um_caso_calculado_a_mao() -> None:
    y, escore = np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])
    # w- = 99: 0,5·1 + 0,5·2/(2 + 99)
    assert av.ap_ponderada(y, escore) == pytest.approx(0.5 + 0.5 * 2 / 101)
    assert av.ap_ponderada(y, escore, None) == pytest.approx(0.5 + 0.5 * 2 / 3)


@pytest.mark.parametrize("prevalencia", [0.01, 0.2, None])
def test_ap_igual_a_soma_em_degraus(dados: tuple, prevalencia: float | None) -> None:
    y, escore = dados
    assert av.ap_ponderada(y, escore, prevalencia) == pytest.approx(
        _ap_manual(y, escore, av.peso_negativas(y, prevalencia)), abs=1e-12)


def test_pesos_equivalem_a_replicar_as_negativas(dados: tuple) -> None:
    y, escore = np.r_[dados[0][:20], dados[0][60:]], np.r_[dados[1][:20], dados[1][60:]]  # 20 e 40
    assert av.peso_negativas(y, 0.01) == pytest.approx(99 * 20 / 40)
    # 2 cópias das positivas e 99 das negativas: 40 em 4.000, ou seja, 1%
    copias = np.where(y == 1, 2, 99)
    y_rep, e_rep = np.repeat(y, copias), np.repeat(escore, copias)
    assert y_rep.mean() == 0.01
    assert av.ap_ponderada(y, escore) == pytest.approx(average_precision_score(y_rep, e_rep), abs=1e-12)


# --- (b) bootstrap ---------------------------------------------------------


@pytest.fixture(scope="module")
def grade() -> pd.DataFrame:
    """2 classes × 10 sementes × 3 recompensas × 3 ρ, com tamanhos desiguais e
    linhas embaralhadas."""
    linhas = [
        (classe, seed, recompensa, rho, w)
        for i, (classe, seed, recompensa, rho) in enumerate(
            itertools.product(("negativa", "positiva"), range(1, 11), (0.5, 1.0, 1.5), (0.0, 0.5, 1.0)))
        for w in range(3 + i % 5)
    ]
    df = pd.DataFrame(linhas, columns=["classe", "seed", "recompensa", "rho", "window_id"])
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def test_bootstrap_preserva_classe_semente_celula_em_toda_replica(grade: pd.DataFrame) -> None:
    estrato_completo = ["classe", "seed", "recompensa", "rho"]
    estratos = av.estratos_bootstrap(grade)
    assert len(np.unique(estratos)) == 2 * 10 * 9
    esperado = grade.groupby(estrato_completo).size()
    rng = np.random.default_rng(1)
    sorteios = [av.indices_bootstrap(estratos, rng) for _ in range(50)]
    for idx in sorteios:
        pd.testing.assert_series_equal(grade.iloc[idx].groupby(estrato_completo).size(), esperado)
        assert len(np.unique(idx)) < len(grade)  # com reposição
    assert not np.array_equal(sorteios[0], sorteios[1])
    assert set(np.concatenate(sorteios)) == set(range(len(grade)))  # toda janela pode ser sorteada


def test_bootstrap_pareado_usa_os_mesmos_indices_e_bate_com_o_sklearn(grade: pd.DataFrame) -> None:
    y = (grade["classe"] == "positiva").to_numpy().astype(int)
    rng = np.random.default_rng(2)
    a, b = (np.round(rng.random(len(y)) + 0.3 * y, 2) for _ in range(2))  # com empates
    estratos = av.estratos_bootstrap(grade)
    deltas = av.bootstrap_pareado(y, a, b, estratos, 20, semente=7)

    rng = np.random.default_rng(7)
    for delta in deltas:
        idx = av.indices_bootstrap(estratos, rng)  # um único sorteio por réplica, para os dois
        assert delta == pytest.approx(av.ap_ponderada(y[idx], a[idx]) - av.ap_ponderada(y[idx], b[idx]), abs=1e-12)

    assert (av.bootstrap_pareado(y, a, a, estratos, 20, semente=7) == 0).all()
    np.testing.assert_array_equal(deltas, av.bootstrap_pareado(y, a, b, estratos, 20, semente=7))
    assert not np.array_equal(deltas, av.bootstrap_pareado(y, a, b, estratos, 20, semente=8))


def test_ic_percentil() -> None:
    valores = np.arange(10001.0)
    assert av.ic_percentil(valores, 0.9875) == pytest.approx((62.5, 9937.5))
    assert av.ic_percentil(valores, 0.95) == pytest.approx((250.0, 9750.0))


# --- (c) δ -----------------------------------------------------------------


@pytest.mark.parametrize("ap_best, teto, relativo", [
    (0.0, 0.0, 0.0), (0.5, 0.05, 0.05), (0.70, 0.07, 0.07),
    (0.72, 0.07, 0.072),  # o teto passa a valer a partir de 0,25/0,35 ≈ 0,714
    (0.9, 0.025, 0.09), (0.95, 0.0125, 0.095), (1.0, 0.0, 0.1),
])
def test_delta_minimo(ap_best: float, teto: float, relativo: float) -> None:
    assert av.calcular_delta_minimo(ap_best) == pytest.approx(teto)
    assert av.calcular_delta_minimo(ap_best, "relativo") == pytest.approx(relativo)


def test_teto_deixa_superior_possivel_acima_de_0909() -> None:
    """0,909 não é onde o teto passa a valer (≈ 0,714), e sim onde os 10%
    sozinhos passariam da margem até 1."""
    for ap_best in (0.91, 0.95, 0.99):
        assert av.calcular_delta_minimo(ap_best, "relativo") > 1 - ap_best
        assert av.calcular_delta_minimo(ap_best) < 1 - ap_best


def test_delta_minimo_recusa_modo_desconhecido() -> None:
    with pytest.raises(ValueError, match="modo_delta"):
        av.calcular_delta_minimo(0.5, "outro")


# --- (d) categorias --------------------------------------------------------


@pytest.mark.parametrize("diferenca, inferior, superior, delta, esperado", [
    (0.08, 0.02, 0.12, 0.05, "superior"),
    (0.05, 0.01, 0.09, 0.05, "superior"),        # Δ = δ conta
    (0.05, 0.00, 0.09, 0.05, "inconclusivo"),    # L = 0 não conta
    (0.04, 0.01, 0.09, 0.05, "inconclusivo"),    # Δ < δ e U ≥ δ
    (0.03, 0.01, 0.04, 0.05, "equivalente"),     # significativo, mas irrelevante
    (-0.08, -0.12, -0.02, 0.05, "inferior"),
    (-0.05, -0.09, -0.01, 0.05, "inferior"),     # Δ = −δ conta
    (-0.05, -0.09, 0.00, 0.05, "inconclusivo"),  # U = 0 não conta
    (0.00, -0.04, 0.04, 0.05, "equivalente"),
    (0.00, -0.05, 0.04, 0.05, "inconclusivo"),   # L = −δ não conta
    (0.00, -0.04, 0.05, 0.05, "inconclusivo"),   # U = δ não conta
    (0.00, -0.20, 0.20, 0.05, "inconclusivo"),
    (0.00, 0.00, 0.00, 0.00, "inconclusivo"),    # δ = 0: equivalente é impossível
    (0.06, 0.01, 0.04, 0.05, "superior"),        # Δ fora do IC: decide a ordem
])
def test_categoria(diferenca: float, inferior: float, superior: float, delta: float, esperado: str) -> None:
    assert av.categoria(diferenca, inferior, superior, delta) == esperado


def test_categorias_disjuntas_quando_delta_esta_no_ic() -> None:
    eixo = range(-6, 7)
    vistas = set()
    for L, D, U in itertools.product(eixo, repeat=3):
        if not L <= D <= U:
            continue
        for d in range(0, 5):
            valem = {
                "superior": L > 0 and D >= d,
                "inferior": U < 0 and D <= -d,
                "equivalente": -d < L and U < d,
            }
            assert sum(valem.values()) <= 1, (L, D, U, d)
            esperado = next((c for c, v in valem.items() if v), "inconclusivo")
            assert av.categoria(D, L, U, d) == esperado
            vistas.add(esperado)
    assert vistas == {"superior", "inferior", "equivalente", "inconclusivo"}


# --- (e) regra por escala --------------------------------------------------


def test_regra_da_escala_em_todas_as_combinacoes() -> None:
    contagem = {"ajuda": 0, "não ajuda": 0, "misto": 0}
    for c in itertools.product(("superior", "equivalente", "inferior", "inconclusivo"), repeat=4):
        superiores = sum(x == "superior" for x in c)
        contra = sum(x in ("equivalente", "inferior") for x in c)
        esperado = "ajuda" if superiores >= 3 else "não ajuda" if contra >= 3 else "misto"
        assert av.regra_da_escala(list(c)) == esperado
        contagem[esperado] += 1
    assert contagem == {"ajuda": 13, "não ajuda": 80, "misto": 256 - 13 - 80}


def test_regra_da_escala_exemplos() -> None:
    assert av.regra_da_escala(["superior"] * 3 + ["inferior"]) == "ajuda"
    assert av.regra_da_escala(["equivalente", "equivalente", "inferior", "superior"]) == "não ajuda"
    assert av.regra_da_escala(["superior", "superior", "equivalente", "equivalente"]) == "misto"
    assert av.regra_da_escala(["superior"] * 3) == "não avaliável"


# --- (f) melhor isolada ----------------------------------------------------


def test_melhor_isolada_so_entre_c1_c2_c3() -> None:
    ap = {"C1": 0.3, "C2": 0.5, "C3": 0.4, "C4": 0.9, "C7": 0.95, "C4_legado": 0.9, "C3_antiga": 0.99}
    assert av.escolher_melhor_isolada(ap) == "C2"
    assert av.escolher_melhor_isolada({**ap, "C1": 0.5}) == "C1"  # empate


# --- (g) ponto de operação -------------------------------------------------


def test_limiar_fpr_respeita_o_alvo_mesmo_com_empates() -> None:
    assert av.limiar_fpr(np.arange(1000.0), 0.01) == 990.0
    assert (np.arange(1000.0) > 990.0).mean() == pytest.approx(0.009)
    empatados = np.r_[np.zeros(900), np.ones(100)]
    assert (empatados > av.limiar_fpr(empatados, 0.01)).mean() <= 0.01


def test_precisao_na_prevalencia() -> None:
    assert av.precisao_na_prevalencia(0.8, 0.01, 0.01) == pytest.approx(0.008 / (0.008 + 0.0099))
    assert av.precisao_na_prevalencia(0.8, 0.01, 0.001) == pytest.approx(0.0008 / (0.0008 + 0.00999))
    assert np.isnan(av.precisao_na_prevalencia(0.0, 0.0, 0.01))


# --- (h) portão de duplicatas ----------------------------------------------


def _portao(alterar=None) -> pd.Series:
    """8 janelas (5 de treino, 1 de validação, 2 de teste) em dois níveis de π,
    com vetores distintos. Devolve n_linhas e aborta por verificação."""
    md = pd.DataFrame([
        {"g": "pool", "delta_t": 24.0, "beta": 1, "recompensa": 0.5, "rho": 0.5, "seed": 1, "classe": "negativa",
         "window_id": w, "pi": pi, "split": "train" if w < 5 else "val" if w < 6 else "test"}
        for pi in (0.9, 0.95) for w in range(8)
    ])
    h = np.arange(16)
    if alterar:
        alterar(md, h)
    return av.portao_duplicatas(h, md).set_index("verificacao")


def _abortam(tabela: pd.DataFrame) -> set[str]:
    return set(tabela.index[tabela["aborta"]])


def test_portao_passa_sem_repeticao() -> None:
    tabela = _portao()
    assert (tabela["n_linhas"] == 0).all() and not tabela["aborta"].any()


def test_portao_aborta_com_window_id_repetido() -> None:
    tabela = _portao(lambda md, h: md.__setitem__("window_id", md["window_id"].replace(7, 6)))
    assert "janela_repetida_no_mesmo_pi" in _abortam(tabela)
    assert tabela.loc["janela_repetida_no_mesmo_pi", "n_linhas"] == 4


def test_portao_aborta_com_vetor_repetido_no_mesmo_pi() -> None:
    tabela = _portao(lambda md, h: h.__setitem__(7, h[6]))
    assert _abortam(tabela) == {"teste_vetor_repetido_no_mesmo_pi", "teste_vetor_repetido_em_janelas_distintas"}


def test_portao_aborta_com_janelas_distintas_iguais_entre_pi() -> None:
    assert _abortam(_portao(lambda md, h: h.__setitem__(15, h[6]))) == {"teste_vetor_repetido_em_janelas_distintas"}


def test_portao_aborta_com_vetor_do_teste_no_treino() -> None:
    assert _abortam(_portao(lambda md, h: h.__setitem__(14, h[0]))) == {"teste_vetor_presente_no_treino"}


def test_portao_so_reporta_a_mesma_janela_repetida_entre_pi() -> None:
    tabela = _portao(lambda md, h: h.__setitem__(14, h[6]))
    assert tabela.loc["teste_mesma_janela_repetida_entre_pi", "n_linhas"] == 2
    assert not tabela["aborta"].any()
