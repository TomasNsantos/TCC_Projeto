"""Testes da camada de configuração do pipeline (grade fatorial, run_id, seeds)."""

from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.config import (
    GradeFatorial,
    ParametrosPopulacionaisStub,
    ParametrosStubGeracao,
    RobustezBeta,
    SEEDS_PRODUCAO_V4,
    _N_SECOES_DEFAULT,
    derivar_seeds,
    expandir_grade,
    expandir_grade_robustez,
    run_id,
)


def test_expandir_grade_produz_produto_cartesiano_sem_cruzar_beta() -> None:
    grade = GradeFatorial(
        g=["secao", "municipio"],
        pi=[0.5, 0.9],
        delta_t=[2.0, 24.0],
        recompensa=[1.0, 5.0, 10.0],
        rho=[0.0, 0.5, 1.0],
        beta=[1, 5, 20],
        seeds=[1, 2],
    )

    combinacoes = expandir_grade(grade)

    esperado = (
        len(grade.g) * len(grade.pi) * len(grade.delta_t) * len(grade.recompensa) * len(grade.rho) * len(grade.seeds)
    )
    assert len(combinacoes) == esperado
    assert all(c["beta"] == 1 for c in combinacoes)
    assert all(c["pi"] in grade.pi for c in combinacoes)
    assert len(combinacoes) == len({tuple(sorted(c.items())) for c in combinacoes})


def test_expandir_grade_robustez_cruza_beta_e_seeds_em_torno_da_base() -> None:
    base_config = {"g": "secao", "delta_t": 2.0, "recompensa": 5.0, "rho": 0.5, "beta": 1, "seed": 1}
    robustez = RobustezBeta(base_config=base_config, seeds=[10, 20, 30], beta=[1, 5, 20])

    combinacoes = expandir_grade_robustez(robustez)

    assert len(combinacoes) == len(robustez.beta) * len(robustez.seeds)
    for c in combinacoes:
        assert c["g"] == base_config["g"]
        assert c["delta_t"] == base_config["delta_t"]
        assert c["recompensa"] == base_config["recompensa"]
        assert c["rho"] == base_config["rho"]

    betas_vistos = {c["beta"] for c in combinacoes}
    seeds_vistos = {c["seed"] for c in combinacoes}
    assert betas_vistos == set(robustez.beta)
    assert seeds_vistos == set(robustez.seeds)


def test_robustez_beta_default_e_o_valor_do_plano() -> None:
    robustez = RobustezBeta(base_config={}, seeds=[1])
    assert robustez.beta == [1, 5, 20]


def test_parametros_stub_geracao_exige_todos_os_campos() -> None:
    with pytest.raises(TypeError):
        ParametrosStubGeracao()


def test_run_id_e_deterministico_e_ignora_ordem_das_chaves() -> None:
    params_a = {"g": "secao", "delta_t": 2.0, "rho": 0.5}
    params_b = {"rho": 0.5, "delta_t": 2.0, "g": "secao"}

    assert run_id(params_a, seed=3) == run_id(params_a, seed=3)
    assert run_id(params_a, seed=3) == run_id(params_b, seed=3)


def test_run_id_distingue_params_e_seeds_diferentes() -> None:
    base = {"g": "secao", "delta_t": 2.0}

    assert run_id(base, seed=1) != run_id(base, seed=2)
    assert run_id(base, seed=1) != run_id({"g": "municipio", "delta_t": 2.0}, seed=1)


def test_run_id_formatacao_fixa_de_floats_ignora_erro_de_ponto_flutuante() -> None:
    assert run_id({"x": 0.1 + 0.2}, seed=1) == run_id({"x": 0.3}, seed=1)


def test_run_id_inclui_pi_no_dict_de_params() -> None:
    """run_id ja e generico por chave (sorted(params.items())), entao pi
    deveria funcionar sem nenhuma mudanca -- confirma isso explicitamente,
    conforme pedido, em vez de so assumir."""
    params_com_pi = {"g": "secao", "delta_t": 2.0, "rho": 0.5, "pi": 0.9}

    assert run_id(params_com_pi, seed=3) == run_id(params_com_pi, seed=3)
    assert run_id(params_com_pi, seed=3) != run_id({**params_com_pi, "pi": 0.5}, seed=3)
    assert "pi-0.9000" in run_id(params_com_pi, seed=3)


def test_derivar_seeds_e_deterministico() -> None:
    pares_1 = derivar_seeds(seed=1, n_janelas=5, classe="positiva")
    pares_2 = derivar_seeds(seed=1, n_janelas=5, classe="positiva")

    valores_1 = [(np.random.default_rng(sm).random(), np.random.default_rng(sb).random()) for sm, sb in pares_1]
    valores_2 = [(np.random.default_rng(sm).random(), np.random.default_rng(sb).random()) for sm, sb in pares_2]

    assert valores_1 == valores_2


def test_derivar_seeds_positiva_e_negativa_nao_colidem() -> None:
    pares_pos = derivar_seeds(seed=1, n_janelas=5, classe="positiva")
    pares_neg = derivar_seeds(seed=1, n_janelas=5, classe="negativa")

    valores_pos = [np.random.default_rng(sm).random() for sm, _ in pares_pos]
    valores_neg = [np.random.default_rng(sm).random() for sm, _ in pares_neg]

    assert valores_pos != valores_neg


def test_derivar_seeds_seed_modelo_distinta_entre_janelas() -> None:
    pares = derivar_seeds(seed=1, n_janelas=20, classe="positiva")

    valores = [np.random.default_rng(sm).random() for sm, _ in pares]

    assert len(set(valores)) == len(valores)


def test_derivar_seeds_classe_invalida_levanta_erro() -> None:
    with pytest.raises(ValueError):
        derivar_seeds(seed=1, n_janelas=5, classe="invalida")


def test_parametros_populacionais_stub_candidato_alvo_aceita_none() -> None:
    """candidato_alvo: int | None -- None e reservado para sorteio por
    janela/cenario (tarefa futura em geracao.py, nao implementada aqui).
    Esta tarefa so amplia o tipo aceito; None nao tem efeito nenhum ainda,
    so precisa ser aceito sem erro."""
    populacionais = ParametrosPopulacionaisStub(candidato_alvo=None)
    assert populacionais.candidato_alvo is None

    assert ParametrosPopulacionaisStub().candidato_alvo == 0


def test_eleitores_por_secao_none_nao_altera_n_secoes() -> None:
    """Default (None) -- retrocompatibilidade estrita, n_secoes permanece
    o que foi passado (ou o default), sem nenhum recalculo."""
    populacionais_default = ParametrosPopulacionaisStub()
    assert populacionais_default.eleitores_por_secao is None
    assert populacionais_default.n_secoes == _N_SECOES_DEFAULT

    populacionais_explicito = ParametrosPopulacionaisStub(n_secoes=12)
    assert populacionais_explicito.n_secoes == 12


def test_eleitores_por_secao_setado_recalcula_n_secoes_via_ceil() -> None:
    """n_agentes nao divisivel exatamente por eleitores_por_secao, para
    expor o arredondamento para cima (ceil, nunca round()/floor()) --
    mesmo padrao ja usado em ElectionModel para n_municipios/n_estados."""
    populacionais = ParametrosPopulacionaisStub(n_agentes=5000, eleitores_por_secao=350)

    assert populacionais.n_secoes == 15  # ceil(5000 / 350) = ceil(14.285...) = 15


def test_eleitores_por_secao_com_n_secoes_explicito_diferente_do_default_levanta_erro() -> None:
    with pytest.raises(ValueError):
        ParametrosPopulacionaisStub(n_secoes=10, eleitores_por_secao=350)


def test_eleitores_por_secao_com_n_secoes_explicito_igual_ao_default_nao_levanta_erro() -> None:
    """Limitacao conhecida e aceita: uma dataclass nao distingue "n_secoes
    passado explicitamente com o MESMO valor do default" de "n_secoes nao
    passado" -- a checagem de ambiguidade compara contra o literal
    _N_SECOES_DEFAULT, entao esse caso especifico passa despercebido (nao
    levanta erro), mesmo que n_secoes tenha sido setado explicitamente.
    Documentado aqui deliberadamente, para registrar que e um comportamento
    esperado, nao um bug a corrigir numa tarefa futura."""
    populacionais = ParametrosPopulacionaisStub(n_agentes=5000, n_secoes=_N_SECOES_DEFAULT, eleitores_por_secao=350)

    assert populacionais.n_secoes == 15  # eleitores_por_secao "venceu" silenciosamente


# T8: popularidade diferencial entre candidatos via Dirichlet (confundidor
# (a), ver CLAUDE.md) -- validacao da dataclass.


def test_alpha_popularidade_none_nao_levanta_erro() -> None:
    populacionais = ParametrosPopulacionaisStub()

    assert populacionais.alpha_popularidade is None


@pytest.mark.parametrize("alpha_invalido", [0.0, -1.0, float("nan"), float("inf")])
def test_alpha_popularidade_invalido_levanta_erro(alpha_invalido: float) -> None:
    with pytest.raises(ValueError):
        ParametrosPopulacionaisStub(alpha_popularidade=alpha_invalido)


def test_alpha_popularidade_positivo_finito_nao_levanta_erro() -> None:
    populacionais = ParametrosPopulacionaisStub(alpha_popularidade=1.0)

    assert populacionais.alpha_popularidade == 1.0


# T7: superposicao de trafego de fundo na classe positiva (confundidor
# (b), ver CLAUDE.md) -- validacao da dataclass.


def test_superpor_trafego_fundo_positiva_default_false_nao_levanta_erro() -> None:
    populacionais = ParametrosPopulacionaisStub()

    assert populacionais.superpor_trafego_fundo_positiva is False


def test_superpor_trafego_fundo_positiva_true_nao_levanta_erro() -> None:
    populacionais = ParametrosPopulacionaisStub(superpor_trafego_fundo_positiva=True)

    assert populacionais.superpor_trafego_fundo_positiva is True


@pytest.mark.parametrize("valor_invalido", ["False", "True", 1, 0, 1.0, "", [], None])
def test_superpor_trafego_fundo_positiva_nao_bool_levanta_typeerror(valor_invalido) -> None:
    """A string "False" é truthy em Python (bool("False") == True) -- sem
    isinstance(x, bool) explícito, esse valor passaria despercebido e
    ativaria o mecanismo do confundidor (b) sem o usuário perceber."""
    with pytest.raises(TypeError):
        ParametrosPopulacionaisStub(superpor_trafego_fundo_positiva=valor_invalido)


# T1/T3: grid do v4 com 5 seeds (hoje 2) -- ver CLAUDE.md. Auditoria prévia
# confirmou que expandir_grade/run_id/derivar_seeds já são genéricos sobre
# len(seeds); estes testes são a garantia direta e nomeada disso para o
# grid de referência do v4 (S2), não uma correção de bug.


def _grade_v4_referencia() -> GradeFatorial:
    """Grid de referência do v4 (S2 do plano) -- só para teste, não gera
    nenhum dataset. 5(pi) x 3(delta_t) x 3(recompensa) x 3(rho) x
    5(seeds) = 675 combinações."""
    return GradeFatorial(
        g=["pool"],
        pi=[0.0, 0.5, 0.75, 0.9, 0.95],
        delta_t=[0.0, 2.0, 24.0],
        recompensa=[0.5, 1.0, 1.5],
        rho=[0.0, 0.5, 1.0],
        beta=[1],
        seeds=SEEDS_PRODUCAO_V4,
    )


def test_grid_v4_com_5_seeds_expande_para_675_combinacoes_run_ids_unicos() -> None:
    grade = _grade_v4_referencia()

    combinacoes = expandir_grade(grade)

    assert len(combinacoes) == 675
    run_ids = {run_id({k: v for k, v in c.items() if k != "seed"}, c["seed"]) for c in combinacoes}
    assert len(run_ids) == 675  # nenhum run_id duplicado entre as 675 combinações

    # para cada combinação dos 4 eixos não-seed, as 5 seeds devem aparecer
    # juntas -- não uma seed "perdida" ou um eixo cruzando errado com seed.
    agrupado: dict[tuple, set[int]] = {}
    for c in combinacoes:
        chave = (c["g"], c["pi"], c["delta_t"], c["recompensa"], c["rho"])
        agrupado.setdefault(chave, set()).add(c["seed"])

    assert len(agrupado) == 135  # 5 x 3 x 3 x 3 combinações dos eixos não-seed
    assert all(seeds == set(SEEDS_PRODUCAO_V4) for seeds in agrupado.values())


def test_run_id_e_unico_para_as_5_seeds_de_uma_mesma_combinacao() -> None:
    """Checagem direta e nomeada: as 5 seeds de uma mesma combinação dos
    outros eixos produzem 5 run_ids distintos -- já implícito no teste
    acima (via o set de 675), mas aqui isolado para a garantia específica
    que importa para o grid do v4 (nenhuma colisão de run_id entre
    réplicas da mesma combinação)."""
    params = {"g": "pool", "pi": 0.5, "delta_t": 2.0, "recompensa": 1.0, "rho": 0.5, "beta": 1}

    run_ids = {run_id(params, seed) for seed in SEEDS_PRODUCAO_V4}

    assert len(run_ids) == len(SEEDS_PRODUCAO_V4)
