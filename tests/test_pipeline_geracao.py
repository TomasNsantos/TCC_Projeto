"""Testes de src/pipeline/geracao.py (gerar_par_de_classes_real)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from src.generator.layer1_abm import ElectionModel as _ElectionModelReal
from src.pipeline.config import ParametrosPopulacionaisStub, ParametrosStubGeracao
from src.pipeline.geracao import gerar_par_de_classes_real

_FIXTURES_CANDIDATO_ALVO = Path(__file__).parent / "fixtures" / "candidato_alvo_retrocompat"

# recompensa alta + threshold_range default => adesao quase universal, contrato
# ativa com folga acima do resultado_alvo default (0.5) na maioria das janelas.
# pi=0.0 preserva o comportamento de antes da integracao de pi ao gerador real
# (retrocompatibilidade estrita) -- testes especificos sobre pi sobrescrevem.
_PARAMS_ATIVA_CONTRATO = {"g": "pool", "delta_t": 20.0, "recompensa": 10.0, "rho": 0.3, "beta": 1, "pi": 0.0}


@pytest.fixture
def populacionais() -> ParametrosPopulacionaisStub:
    return ParametrosPopulacionaisStub(n_agentes=100, n_secoes=4, n_candidatos=3)


@pytest.fixture
def stub_geracao() -> ParametrosStubGeracao:
    return ParametrosStubGeracao(tau_kendall=0.5, taxa_fonte_a=1.0, volume_medio_fonte_a=1000.0, taxa_fonte_b=1.0)


def test_gerar_par_de_classes_real_produz_hdf5_com_contagens_corretas(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    resultado = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    assert resultado["n_janelas_ok"] == 10  # 5 positivas + 5 negativas
    assert resultado["n_janelas_falha"] == 0
    assert resultado["n_contrato_nao_ativado"] >= 0

    caminho = resultado["caminho_output"]
    metadados = pd.read_hdf(caminho, "metadados_janela")
    assert len(metadados) == 10
    assert set(metadados["classe"]) == {"positiva", "negativa"}

    n_positivas_ativas = (metadados.loc[metadados["classe"] == "positiva", "contrato_ativado"] == 1.0).sum()
    n_positivas_inativas = (metadados.loc[metadados["classe"] == "positiva", "contrato_ativado"] == 0.0).sum()
    assert n_positivas_ativas + n_positivas_inativas == 5
    assert n_positivas_inativas == resultado["n_contrato_nao_ativado"]

    assert metadados.loc[metadados["classe"] == "negativa", "contrato_ativado"].isna().all()

    # com recompensa=10.0 e defaults de ElectionModel, contrato deveria ativar
    # em pelo menos algumas janelas -- nao so checar que a contagem bate, mas
    # que o cenario de teste de fato exercita o caminho "ativado".
    assert n_positivas_ativas > 0


def test_reprodutibilidade_mesma_seed_produz_mesmo_hdf5(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    resultado_1 = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=7, n_janelas=4, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "run1"
    )
    resultado_2 = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=7, n_janelas=4, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "run2"
    )

    for tabela in ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela"):
        df1 = pd.read_hdf(resultado_1["caminho_output"], tabela)
        df2 = pd.read_hdf(resultado_2["caminho_output"], tabela)
        assert df1.equals(df2), f"tabela {tabela} difere entre as duas execucoes"


def test_n_candidatos_um_levanta_erro_claro_antes_de_gerar_qualquer_janela(
    stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    populacionais_invalido = ParametrosPopulacionaisStub(n_candidatos=1)

    mock_election_model = Mock(side_effect=AssertionError("ElectionModel nao deveria ser construido"))
    monkeypatch.setattr("src.pipeline.geracao.ElectionModel", mock_election_model)

    with pytest.raises(ValueError, match="n_candidatos"):
        gerar_par_de_classes_real(
            _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=5, populacionais=populacionais_invalido, stub_geracao=stub_geracao, diretorio_output=tmp_path
        )

    mock_election_model.assert_not_called()


def test_resultado_alvo_escala_com_k_sobre_n_candidatos(
    stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resultado_alvo passado a ElectionModel deve ser K_RESULTADO_ALVO/n_candidatos,
    não mais o default fixo 0.5 -- achado que motivou a mudança (ver
    CLAUDE.md): 0.5 fixo produzia 0%/100%/100% de ativação em
    recompensa in {0.5, 1.0, 1.5} com n_candidatos=5, sem gradiente.
    Verificado via spy no ElectionModel real (não um Mock cego) para
    também confirmar que o resto da chamada continua funcionando -- um
    Mock puro provaria só que o valor foi passado, não que o pipeline
    inteiro aceita o novo cálculo sem quebrar."""
    from src.pipeline.config import K_RESULTADO_ALVO

    resultados_alvo_recebidos = []
    election_model_original = _ElectionModelReal

    def _election_model_spy(*args, **kwargs):
        resultados_alvo_recebidos.append(kwargs["resultado_alvo"])
        return election_model_original(*args, **kwargs)

    monkeypatch.setattr("src.pipeline.geracao.ElectionModel", _election_model_spy)

    for n_candidatos in (3, 5):
        resultados_alvo_recebidos.clear()
        populacionais = ParametrosPopulacionaisStub(n_agentes=50, n_secoes=2, n_candidatos=n_candidatos)

        gerar_par_de_classes_real(
            _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=2, populacionais=populacionais,
            stub_geracao=stub_geracao, diretorio_output=tmp_path / f"n{n_candidatos}",
        )

        esperado = K_RESULTADO_ALVO / n_candidatos
        assert resultados_alvo_recebidos, "ElectionModel nao foi chamado -- spy nao capturou nada"
        # 2 janelas positivas + 2 negativas = 4 chamadas, todas com o mesmo resultado_alvo
        assert all(r == pytest.approx(esperado) for r in resultados_alvo_recebidos), (
            f"resultado_alvo esperado={esperado} (K={K_RESULTADO_ALVO}/n_candidatos={n_candidatos}), "
            f"recebido={resultados_alvo_recebidos}"
        )


def test_granularidade_diferente_de_pool_usa_unidade_alvo_zero(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    params = {**_PARAMS_ATIVA_CONTRATO, "g": "secao"}

    resultado = gerar_par_de_classes_real(
        params, seed=3, n_janelas=3, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    assert resultado["n_janelas_falha"] == 0
    assert resultado["n_janelas_ok"] == 6


def test_fragmentacao_beta_chega_ate_o_hdf5(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """Rede de segurança para o eixo de robustez de β, que ainda não está
    conectado a orquestrar/orquestrar_paralelo (ver CLAUDE.md/plano da
    tarefa de teste e2e) -- confirma que a fragmentação já testada
    isoladamente em layer2_copula.aplicar_batching (len(timestamps)*beta)
    e em gerar_cenario_adversarial (Fonte B pareada 1:1 com
    eventos_desembolso já fragmentado) de fato se propaga até o HDF5
    gravado por gerar_par_de_classes_real, não só até as camadas internas.

    Mesma seed/params nas duas chamadas, variando só beta: com o mesmo
    conjunto de agentes pagos (Fase 2 não depende de beta, só a
    fragmentação pós-decisão), len(fonte_b) deve escalar exatamente por
    beta -- eventos_desembolso vira (n_pagos * beta) via aplicar_batching
    (np.repeat), e gerar_fonte_b devolve "mesmo tamanho de
    fonte_a_timestamps" (docstring de layer2_copula.gerar_fonte_b).
    """
    params_beta_1 = {**_PARAMS_ATIVA_CONTRATO, "beta": 1}
    params_beta_5 = {**_PARAMS_ATIVA_CONTRATO, "beta": 5}

    resultado_beta_1 = gerar_par_de_classes_real(
        params_beta_1, seed=42, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "beta1"
    )
    resultado_beta_5 = gerar_par_de_classes_real(
        params_beta_5, seed=42, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "beta5"
    )

    # filtra só classe positiva: fonte_a/fonte_b da classe negativa vêm de
    # trafego de fundo independente (gerar_cenario_normal), que não passa
    # por resolver_desembolso/aplicar_batching -- não deveria escalar com
    # beta, e misturar as duas classes na soma esconderia isso.
    fonte_a_1 = pd.read_hdf(resultado_beta_1["caminho_output"], "fonte_a")
    fonte_a_5 = pd.read_hdf(resultado_beta_5["caminho_output"], "fonte_a")
    fonte_a_1_positiva = fonte_a_1[fonte_a_1["classe"] == "positiva"]
    fonte_a_5_positiva = fonte_a_5[fonte_a_5["classe"] == "positiva"]

    fonte_b_1 = pd.read_hdf(resultado_beta_1["caminho_output"], "fonte_b")
    fonte_b_5 = pd.read_hdf(resultado_beta_5["caminho_output"], "fonte_b")
    fonte_b_1_positiva = fonte_b_1[fonte_b_1["classe"] == "positiva"]
    fonte_b_5_positiva = fonte_b_5[fonte_b_5["classe"] == "positiva"]

    # mesma seed => mesmo conjunto de agentes pagos por janela (Fase 2 nao
    # depende de beta) => n_eventos de fonte_a (bucketizado) soma igual por
    # janela antes de fragmentar; beta so multiplica a contagem de eventos.
    assert len(fonte_a_1_positiva) > 0, "cenario de teste nao gerou nenhum evento de Fonte A -- nao exercita a fragmentacao"
    assert fonte_a_5_positiva["n_eventos"].sum() == fonte_a_1_positiva["n_eventos"].sum() * 5

    assert len(fonte_b_1_positiva) > 0, "cenario de teste nao ativou o contrato em nenhuma janela -- nao exercita Fonte B"
    assert len(fonte_b_5_positiva) == len(fonte_b_1_positiva) * 5

    # classe negativa nao deveria escalar com beta -- confirma que o efeito
    # observado acima e especifico da classe positiva/Fase 2, nao um
    # artefato de outra fonte de variacao entre as duas execucoes.
    fonte_a_1_negativa = fonte_a_1[fonte_a_1["classe"] == "negativa"]
    fonte_a_5_negativa = fonte_a_5[fonte_a_5["classe"] == "negativa"]
    assert fonte_a_5_negativa["n_eventos"].sum() == fonte_a_1_negativa["n_eventos"].sum()


def test_pi_alto_reduz_eventos_de_fonte_a_positiva_e_negativa(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """Rede de seguranca para a integracao de pi ao gerador real: confirma
    que params["pi"] chega ate ElectionModel(pi=...)/gerar_cenario_normal
    e reduz o numero de eventos observados em Fonte A das duas classes,
    nao so dentro das camadas isoladas (model.py/trafego.py, ja testadas
    em tarefas anteriores)."""
    params_pi_zero = {**_PARAMS_ATIVA_CONTRATO, "pi": 0.0}
    params_pi_alto = {**_PARAMS_ATIVA_CONTRATO, "pi": 0.9}

    resultado_pi_zero = gerar_par_de_classes_real(
        params_pi_zero, seed=42, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "pi0"
    )
    resultado_pi_alto = gerar_par_de_classes_real(
        params_pi_alto, seed=42, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "pi9"
    )

    fonte_a_pi_zero = pd.read_hdf(resultado_pi_zero["caminho_output"], "fonte_a")
    fonte_a_pi_alto = pd.read_hdf(resultado_pi_alto["caminho_output"], "fonte_a")

    for classe in ("positiva", "negativa"):
        n_pi_zero = fonte_a_pi_zero.loc[fonte_a_pi_zero["classe"] == classe, "n_eventos"].sum()
        n_pi_alto = fonte_a_pi_alto.loc[fonte_a_pi_alto["classe"] == classe, "n_eventos"].sum()
        assert n_pi_zero > 0, f"cenario de teste nao gerou eventos de Fonte A para classe {classe} com pi=0.0"
        assert n_pi_alto < n_pi_zero, f"pi=0.9 nao reduziu n_eventos de Fonte A para classe {classe}"


def test_pi_reprodutibilidade_mesma_seed_produz_mesmo_hdf5(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """Confirma que a nova derivacao local de seed_pi_positiva/seed_pi_negativa
    (via seed_modelo.spawn(1)[0]) e deterministica -- mesma seed de topo
    produz o mesmo HDF5 em duas execucoes, com pi>0 exercitando o novo
    caminho de codigo (nao so pi=0.0, que nao consome random_state_pi)."""
    params_pi_alto = {**_PARAMS_ATIVA_CONTRATO, "pi": 0.9}

    resultado_1 = gerar_par_de_classes_real(
        params_pi_alto, seed=7, n_janelas=4, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "run1"
    )
    resultado_2 = gerar_par_de_classes_real(
        params_pi_alto, seed=7, n_janelas=4, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "run2"
    )

    for tabela in ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela"):
        df1 = pd.read_hdf(resultado_1["caminho_output"], tabela)
        df2 = pd.read_hdf(resultado_2["caminho_output"], tabela)
        assert df1.equals(df2), f"tabela {tabela} difere entre as duas execucoes com pi=0.9"


def _monkeypatch_election_model_espiao(monkeypatch: pytest.MonkeyPatch, chamadas: list) -> None:
    """Espiona o argumento candidato_alvo de cada chamada a ElectionModel,
    sem impedir que ela rode de verdade -- alveja src.pipeline.geracao.ElectionModel
    (o NOME COMO IMPORTADO dentro de geracao.py via
    `from src.generator.layer1_abm import ElectionModel`), nao
    src.generator.layer1_abm.ElectionModel na origem: patchar na origem nao
    afeta a referencia que geracao.py ja importou para seu proprio namespace
    no momento do import do modulo (mesmo padrao ja usado em
    test_n_candidatos_um_levanta_erro_claro_antes_de_gerar_qualquer_janela)."""

    def _construtor_espiao(*args, **kwargs):
        chamadas.append(kwargs["candidato_alvo"])
        return _ElectionModelReal(*args, **kwargs)

    monkeypatch.setattr("src.pipeline.geracao.ElectionModel", _construtor_espiao)


def test_candidato_alvo_none_varia_entre_janelas_em_pelo_menos_uma_classe(
    stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """candidato_alvo=None deve sortear um valor por janela, nao usar um
    unico valor fixo para o run inteiro.

    Calculo de falso positivo: evento de falha = "as duas classes sao
    internamente constantes ao mesmo tempo" (todas as 20 janelas de uma
    classe sortearam o mesmo candidato). Para uma classe com 20 sorteios
    uniformes independentes em {0,...,4} (n_candidatos=5),
    P(constante) = 5 * (1/5)**20 = 5**-19 ~= 2e-14. Como as duas classes
    usam seed_modelo's independentes (raizes distintas de derivar_seeds),
    P(as duas constantes ao mesmo tempo) = (5**-19)**2 ~= 4e-27 --
    extremamente improvavel, nao e flaky na pratica.
    """
    populacionais_none = ParametrosPopulacionaisStub(n_agentes=50, n_secoes=4, n_candidatos=5, candidato_alvo=None)
    chamadas: list = []
    _monkeypatch_election_model_espiao(monkeypatch, chamadas)

    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=20, populacionais=populacionais_none, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    assert len(chamadas) == 40  # 20 positiva + 20 negativa, dois loops sequenciais
    positiva, negativa = chamadas[:20], chamadas[20:]
    assert all(isinstance(c, int) for c in chamadas), "candidato_alvo deve ser int puro, nao np.int64"
    assert len(set(positiva)) > 1 or len(set(negativa)) > 1, (
        "candidato_alvo=None nao variou entre janelas em nenhuma das duas classes -- "
        "sorteio pode nao estar acontecendo por janela"
    )


def test_candidato_alvo_none_e_reprodutivel_com_mesma_seed(
    stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    populacionais_none = ParametrosPopulacionaisStub(n_agentes=50, n_secoes=4, n_candidatos=5, candidato_alvo=None)

    chamadas_1: list = []
    _monkeypatch_election_model_espiao(monkeypatch, chamadas_1)
    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=3, n_janelas=10, populacionais=populacionais_none, stub_geracao=stub_geracao, diretorio_output=tmp_path / "run1"
    )

    chamadas_2: list = []
    _monkeypatch_election_model_espiao(monkeypatch, chamadas_2)
    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=3, n_janelas=10, populacionais=populacionais_none, stub_geracao=stub_geracao, diretorio_output=tmp_path / "run2"
    )

    assert chamadas_1 == chamadas_2


def test_candidato_alvo_zero_explicito_reproduz_hdf5_do_codigo_anterior_a_esta_tarefa(
    tmp_path,
) -> None:
    """Retrocompatibilidade verificada contra o código PRÉ-tarefa, não
    contra outra chamada pós-tarefa (que só provaria determinismo interno
    do código novo, não retrocompatibilidade com o antigo).

    Fixtures em tests/fixtures/candidato_alvo_retrocompat/*.pkl foram
    geradas ANTES de qualquer edição desta tarefa em geracao.py (código do
    commit 9df5774 -- só o tipo de candidato_alvo tinha mudado para
    int | None, sem lógica de sorteio), com:
        populacionais = ParametrosPopulacionaisStub(n_agentes=100, n_secoes=4,
            n_candidatos=3, candidato_alvo=0)
        stub_geracao = ParametrosStubGeracao(tau_kendall=0.5, taxa_fonte_a=1.0,
            volume_medio_fonte_a=1000.0, taxa_fonte_b=1.0)
        params = {"g": "pool", "delta_t": 20.0, "recompensa": 10.0, "rho": 0.3,
            "beta": 1, "pi": 0.0}
        gerar_par_de_classes_real(params, seed=99, n_janelas=4, ...)
    Comparação via pd.testing.assert_frame_equal(check_like=False) contra
    o conteúdo lido de volta via pd.read_hdf de cada uma das 6 tabelas --
    não hash bruto do arquivo .h5 (verificado empiricamente que
    pd.HDFStore/PyTables embute timestamp/metadado interno a cada escrita,
    então duas escritas do MESMO DataFrame produzem arquivos com hashes
    diferentes mesmo sem nenhuma mudança de conteúdo).

    **Ressalva (tarefa posterior, resultado_alvo=k/n_candidatos):** este
    teste continua passando, valor a valor (`assert_frame_equal`), mesmo
    depois de `resultado_alvo`
    deixar de ser o default fixo `0.5` de `ElectionModel` e passar a ser
    calculado como `K_RESULTADO_ALVO/n_candidatos` em `geracao.py` (ver
    CLAUDE.md) — mas isso NÃO é evidência de retrocompatibilidade do novo
    cálculo, é um acidente deste cenário específico: `recompensa=10.0` é
    alto o bastante para ativar o contrato com folga em qualquer um dos
    dois valores de `resultado_alvo` (`0.5` antigo vs. `2.0/3≈0.667`
    novo), confirmado empiricamente (as 4 janelas positivas ativam nos
    dois casos). Este teste cobre retrocompatibilidade de
    `candidato_alvo`, não de `resultado_alvo` — a fórmula nova é coberta
    por `test_resultado_alvo_escala_com_k_sobre_n_candidatos` abaixo.
    """
    populacionais = ParametrosPopulacionaisStub(n_agentes=100, n_secoes=4, n_candidatos=3, candidato_alvo=0)
    stub_geracao = ParametrosStubGeracao(tau_kendall=0.5, taxa_fonte_a=1.0, volume_medio_fonte_a=1000.0, taxa_fonte_b=1.0)
    params = {"g": "pool", "delta_t": 20.0, "recompensa": 10.0, "rho": 0.3, "beta": 1, "pi": 0.0}

    resultado = gerar_par_de_classes_real(
        params, seed=99, n_janelas=4, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    for tabela in ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela"):
        df_novo = pd.read_hdf(resultado["caminho_output"], tabela)
        df_referencia = pd.read_pickle(_FIXTURES_CANDIDATO_ALVO / f"{tabela}.pkl")
        pd.testing.assert_frame_equal(df_novo, df_referencia, check_like=False)


def test_candidato_alvo_none_positiva_e_negativa_sorteiam_independentemente(
    stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prova de independencia entre classes do MESMO window_id -- decisao
    deliberada, nao um descuido: positiva e negativa usam seed_modelo's
    distintas (raizes diferentes de derivar_seeds), entao seus sorteios de
    candidato_alvo nunca compartilham entropia.

    Calculo de falso positivo, DIFERENTE do teste de variancia acima:
    evento de falha aqui e "para TODO indice i, os dois valores pareados
    (positiva[i], negativa[i]) coincidem por acaso" -- nao "uma classe e
    constante". Por indice, com as duas classes sorteando uniformemente e
    independentemente em {0,...,4} (n_candidatos=5),
    P(positiva[i] == negativa[i]) = 1/5. Os 20 pareamentos sao
    independentes entre si (seeds independentes por janela via
    derivar_seeds), entao P(todos os 20 pareamentos coincidem) =
    (1/5)**20 ~= 1e-14 -- extremamente improvavel.
    """
    populacionais_none = ParametrosPopulacionaisStub(n_agentes=50, n_secoes=4, n_candidatos=5, candidato_alvo=None)
    chamadas: list = []
    _monkeypatch_election_model_espiao(monkeypatch, chamadas)

    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=5, n_janelas=20, populacionais=populacionais_none, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    positiva, negativa = chamadas[:20], chamadas[20:]
    divergencias = [i for i in range(20) if positiva[i] != negativa[i]]
    assert len(divergencias) > 0, (
        "candidato_alvo sorteado foi identico entre positiva e negativa em TODAS as janelas -- "
        "sinal de acoplamento indevido entre as duas classes (deveriam ser independentes)"
    )


# ---------------------------------------------------------------------------
# Testes de _janela_trafego_fundo -- corrige o acoplamento delta_t=0.0 =>
# Fonte A/B da classe negativa vazias em 100% das janelas (ver
# config.JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO e CLAUDE.md).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta_t", [2.0, 24.0])
def test_janela_trafego_fundo_identica_a_delta_t_quando_delta_t_nao_zero(delta_t: float) -> None:
    """Não-regressão: para delta_t != 0.0 (180 das 270 combinações do
    design fatorial), a janela de tráfego de fundo deve continuar sendo
    exatamente delta_t -- comportamento idêntico ao de antes desta tarefa."""
    from src.pipeline.geracao import _janela_trafego_fundo

    assert _janela_trafego_fundo(delta_t) == delta_t


def test_janela_trafego_fundo_usa_constante_quando_delta_t_zero() -> None:
    """delta_t=0.0 (90 das 270 combinações) passa a usar
    JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO (24.0), não mais 0.0 direto."""
    from src.pipeline.config import JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO
    from src.pipeline.geracao import _janela_trafego_fundo

    assert JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO == 24.0
    assert _janela_trafego_fundo(0.0) == JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO


# Params base para os testes estatísticos abaixo: mesma família de
# _PARAMS_ATIVA_CONTRATO (recompensa alta o bastante para a classe positiva
# ativar o contrato na maioria das janelas), delta_t=0.0 -- o caso central
# do diagnóstico.
_PARAMS_DELTA_T_ZERO = {**_PARAMS_ATIVA_CONTRATO, "delta_t": 0.0}


# ---------------------------------------------------------------------------
# T4, T5, T7, T9, T10: popularidade diferencial entre candidatos via
# Dirichlet (confundidor (a), ver CLAUDE.md) -- testam o pipeline completo,
# lendo popularidade_alvo de volta do HDF5 (a grandeza só existe depois que
# geracao.py monta os dicts e storage.py grava a coluna).
# ---------------------------------------------------------------------------


def test_popularidade_alvo_segue_beta_marginal_da_dirichlet(stub_geracao: ParametrosStubGeracao, tmp_path) -> None:
    """T4: a marginal de uma coordenada de uma Dirichlet(alpha*1_n) e
    EXATAMENTE Beta(alpha, (n-1)*alpha) -- propriedade analitica, nao
    aproximacao. Validar popularidade_alvo (= pesos[candidato_alvo]) contra
    essa Beta valida a Dirichlet E a independencia alvo x popularidade (D3)
    simultaneamente: se candidato_alvo nao fosse uniforme/independente dos
    pesos, a marginal de pesos[candidato_alvo] divergiria da marginal de uma
    coordenada fixa."""
    from scipy.stats import beta as beta_dist
    from scipy.stats import kstest

    n_candidatos = 5
    populacionais = ParametrosPopulacionaisStub(
        n_agentes=100, n_secoes=4, n_candidatos=n_candidatos, candidato_alvo=None, alpha_popularidade=1.0
    )

    resultado = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=300, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )
    metadados = pd.read_hdf(resultado["caminho_output"], "metadados_janela")
    popularidade_positiva = metadados.loc[metadados["classe"] == "positiva", "popularidade_alvo"]

    estatistica, p_valor = kstest(popularidade_positiva, beta_dist(1, n_candidatos - 1).cdf)
    assert p_valor > 0.01, f"KS rejeitou Beta(1,{n_candidatos - 1}) como marginal de popularidade_alvo (p={p_valor}, D={estatistica})"


def test_popularidade_alvo_dispersao_maior_com_alpha_do_que_sem(stub_geracao: ParametrosStubGeracao, tmp_path) -> None:
    """T5 (reescrito -- achado da revisão do usuário: `popularidade_alvo`
    no caminho `None` é a CONSTANTE `1/n_candidatos` em toda janela da
    classe negativa, por construção de `geracao.py`
    (`popularidade_alvo_negativas[window_id] = 1.0/populacionais.n_candidatos`
    quando `alpha_popularidade is None`) -- `pop_none.std()` é
    literalmente `0.0`, tornando `dp(alpha=1) >= 3*dp(None)` uma
    asserção TRIVIAL (qualquer dp positivo satisfaz `x >= 0`), não um
    teste de fato. `popularidade_alvo` por si só não é a grandeza certa
    para medir dispersão no caminho `None` -- ela não captura NADA do
    ABM nesse caminho, só ecoa `1/n_candidatos`.

    Grandeza corrigida: dispersão ENTRE JANELAS de `fonte_c_media`
    (média de `fracao_candidato_alvo` sobre `fonte_c_secao`, a mesma
    feature real usada em V2/`features_agregadas.extrair_features_bloco_c`)
    na classe negativa -- essa SIM reflete o ABM completo (ruído amostral
    de `VoterAgent`, adesão não-racional residual) em AMBOS os caminhos,
    então a comparação não é trivial em nenhum dos dois lados.

    dp teórico aproximado: no caminho `None`, `fonte_c_media` já tem
    dp~0,0205 medido empiricamente (documentado no CLAUDE.md, achado do
    Dia 6) -- ruído amostral do ABM em torno de `~0,28` (baseline de
    adesão não-racional + voto uniforme). No caminho `alpha=1`, a
    heterogeneidade de popularidade ADICIONA variância independente (dp
    teórico de uma coordenada de Dirichlet(1,...,1), n=5:
    `sqrt(1*4/(5**2*6)) ~= 0,1633`), então o dp de `fonte_c_media` deve
    ser estritamente maior, não apenas marginalmente -- margem
    conservadora: `dp(alpha=1) > 3*dp(None)` (fator 3x, deixando folga
    ampla sobre o ruído de base do ABM, para não ser flaky com poucas
    janelas).
    """
    n_candidatos = 5
    params_negativa = {**_PARAMS_ATIVA_CONTRATO, "recompensa": 0.0}

    populacionais_none = ParametrosPopulacionaisStub(n_agentes=100, n_secoes=4, n_candidatos=n_candidatos, candidato_alvo=None)
    populacionais_alpha1 = ParametrosPopulacionaisStub(
        n_agentes=100, n_secoes=4, n_candidatos=n_candidatos, candidato_alvo=None, alpha_popularidade=1.0
    )

    resultado_none = gerar_par_de_classes_real(
        params_negativa, seed=1, n_janelas=300, populacionais=populacionais_none, stub_geracao=stub_geracao, diretorio_output=tmp_path / "none"
    )
    resultado_alpha1 = gerar_par_de_classes_real(
        params_negativa, seed=1, n_janelas=300, populacionais=populacionais_alpha1, stub_geracao=stub_geracao, diretorio_output=tmp_path / "alpha1"
    )

    fonte_c_none = pd.read_hdf(resultado_none["caminho_output"], "fonte_c_secao")
    fonte_c_alpha1 = pd.read_hdf(resultado_alpha1["caminho_output"], "fonte_c_secao")
    media_none = fonte_c_none.loc[fonte_c_none["classe"] == "negativa"].groupby("window_id")["fracao_candidato_alvo"].mean()
    media_alpha1 = fonte_c_alpha1.loc[fonte_c_alpha1["classe"] == "negativa"].groupby("window_id")["fracao_candidato_alvo"].mean()

    dp_none = media_none.std()
    dp_alpha1 = media_alpha1.std()
    assert dp_alpha1 > 3 * dp_none, f"dp(fonte_c_media, alpha=1)={dp_alpha1} nao e > 3x dp(fonte_c_media, None)={dp_none}"


def test_alpha_muito_alto_aproxima_dispersao_do_caminho_none(stub_geracao: ParametrosStubGeracao, tmp_path) -> None:
    """T6 (restaurado no nível do pipeline -- revisão do usuário): o teste
    equivalente em `test_layer1_abm.py`
    (`test_pesos_popularidade_quase_uniformes_aceitos_pelo_election_model`)
    testa só `ElectionModel` isolado com `pesos_popularidade` explícito, e
    mede dispersão de FREQUÊNCIA DE VOTO (não de `popularidade_alvo`) --
    não é cobertura equivalente a este teste, renomeado para não parecer
    que seria.

    Aqui: `alpha_popularidade=1e6` (quase-uniforme) via o caminho real do
    pipeline (`gerar_par_de_classes_real`, classe POSITIVA), medindo a
    grandeza que de fato importa -- `popularidade_alvo` lida de volta do
    HDF5. Com α tão grande, a Dirichlet(α,...,α) concentra quase toda a
    massa em `p ≈ 1/n_candidatos` para toda janela (variância de cada
    coordenada de uma Dirichlet(α·1_n) é `O(1/α)` -- converge para zero
    conforme α cresce), então `popularidade_alvo` deve ter dispersão
    entre janelas muito pequena, convergindo para o caminho `None`
    (dispersão ZERO, ver T5): `dp(popularidade_alvo) < 0.01` é a
    margem usada (bem acima do que a variância teórica O(1/1e6)
    produziria, folga suficiente para não ser flaky)."""
    n_candidatos = 5
    populacionais = ParametrosPopulacionaisStub(
        n_agentes=100, n_secoes=4, n_candidatos=n_candidatos, candidato_alvo=None, alpha_popularidade=1e6
    )

    resultado = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=300, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )
    metadados = pd.read_hdf(resultado["caminho_output"], "metadados_janela")
    popularidade_positiva = metadados.loc[metadados["classe"] == "positiva", "popularidade_alvo"]

    assert popularidade_positiva.std() < 0.01


def test_popularidade_alvo_reprodutibilidade_e_variacao_entre_janelas(stub_geracao: ParametrosStubGeracao, tmp_path) -> None:
    """T7: mesma seed produz HDF5 identico (incluindo popularidade_alvo);
    window_ids distintos produzem popularidade_alvo distintos (nao e um
    unico valor fixo pro run inteiro)."""
    populacionais = ParametrosPopulacionaisStub(
        n_agentes=50, n_secoes=4, n_candidatos=5, candidato_alvo=None, alpha_popularidade=1.0
    )

    resultado_1 = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=3, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "r1"
    )
    resultado_2 = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=3, n_janelas=5, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path / "r2"
    )

    metadados_1 = pd.read_hdf(resultado_1["caminho_output"], "metadados_janela")
    metadados_2 = pd.read_hdf(resultado_2["caminho_output"], "metadados_janela")
    pd.testing.assert_frame_equal(metadados_1, metadados_2)

    popularidade_positiva = metadados_1.loc[metadados_1["classe"] == "positiva", "popularidade_alvo"]
    assert popularidade_positiva.nunique() > 1, "popularidade_alvo foi constante entre janelas distintas"


def test_alpha_popularidade_none_reproduz_metadados_antigos_mais_coluna_nova(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """T9 (retrocompatibilidade): compara as SAÍDAS ATUAIS de
    `gerar_par_de_classes_real` (código desta tarefa, `alpha_popularidade=None`
    -- caminho default, sem Dirichlet) contra as FIXTURES do v3
    (`tests/fixtures/candidato_alvo_retrocompat/*.pkl`, geradas por uma
    tarefa anterior a esta, antes de `popularidade_alvo` existir).

    Critério/tolerância: `pd.testing.assert_frame_equal(df_novo, df_referencia,
    check_like=False)`, sem `check_exact` explícito -- usa o default do
    pandas instalado (ver CLAUDE.md, entrada do confundidor (a), para a
    versão/semântica exata: `check_exact=False` para colunas float
    `rtol=1e-5`/`atol=1e-8`, comparação exata para colunas de dtype
    inteiro desde pandas 2.2.0). Aplicado assim às 5 tabelas sem
    `popularidade_alvo` (`fonte_a`, `fonte_b`, `fonte_c_secao`,
    `fonte_c_municipio`, `fonte_c_estado`) e, em `metadados_janela`, só
    às colunas ANTIGAS (lista extraída da própria fixture via
    `list(df_metadados_referencia.columns)`) -- a fixture do v3 não tem a
    coluna `popularidade_alvo`, então ela é comparada separadamente,
    fora do `assert_frame_equal`: checada como presente, sem `NaN`, e
    numericamente igual a `1/n_candidatos` (`1/3` aqui, via `pytest.approx`,
    tolerância default do pytest) -- é o valor implícito exato do
    sorteio uniforme no caminho `None`, que `geracao.py` sempre popula
    (nunca `NaN`, mesmo sem Dirichlet; `NaN` só ocorreria se o dict de
    popularidade não fosse passado a `escrever_run_hdf5`, o que não é o
    caso aqui)."""
    populacionais_candidato_zero = ParametrosPopulacionaisStub(n_agentes=100, n_secoes=4, n_candidatos=3, candidato_alvo=0)
    params = {"g": "pool", "delta_t": 20.0, "recompensa": 10.0, "rho": 0.3, "beta": 1, "pi": 0.0}

    resultado = gerar_par_de_classes_real(
        params, seed=99, n_janelas=4, populacionais=populacionais_candidato_zero, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    for tabela in ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado"):
        df_novo = pd.read_hdf(resultado["caminho_output"], tabela)
        df_referencia = pd.read_pickle(_FIXTURES_CANDIDATO_ALVO / f"{tabela}.pkl")
        pd.testing.assert_frame_equal(df_novo, df_referencia, check_like=False)

    df_metadados_novo = pd.read_hdf(resultado["caminho_output"], "metadados_janela")
    df_metadados_referencia = pd.read_pickle(_FIXTURES_CANDIDATO_ALVO / "metadados_janela.pkl")
    colunas_antigas = list(df_metadados_referencia.columns)
    pd.testing.assert_frame_equal(df_metadados_novo[colunas_antigas], df_metadados_referencia, check_like=False)

    assert "popularidade_alvo" in df_metadados_novo.columns
    assert df_metadados_novo["popularidade_alvo"].notna().all()
    assert df_metadados_novo["popularidade_alvo"].tolist() == pytest.approx([1.0 / 3] * len(df_metadados_novo))


def test_alpha_popularidade_none_vs_um_candidato_alvo_identico_mesma_seed(
    stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T10: mesma seed, alpha_popularidade=None vs. alpha_popularidade=1.0
    => candidato_alvo sorteado e IDENTICO janela a janela. Confirma D3
    (independencia entre o sorteio de candidato_alvo e a introducao da
    Dirichlet) na pratica, nao so na teoria da seed distinta -- a seed de
    popularidade e derivada DEPOIS da de candidato_alvo e nunca influencia
    aquele sorteio.

    O spy (`_monkeypatch_election_model_espiao`) registra SÓ o kwarg
    `candidato_alvo` de cada chamada a `ElectionModel` (ver
    `chamadas.append(kwargs["candidato_alvo"])`) -- não registra
    `pesos_popularidade` nem qualquer outro kwarg, então a comparação
    `chamadas_none == chamadas_alpha1` testa exclusivamente a sequência
    de `candidato_alvo`, nunca um efeito indireto de α sobre o que é
    capturado."""
    populacionais_none = ParametrosPopulacionaisStub(n_agentes=50, n_secoes=4, n_candidatos=5, candidato_alvo=None)
    populacionais_alpha1 = ParametrosPopulacionaisStub(
        n_agentes=50, n_secoes=4, n_candidatos=5, candidato_alvo=None, alpha_popularidade=1.0
    )

    chamadas_none: list = []
    _monkeypatch_election_model_espiao(monkeypatch, chamadas_none)
    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=7, n_janelas=10, populacionais=populacionais_none, stub_geracao=stub_geracao, diretorio_output=tmp_path / "none"
    )

    chamadas_alpha1: list = []
    _monkeypatch_election_model_espiao(monkeypatch, chamadas_alpha1)
    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=7, n_janelas=10, populacionais=populacionais_alpha1, stub_geracao=stub_geracao, diretorio_output=tmp_path / "alpha1"
    )

    assert chamadas_none == chamadas_alpha1

# Múltiplas seeds de topo, não uma só -- evita teste flaky dependente de uma
# única realização do processo de Poisson (mesmo raciocínio já usado em
# test_normal_mode.py::test_independencia_fonte_a_e_fonte_b_normal, que usa
# 50 seeds). n_janelas por seed é moderado (30) para manter o teste rápido;
# o total agregado (5 seeds x 30 janelas = 150 janelas por classe) já é
# suficiente para medir uma fração de forma estável.
_SEEDS_TOPO_TESTE_ESTATISTICO = [1, 2, 3, 4, 5]
_N_JANELAS_POR_SEED_TESTE_ESTATISTICO = 30


def _fracao_janelas_vazias_e_acuracia_heuristico(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, params: dict, tmp_path: Path
) -> tuple[float, float]:
    """Roda múltiplas seeds com `params` (delta_t=0.0) e retorna:
    (1) a fração de janelas da classe NEGATIVA sem nenhuma linha em
        fonte_a/fonte_b (proxy de n_eventos=0 -- a tabela simplesmente não
        tem linha para essa janela quando não há evento, ver storage.py);
    (2) a acurácia do heurístico "possui linha em fonte_a OU fonte_b =>
        prevê classe positiva" sobre o conjunto positiva+negativa (medida
        de separabilidade trivial de classe)."""
    n_negativas_vazias = 0
    n_negativas_total = 0
    acertos = 0
    total_janelas = 0

    for seed in _SEEDS_TOPO_TESTE_ESTATISTICO:
        resultado = gerar_par_de_classes_real(
            params,
            seed=seed,
            n_janelas=_N_JANELAS_POR_SEED_TESTE_ESTATISTICO,
            populacionais=populacionais,
            stub_geracao=stub_geracao,
            diretorio_output=tmp_path / f"seed{seed}",
        )
        caminho = resultado["caminho_output"]
        fonte_a = pd.read_hdf(caminho, "fonte_a")
        fonte_b = pd.read_hdf(caminho, "fonte_b")

        janelas_com_linha = set(zip(fonte_a["classe"], fonte_a["window_id"])) | set(
            zip(fonte_b["classe"], fonte_b["window_id"])
        )

        for classe, n in (("negativa", _N_JANELAS_POR_SEED_TESTE_ESTATISTICO), ("positiva", _N_JANELAS_POR_SEED_TESTE_ESTATISTICO)):
            for window_id in range(n):
                possui_linha = (classe, window_id) in janelas_com_linha
                if classe == "negativa":
                    n_negativas_total += 1
                    if not possui_linha:
                        n_negativas_vazias += 1
                previsao_positiva = possui_linha
                acertou = (previsao_positiva and classe == "positiva") or (not previsao_positiva and classe == "negativa")
                acertos += int(acertou)
                total_janelas += 1

    fracao_negativas_vazias = n_negativas_vazias / n_negativas_total
    acuracia_heuristico = acertos / total_janelas
    return fracao_negativas_vazias, acuracia_heuristico


def test_delta_t_zero_deixa_de_zerar_fonte_a_b_da_classe_negativa(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """Teste estatístico (5 seeds, 30 janelas/seed = 150 janelas negativas
    no total) -- confirma que, APÓS o fix, a fração de janelas negativas
    sem nenhuma linha em fonte_a/fonte_b deixa de ser 100% (o achado do
    diagnóstico) e passa a ser consistente com uma janela de observação de
    24.0 (mesma ordem de grandeza já observada nas combinações delta_t=24.0
    do dataset de produção v2, que não têm 100% das janelas vazias)."""
    fracao_vazias, _ = _fracao_janelas_vazias_e_acuracia_heuristico(
        populacionais, stub_geracao, _PARAMS_DELTA_T_ZERO, tmp_path
    )

    assert fracao_vazias < 1.0, (
        f"fração de janelas negativas vazias = {fracao_vazias:.4f} -- esperado < 1.0 após o fix "
        "(antes do fix, era exatamente 1.0 em 100% dos casos com delta_t=0.0)"
    )
    # não deveria ficar degenerada no sentido oposto (quase tudo vazio ainda) --
    # com taxa_fonte_a/taxa_fonte_b=1.0 (stub_geracao da fixture) e janela=24.0,
    # a maioria das janelas deveria ter pelo menos um evento.
    assert fracao_vazias < 0.5, (
        f"fração de janelas negativas vazias = {fracao_vazias:.4f} -- ainda alta demais, "
        "esperava-se tráfego de fundo não-degenerado com janela=24.0"
    )


def test_delta_t_zero_possuir_linha_deixa_de_ser_separador_perfeito_de_classe(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """Teste cruzado de classe (5 seeds, 150 janelas positivas + 150
    negativas) -- confirma que o heurístico "possui linha em fonte_a OU
    fonte_b => prevê positiva" deixa de ter acurácia perfeita (1.0) em
    delta_t=0.0 após o fix. Não é um classificador de verdade, só a
    proporção de acerto desse heurístico simples, medindo diretamente a
    separabilidade trivial de classe identificada no diagnóstico."""
    _, acuracia = _fracao_janelas_vazias_e_acuracia_heuristico(
        populacionais, stub_geracao, _PARAMS_DELTA_T_ZERO, tmp_path
    )

    assert acuracia < 1.0, (
        f"acurácia do heurístico 'possui linha em A/B' = {acuracia:.4f} -- esperado < 1.0 após o fix "
        "(antes do fix, era exatamente 1.0 -- separador perfeito de classe em delta_t=0.0)"
    )


# ---------------------------------------------------------------------------
# T2-T7: superposição de tráfego de fundo na classe positiva (confundidor
# (b), ver CLAUDE.md) -- testam o pipeline completo via
# populacionais.superpor_trafego_fundo_positiva.
# ---------------------------------------------------------------------------


def test_superpor_trafego_fundo_com_taxas_zero_reproduz_saida_da_flag_desligada(
    populacionais: ParametrosPopulacionaisStub, tmp_path
) -> None:
    """T2: flag=True com taxa_fonte_a=taxa_fonte_b=0.0 produz o MESMO
    CONTEÚDO (valor a valor, assert_frame_equal) de flag=False -- fundo
    com taxa zero é sempre vazio (rng.poisson(0)==0), e fundir com uma
    tabela vazia é identidade (ver tests/test_fusao_trafego_fundo.py).

    EXCETO as colunas seed_modelo/seed_fonte_b de metadados_janela: mesmo
    com taxa=0, a flag ligada ainda chama `.spawn()` 3x sobre seed_modelo
    (para derivar as seeds de fundo, que então nunca são de fato usadas
    para gerar nenhum evento) -- isso muta o estado interno do
    SeedSequence (n_children_spawned), que aparece no `repr()` gravado em
    metadados_janela. Mesmo efeito colateral já documentado para
    `candidato_alvo=None`/`alpha_popularidade` (CLAUDE.md, "Efeito
    colateral no spawn_key") -- não é uma regressão desta mudança, é
    consequência do mesmo padrão já aceito no projeto."""
    stub_taxas_zero = ParametrosStubGeracao(tau_kendall=0.5, taxa_fonte_a=0.0, volume_medio_fonte_a=1000.0, taxa_fonte_b=0.0)
    populacionais_flag_off = populacionais
    populacionais_flag_on = ParametrosPopulacionaisStub(
        n_agentes=populacionais.n_agentes, n_secoes=populacionais.n_secoes, n_candidatos=populacionais.n_candidatos,
        superpor_trafego_fundo_positiva=True,
    )

    resultado_off = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=10, populacionais=populacionais_flag_off, stub_geracao=stub_taxas_zero, diretorio_output=tmp_path / "off"
    )
    resultado_on = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=10, populacionais=populacionais_flag_on, stub_geracao=stub_taxas_zero, diretorio_output=tmp_path / "on"
    )

    for tabela in ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado"):
        df_off = pd.read_hdf(resultado_off["caminho_output"], tabela)
        df_on = pd.read_hdf(resultado_on["caminho_output"], tabela)
        pd.testing.assert_frame_equal(df_off, df_on)

    colunas_metadados_sem_seed = ["window_id", "classe", "split", "contrato_ativado", "popularidade_alvo"]
    metadados_off = pd.read_hdf(resultado_off["caminho_output"], "metadados_janela")
    metadados_on = pd.read_hdf(resultado_on["caminho_output"], "metadados_janela")
    pd.testing.assert_frame_equal(metadados_off[colunas_metadados_sem_seed], metadados_on[colunas_metadados_sem_seed])


def test_superpor_trafego_fundo_nao_altera_negativa_nem_fonte_c_nem_metadados_positiva(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """T3: flag=True altera só fonte_a/fonte_b da classe POSITIVA -- classe
    negativa, Fonte C (as 3 tabelas) e os metadados da positiva
    (candidato_alvo via popularidade_alvo, contrato_ativado) permanecem
    idênticos entre flag off/on, mesma seed."""
    populacionais_flag_off = populacionais
    populacionais_flag_on = ParametrosPopulacionaisStub(
        n_agentes=populacionais.n_agentes, n_secoes=populacionais.n_secoes, n_candidatos=populacionais.n_candidatos,
        superpor_trafego_fundo_positiva=True,
    )

    resultado_off = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=5, n_janelas=10, populacionais=populacionais_flag_off, stub_geracao=stub_geracao, diretorio_output=tmp_path / "off"
    )
    resultado_on = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=5, n_janelas=10, populacionais=populacionais_flag_on, stub_geracao=stub_geracao, diretorio_output=tmp_path / "on"
    )

    for tabela in ("fonte_c_secao", "fonte_c_municipio", "fonte_c_estado"):
        df_off = pd.read_hdf(resultado_off["caminho_output"], tabela)
        df_on = pd.read_hdf(resultado_on["caminho_output"], tabela)
        pd.testing.assert_frame_equal(df_off, df_on)

    # seed_modelo/seed_fonte_b excluidas: a flag ligada muta o estado
    # interno do SeedSequence (spawn extra para derivar seeds de fundo),
    # alterando o repr() gravado -- mesmo efeito colateral ja documentado
    # para candidato_alvo=None/alpha_popularidade (ver T2 acima e CLAUDE.md).
    colunas_metadados_sem_seed = ["window_id", "classe", "split", "contrato_ativado", "popularidade_alvo"]
    metadados_off = pd.read_hdf(resultado_off["caminho_output"], "metadados_janela")
    metadados_on = pd.read_hdf(resultado_on["caminho_output"], "metadados_janela")
    pd.testing.assert_frame_equal(metadados_off[colunas_metadados_sem_seed], metadados_on[colunas_metadados_sem_seed])

    fonte_a_off_negativa = pd.read_hdf(resultado_off["caminho_output"], "fonte_a")
    fonte_a_on_negativa = pd.read_hdf(resultado_on["caminho_output"], "fonte_a")
    pd.testing.assert_frame_equal(
        fonte_a_off_negativa[fonte_a_off_negativa["classe"] == "negativa"].reset_index(drop=True),
        fonte_a_on_negativa[fonte_a_on_negativa["classe"] == "negativa"].reset_index(drop=True),
    )
    fonte_b_off_negativa = pd.read_hdf(resultado_off["caminho_output"], "fonte_b")
    fonte_b_on_negativa = pd.read_hdf(resultado_on["caminho_output"], "fonte_b")
    pd.testing.assert_frame_equal(
        fonte_b_off_negativa[fonte_b_off_negativa["classe"] == "negativa"].reset_index(drop=True),
        fonte_b_on_negativa[fonte_b_on_negativa["classe"] == "negativa"].reset_index(drop=True),
    )


def test_superpor_trafego_fundo_positiva_inativa_tem_distribuicao_igual_a_negativa(
    stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """T4 (ajuste 3 do usuário): usa recompensa=0.5 (não um valor que ative
    quase toda janela) para garantir volume real de positiva_inativa --
    assert explícito n_inativa>=100 antes de qualquer comparação
    estatística, para falhar cedo e com mensagem clara se a config não
    gerar massa suficiente, em vez do teste passar trivialmente vazio.

    Com a flag ligada, janelas positiva_inativa recebem SÓ tráfego de
    fundo (nenhum evento do CSC, que não ativou) -- mesma distribuição
    de fonte_a/fonte_b das janelas negativas (mesmas taxa/volume/janela/
    pi). Comparação via medianas (robustas a outliers) de nº de linhas de
    fonte_a e fonte_b por janela, além de KS discreto sobre a contagem de
    linhas de fonte_a por janela."""
    from scipy.stats import ks_2samp

    populacionais = ParametrosPopulacionaisStub(
        n_agentes=100, n_secoes=4, n_candidatos=5, superpor_trafego_fundo_positiva=True,
    )
    params = {**_PARAMS_ATIVA_CONTRATO, "recompensa": 0.5}

    resultado = gerar_par_de_classes_real(
        params, seed=1, n_janelas=300, populacionais=populacionais, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    metadados = pd.read_hdf(resultado["caminho_output"], "metadados_janela")
    fonte_a = pd.read_hdf(resultado["caminho_output"], "fonte_a")

    windows_inativa = set(metadados.loc[(metadados["classe"] == "positiva") & (metadados["contrato_ativado"] == 0.0), "window_id"])
    windows_negativa = set(metadados.loc[metadados["classe"] == "negativa", "window_id"])

    n_inativa = len(windows_inativa)
    assert n_inativa >= 100, (
        f"n_inativa={n_inativa} < 100 -- config não gerou massa suficiente de positiva_inativa para o teste "
        "ser estatisticamente significativo (recompensa=0.5 deveria produzir boa parte das janelas inativas)."
    )

    contagem_a_inativa = fonte_a[(fonte_a["classe"] == "positiva") & (fonte_a["window_id"].isin(windows_inativa))].groupby("window_id").size()
    contagem_a_negativa = fonte_a[(fonte_a["classe"] == "negativa") & (fonte_a["window_id"].isin(windows_negativa))].groupby("window_id").size()
    contagem_a_inativa = contagem_a_inativa.reindex(list(windows_inativa), fill_value=0)
    contagem_a_negativa = contagem_a_negativa.reindex(list(windows_negativa), fill_value=0)

    mediana_inativa = contagem_a_inativa.median()
    mediana_negativa = contagem_a_negativa.median()
    assert abs(mediana_inativa - mediana_negativa) <= 1, (
        f"mediana(nº linhas fonte_a, positiva_inativa)={mediana_inativa} muito diferente de "
        f"mediana(nº linhas fonte_a, negativa)={mediana_negativa} -- deveriam ter a mesma distribuição"
    )

    estatistica, p_valor = ks_2samp(contagem_a_inativa, contagem_a_negativa)
    assert p_valor > 0.01, f"KS rejeitou que positiva_inativa e negativa têm a mesma distribuição (p={p_valor}, D={estatistica})"


def test_superpor_trafego_fundo_usa_mesmos_parametros_da_negativa(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T5: spy nas funções de tráfego de fundo -- confirma que a chamada
    feita para o fundo da classe POSITIVA usa exatamente os mesmos
    taxa/volume_medio/janela/pi que a chamada já feita para a classe
    NEGATIVA (mesmo stub_geracao, mesmo params["delta_t"]/params["pi"]).

    Duas referências distintas precisam de patch: `geracao.py` importa
    `gerar_fonte_a_normal`/`gerar_fonte_b_normal` para o fundo da
    positiva, mas a classe negativa chama essas mesmas funções através de
    `gerar_cenario_normal` (`normal_mode/cenario.py`), que tem sua
    PRÓPRIA referência importada -- um patch só em `geracao_module` não
    capturaria as chamadas da negativa."""
    import src.generator.normal_mode.cenario as cenario_normal_module
    import src.pipeline.geracao as geracao_module

    chamadas_fonte_a = []
    chamadas_fonte_b = []

    fonte_a_original = geracao_module.gerar_fonte_a_normal
    fonte_b_original = geracao_module.gerar_fonte_b_normal

    def _spy_fonte_a(janela, taxa, volume_medio, random_state=None, pi=0.0, random_state_pi=None):
        chamadas_fonte_a.append({"janela": janela, "taxa": taxa, "volume_medio": volume_medio, "pi": pi})
        return fonte_a_original(janela, taxa, volume_medio, random_state=random_state, pi=pi, random_state_pi=random_state_pi)

    def _spy_fonte_b(janela, taxa, random_state=None):
        chamadas_fonte_b.append({"janela": janela, "taxa": taxa})
        return fonte_b_original(janela, taxa, random_state=random_state)

    monkeypatch.setattr(geracao_module, "gerar_fonte_a_normal", _spy_fonte_a)
    monkeypatch.setattr(geracao_module, "gerar_fonte_b_normal", _spy_fonte_b)
    monkeypatch.setattr(cenario_normal_module, "gerar_fonte_a_normal", _spy_fonte_a)
    monkeypatch.setattr(cenario_normal_module, "gerar_fonte_b_normal", _spy_fonte_b)

    populacionais_flag_on = ParametrosPopulacionaisStub(
        n_agentes=populacionais.n_agentes, n_secoes=populacionais.n_secoes, n_candidatos=populacionais.n_candidatos,
        superpor_trafego_fundo_positiva=True,
    )

    gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=1, n_janelas=3, populacionais=populacionais_flag_on, stub_geracao=stub_geracao, diretorio_output=tmp_path
    )

    # 3 janelas positivas (fundo) + 3 negativas = 6 chamadas de cada fonte
    assert len(chamadas_fonte_a) == 6
    assert len(chamadas_fonte_b) == 6
    for chamada in chamadas_fonte_a:
        assert chamada["taxa"] == stub_geracao.taxa_fonte_a
        assert chamada["volume_medio"] == stub_geracao.volume_medio_fonte_a
        assert chamada["pi"] == _PARAMS_ATIVA_CONTRATO["pi"]
    for chamada in chamadas_fonte_b:
        assert chamada["taxa"] == stub_geracao.taxa_fonte_b
    # mesma janela de fundo em todas as chamadas (positiva e negativa) --
    # _janela_trafego_fundo(delta_t) é a mesma função para as duas classes.
    janelas_usadas = {c["janela"] for c in chamadas_fonte_a} | {c["janela"] for c in chamadas_fonte_b}
    assert len(janelas_usadas) == 1


def test_superpor_trafego_fundo_reprodutibilidade_e_independencia_de_seeds(
    populacionais: ParametrosPopulacionaisStub, stub_geracao: ParametrosStubGeracao, tmp_path
) -> None:
    """T6: mesma seed produz HDF5 idêntico (reprodutibilidade); seeds
    novas (fundo A/pi/B da positiva) são independentes das já existentes
    -- mudar só a seed de topo muda o conteúdo do fundo, não quebra."""
    populacionais_flag_on = ParametrosPopulacionaisStub(
        n_agentes=populacionais.n_agentes, n_secoes=populacionais.n_secoes, n_candidatos=populacionais.n_candidatos,
        superpor_trafego_fundo_positiva=True,
    )

    resultado_1a = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=10, n_janelas=5, populacionais=populacionais_flag_on, stub_geracao=stub_geracao, diretorio_output=tmp_path / "1a"
    )
    resultado_1b = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=10, n_janelas=5, populacionais=populacionais_flag_on, stub_geracao=stub_geracao, diretorio_output=tmp_path / "1b"
    )
    resultado_2 = gerar_par_de_classes_real(
        _PARAMS_ATIVA_CONTRATO, seed=11, n_janelas=5, populacionais=populacionais_flag_on, stub_geracao=stub_geracao, diretorio_output=tmp_path / "2"
    )

    for tabela in ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela"):
        df_1a = pd.read_hdf(resultado_1a["caminho_output"], tabela)
        df_1b = pd.read_hdf(resultado_1b["caminho_output"], tabela)
        pd.testing.assert_frame_equal(df_1a, df_1b)

    fonte_a_1 = pd.read_hdf(resultado_1a["caminho_output"], "fonte_a")
    fonte_a_2 = pd.read_hdf(resultado_2["caminho_output"], "fonte_a")
    assert not fonte_a_1.equals(fonte_a_2), "seeds de topo diferentes produziram fonte_a idêntica -- seeds novas não estão variando"
