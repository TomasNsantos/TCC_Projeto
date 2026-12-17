"""Implementação real de `gerar_par_de_classes`: chama o gerador de verdade
(Camada 1 + Camada 2 + `adversarial_mode`/`normal_mode`) para cada janela e
grava o resultado em HDF5. `runner.py` não importa este módulo — só depende
da interface `GerarParDeClasses`; a ligação entre os dois é feita por
`criar_gerador_real`.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import numpy as np

from src.generator.adversarial_mode import fundir_fonte_a, fundir_fonte_b, gerar_cenario_adversarial
from src.generator.layer1_abm import ElectionModel
from src.generator.normal_mode import gerar_cenario_normal
from src.generator.normal_mode.trafego import gerar_fonte_a_normal, gerar_fonte_b_normal
from src.pipeline.config import (
    JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO,
    K_RESULTADO_ALVO,
    ROTULO_LEITURA,
    ParametrosPopulacionaisStub,
    ParametrosStubGeracao,
    derivar_seeds,
    indices_celula_v5,
    run_id,
    semente_rotulada,
)
from src.pipeline.runner import GerarParDeClasses
from src.pipeline.storage import JanelaNegativa, JanelaPositiva, VotosJanela, escrever_run_hdf5

_EIXOS_GRADE = ("g", "pi", "delta_t", "recompensa", "rho", "beta")


def _seed_sequence_para_int(seed_sequence: np.random.SeedSequence) -> int:
    """Deriva um int simples e determinístico de um `SeedSequence`.

    Achado durante a implementação: `copulas.bivariate.clayton.Clayton`
    (usada por `gerar_fonte_b` quando `tau_kendall != 0`) só aceita
    `int`/`np.random.RandomState` para `random_state` — rejeita
    `SeedSequence` e até `np.random.Generator` diretamente (validação
    própria da lib `copulas`, mais restrita que a de `layer2_copula.gerar_fonte_b`,
    que aceita qualquer coisa que `np.random.default_rng` aceite). Nenhum
    teste anterior pegou isso porque nenhum usava `SeedSequence` como seed
    até este pipeline existir. Contorno local (não altero `copula.py`,
    módulo já testado de uma tarefa anterior): derivo um `int` determinístico
    via `SeedSequence.generate_state`, que ambas as APIs aceitam.
    """
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def _janela_trafego_fundo(delta_t: float) -> float:
    """Janela de observação (`janela`) do tráfego de fundo (Fonte A/B) da
    classe negativa — DISTINTA de `ElectionModel.delta_t` (Fase 2/desembolso
    da classe positiva, não afetada por esta função).

    ``delta_t`` continua sendo o valor com ``delta_t != 0.0``; só quando
    ``delta_t == 0.0`` a janela do tráfego de fundo passa a ser
    `JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO` (ver docstring da constante
    em `config.py` para a motivação completa: reusar `delta_t=0.0`
    diretamente zerava `Poisson(taxa*0)`, deixando Fonte A/B da classe
    negativa vazias em 100% das janelas nessa combinação — separador
    trivial de classe, não sinal adversarial).
    """
    if delta_t == 0.0:
        return JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO
    return delta_t


def _votos_da_janela(modelo: ElectionModel, pesos_popularidade: np.ndarray | None) -> VotosJanela:
    """Votos finais, p e candidato-alvo de um modelo já executado (v5). Sem
    Dirichlet, p é uniforme — o valor implícito do sorteio do voto de base."""
    n = modelo.n_candidatos
    return VotosJanela(
        votos=modelo.votos_por_secao_e_candidato(),
        pesos_popularidade=pesos_popularidade if pesos_popularidade is not None else np.full(n, 1.0 / n),
        candidato_alvo=modelo.candidato_alvo,
    )


def gerar_par_de_classes_real(
    params: dict,
    seed: int,
    n_janelas: int,
    populacionais: ParametrosPopulacionaisStub,
    stub_geracao: ParametrosStubGeracao,
    diretorio_output: Path,
) -> dict:
    r"""Gera `n_janelas` janelas de cada classe (positiva/negativa) e grava em HDF5.

    Implementação real da interface `GerarParDeClasses` (`runner.py`).
    `params` é lido só pelas chaves de eixo de grade (``g``, ``pi``,
    ``delta_t``, ``recompensa``, ``rho``, ``beta``) — mesmo que venha com
    chaves extras
    de `populacionais`/`stub_geracao` misturadas (como acontece quando
    chamada via `orquestrar()`, que funde tudo num dict só antes de
    invocar a função injetada), essas chaves extras são ignoradas: os
    objetos `populacionais`/`stub_geracao` recebidos separadamente são a
    única fonte de verdade para tudo que não é eixo de grade, evitando
    ambiguidade entre as duas representações do mesmo valor.

    Mapeamento ``g`` → ``granularidade``/``unidade_alvo`` de `ElectionModel`
    (decisão v0, pendente de revisão — ver CLAUDE.md): ``g`` vira
    `granularidade` diretamente; quando `!= "pool"`, `unidade_alvo=0` —
    stub, sempre válido (toda config populacional tem pelo menos 1
    seção/município/estado), mas não é uma escolha definitiva de qual
    unidade mirar.

    ``threshold_range`` de `ElectionModel` não é parâmetro de
    `GradeFatorial`/`ParametrosPopulacionaisStub` — fica no default da
    própria classe (`(0.2, 0.8)`). Limite de escopo desta camada de
    config, não esquecimento; documentado em CLAUDE.md.

    **`resultado_alvo` — calculado aqui, não é mais o default fixo de
    `ElectionModel` (tarefa posterior à nota acima):**
    `resultado_alvo = K_RESULTADO_ALVO / populacionais.n_candidatos`
    (`config.K_RESULTADO_ALVO`, ver docstring da constante para a
    motivação/achado que levou à mudança). Calculado aqui, não dentro de
    `ElectionModel`, porque esta é a camada que já conhece `n_candidatos`
    como eixo populacional — `ElectionModel.resultado_alvo` continua um
    `float` explícito e agnóstico à fórmula, só recebendo o valor já
    resolvido. Idêntico nos dois blocos (positiva e negativa), já que
    `n_candidatos` é o mesmo `populacionais.n_candidatos` para as duas
    classes — embora `resultado_alvo` seja inofensivo na classe negativa
    (`gerar_cenario_normal` nunca chama `resolver_desembolso()`, então o
    valor nunca é lido), passar o mesmo valor calculado evita deixar a
    negativa com um `resultado_alvo` divergente do da positiva sem razão,
    e mantém as duas chamadas de `ElectionModel(...)` simétricas.

    **Janela de tráfego de fundo (Fonte A/B, classe negativa) — DISTINTA de
    `delta_t` quando `delta_t == 0.0`.** `gerar_cenario_normal` recebe
    `janela=_janela_trafego_fundo(params["delta_t"])`, não
    `params["delta_t"]` diretamente (correção de uma tarefa posterior à
    versão original desta função — ver `config.JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO`
    para a motivação completa). Reusar `delta_t` como `janela` do tráfego
    de fundo era um acoplamento sem justificativa de escopo: com
    `delta_t=0.0`, `Poisson(taxa*0)=0` deixava Fonte A/B da classe negativa
    vazias em 100% das janelas — combinado com a classe positiva
    concentrando eventos em `t=0` sob o mesmo `delta_t=0.0` (comportamento
    correto do lado positivo, não tocado aqui), "possuir alguma linha em
    Fonte A/B" virava separador trivial de classe nas combinações
    `delta_t=0.0`. `_janela_trafego_fundo` é no-op para `delta_t != 0.0`
    (retorna o próprio `delta_t`, comportamento idêntico ao de antes desta
    correção) — só muda algo nas 90 combinações `delta_t=0.0` do design
    fatorial. `ElectionModel(delta_t=params["delta_t"], ...)` (Fase 2) não
    é afetado: essa instância nunca chama `resolver_desembolso()` na classe
    negativa, e `delta_t` ali continua o valor original da grade.

    Fase de derivação de seeds: `derivar_seeds(seed, n_janelas, "positiva"/
    "negativa")` dá exatamente 2 sub-seeds por janela
    (`seed_modelo`, `seed_fonte_b`) — suficiente para a classe positiva
    (`ElectionModel(seed=seed_modelo)` + `gerar_cenario_adversarial(...,
    random_state_fonte_b=seed_fonte_b)`), mas a classe negativa precisa de
    uma TERCEIRA fonte de aleatoriedade independente
    (`gerar_cenario_normal`'s `random_state_fonte_a`). Reusar `seed_modelo`
    diretamente para isso acoplaria deterministicamente o RNG interno do
    `ElectionModel` (Fonte C) ao gerador de tráfego de Fonte A — dois
    `np.random.default_rng` semeados com o MESMO valor compartilham o
    stream de bits subjacente (PCG64), mesmo chamando métodos diferentes;
    isso introduziria um canal de correlação espúria C↔A que nenhum sanity
    check existente cobre (SC1 mede desempenho sob λ=0; SC4 mede A↔B).
    Por isso a seed de Fonte A da classe negativa é derivada LOCALMENTE,
    aqui, via ``seed_modelo.spawn(1)[0]`` — mesmo mecanismo de
    `SeedSequence.spawn` já usado no resto do pipeline, sem alterar o
    contrato de `derivar_seeds` (que continua devolvendo só o par).

    **Quarta fonte de aleatoriedade: a máscara de privacidade π.** Mesmo
    raciocínio acima, agora aplicado a `random_state_pi` (consumido por
    `mascara_sobrevivencia_pi` dentro de `gerar_cenario_adversarial`/
    `gerar_cenario_normal`): reusar `seed_fonte_b` ou `seed_modelo`
    diretamente para isso acoplaria deterministicamente dois RNGs que
    deveriam ser independentes — na classe positiva, `seed_modelo` já
    alimenta `ElectionModel(seed=seed_modelo)`; na negativa, `seed_modelo`
    já alimenta `ElectionModel` E `seed_fonte_a_negativa` também deriva
    dela. Por isso `seed_pi_positiva`/`seed_pi_negativa` são derivadas
    LOCALMENTE, aqui, via `seed_modelo.spawn(1)[0]` — chamada adicional de
    `.spawn()` sobre a mesma `seed_modelo` já usada para
    `seed_fonte_a_negativa`; cada chamada de `.spawn()` devolve um filho
    diferente e independente via `spawn_key` interno incrementado, então
    chamar de novo sobre a mesma `seed_modelo` é seguro e não colide com
    `seed_fonte_a_negativa`.

    **Nota sobre `_seed_sequence_para_int`:** só `seed_fonte_b` passa por
    essa conversão antes de chegar a `gerar_cenario_adversarial`/
    `gerar_cenario_normal`, pela restrição já documentada da lib `copulas`
    (só aceita `int`/`RandomState`, usada quando `tau_kendall != 0`).
    `seed_fonte_a_negativa`, `seed_pi_positiva` e `seed_pi_negativa` usam
    `SeedSequence` diretamente, SEM essa conversão — `mascara_sobrevivencia_pi`
    (assim como `gerar_fonte_a_normal`) flui para `np.random.default_rng`,
    que aceita `SeedSequence` nativamente. Aplicar `_seed_sequence_para_int`
    nessas três sementes seria inofensivo mas criaria uma inconsistência
    de padrão sem motivo real, sugerindo a um leitor futuro que
    `mascara_sobrevivencia_pi` compartilha a restrição da lib `copulas` —
    não compartilha.

    **Quinta fonte de aleatoriedade: sorteio de `candidato_alvo` quando
    `populacionais.candidato_alvo is None`.** Mesmo raciocínio das seções
    acima: `ElectionModel(candidato_alvo=...)` precisa de um valor
    concreto ANTES de o modelo existir, então não há como derivar essa
    seed a partir de nada que já exista no modelo — `seed_candidato_alvo =
    seed_modelo.spawn(1)[0]`, chamada antes de qualquer outro `.spawn()`
    sobre aquela `seed_modelo`, tanto na classe positiva quanto na
    negativa. Sorteado via
    `int(np.random.default_rng(seed_candidato_alvo).integers(0, populacionais.n_candidatos))`
    — o `int(...)` explícito evita vazar `np.int64` para um campo que é
    `int` puro em todo o resto do código. Quando `candidato_alvo` é um
    `int` explícito (não `None`), nenhuma seed nova é derivada e nenhum
    número aleatório extra é consumido — comportamento idêntico ao de
    antes desta funcionalidade.

    **Sorteio independente entre classe positiva e negativa do MESMO
    `window_id` — decisão deliberada, não um descuido a "corrigir" numa
    tarefa futura.** As duas classes usam `seed_modelo`s distintas
    (raízes diferentes de `derivar_seeds`, por construção), então os
    sorteios de `candidato_alvo` nunca compartilham entropia entre si —
    a mesma janela pode ter candidatos-alvo diferentes nas duas classes.

    **Efeito colateral no `spawn_key` das seeds já existentes, nas DUAS
    classes, quando `candidato_alvo is None`:** como
    `seed_candidato_alvo` precisa ser derivada ANTES da construção do
    `ElectionModel` (é argumento do construtor), ela passa a ser o
    PRIMEIRO `.spawn()` chamado sobre `seed_modelo` nesse caminho,
    empurrando os spawns seguintes em uma posição: na classe positiva,
    `seed_pi_positiva` passa de `spawn_key=0` para `spawn_key=1`; na
    classe negativa, `seed_fonte_a_negativa`/`seed_pi_negativa` passam de
    `spawn_key=0,1` para `spawn_key=1,2`. Isso muda os valores numéricos
    dessas seeds em relação ao código anterior a esta tarefa, mas SÓ no
    caminho `candidato_alvo=None` — que não era executável antes
    (`geracao.py` não reconhecia `None`), então não há HDF5 de produção
    nesse caminho para quebrar. Quando `candidato_alvo` é um `int`
    explícito (branch sem sorteio, sem `.spawn()` novo), a ordem/valores
    de `seed_pi_positiva`/`seed_fonte_a_negativa`/`seed_pi_negativa`
    permanecem BYTE-A-BYTE idênticos ao código anterior — verificado
    empiricamente em teste (`tests/fixtures/candidato_alvo_retrocompat/`),
    não só argumentado.

    **Sexta fonte de aleatoriedade: popularidade diferencial entre
    candidatos (confundidor (a), ver CLAUDE.md) quando
    `populacionais.alpha_popularidade is not None`.** Mesmo padrão de
    `seed_candidato_alvo`: `seed_popularidade = seed_modelo.spawn(1)[0]`,
    derivada ANTES da construção do `ElectionModel` (pesos precisam
    existir para passar `pesos_popularidade=...` ao construtor), como
    filho DISTINTO de `seed_candidato_alvo` — nunca a mesma seed nem
    derivada dela, para preservar a independência entre o sorteio do
    candidato-alvo e o sorteio de popularidade (D3). `pesos_popularidade
    = np.random.default_rng(seed_popularidade).dirichlet([alpha]*n_candidatos)`.
    Quando `alpha_popularidade is None` (default), nenhuma seed nova é
    derivada e `ElectionModel` recebe `pesos_popularidade=None` —
    comportamento idêntico ao de antes desta funcionalidade.

    **Efeito colateral adicional no `spawn_key`, só no caminho
    `alpha_popularidade is not None`:** `seed_popularidade` entra na
    sequência de `.spawn()` IMEDIATAMENTE depois de `seed_candidato_alvo`
    (se este também estiver ativo) e ANTES de `seed_pi_positiva`/
    `seed_fonte_a_negativa`/`seed_pi_negativa`, empurrando essas últimas
    em mais uma posição — mesmo tipo de efeito já documentado para
    `candidato_alvo=None` acima, igualmente aceitável aqui (caminho novo,
    sem produção prévia) e igualmente ausente no caminho `None` (nenhum
    spawn novo, valores byte-a-byte preservados).

    `popularidade_alvo` (= `pesos_popularidade[candidato_alvo]` quando
    há Dirichlet, ou `1/n_candidatos` — o valor implícito exato do
    sorteio uniforme — quando não há) é acumulada num dict por classe,
    indexado por `window_id`, por FORA das tuplas `JanelaPositiva`/
    `JanelaNegativa` (que permanecem com 4 elementos, sem nenhuma mudança
    de shape) — os dois dicts são passados para `escrever_run_hdf5`
    como parâmetros adicionais, default `None` nas chamadas que não os
    fornecem.

    **Sétima, oitava e nona fontes de aleatoriedade: superposição de
    tráfego de fundo na classe positiva (confundidor (b), ver
    CLAUDE.md) quando `populacionais.superpor_trafego_fundo_positiva`.**
    Hoje Fonte A/B da positiva são só o desembolso do CSC/cópula — em
    janelas `positiva_inativa` (contrato não ativou), ficam 100% vazias
    por construção, um separador estrutural de classe sem relação com o
    sinal adversarial. Quando a flag está ativa, DEPOIS de
    `gerar_cenario_adversarial` retornar (que permanece intocada e
    pura, não recebe nenhum parâmetro novo — decisão D5), três seeds
    novas são derivadas de `seed_modelo`, na sequência, DEPOIS de
    `seed_pi_positiva`: `seed_fundo_a_positiva` (tráfego de fundo de
    Fonte A), `seed_pi_fundo_a_positiva` (máscara π aplicada a esse
    fundo — independente de `seed_pi_positiva`, que já mascara o
    desembolso do CSC) e `seed_fundo_b_positiva` (tráfego de fundo de
    Fonte B). Nenhuma delas reusa `seed_fonte_b` (que já alimenta a
    cópula Clayton) nem `seed_pi_positiva` — são seeds inteiramente
    novas, só derivadas quando a flag está ativa.

    `gerar_fonte_a_normal`/`gerar_fonte_b_normal` (as MESMAS funções já
    usadas pela classe negativa, `normal_mode/trafego.py`, não
    reimplementadas) geram esse fundo com os MESMOS
    `stub_geracao.taxa_fonte_a`/`volume_medio_fonte_a`/`taxa_fonte_b` e
    a MESMA `_janela_trafego_fundo(params["delta_t"])` já usados pela
    negativa, e o MESMO `modelo.pi` (lido do `ElectionModel` recebido,
    nunca duplicado como parâmetro solto — mesmo padrão já usado em
    `gerar_cenario_normal`/`gerar_cenario_adversarial`). O resultado é
    fundido ao `cenario` original via `dataclasses.replace` +
    `adversarial_mode.fundir_fonte_a`/`fundir_fonte_b` (funções puras,
    ver `fusao_trafego_fundo.py`) — `CenarioAdversarial` é
    `@dataclass(frozen=True)`, então `cenario` é substituído por uma
    nova instância, nunca mutado in-place.

    Quando a flag está desligada (default `False`): nenhuma seed nova é
    derivada, nenhuma chamada a `gerar_fonte_a_normal`/
    `gerar_fonte_b_normal` ocorre, `cenario` permanece exatamente o que
    `gerar_cenario_adversarial` retornou — comportamento idêntico ao de
    antes desta funcionalidade (reproduz o v3), mesmo princípio de
    retrocompatibilidade estrita já usado por `alpha_popularidade=None`/
    `candidato_alvo` int explícito.

    **Com ``versao_sementes="v5"``**, grava também os votos por seção e
    candidato, o vetor p e ``candidato_alvo`` (ver ``storage.VotosJanela``).
    São lidos do modelo depois de cada cenário, sem nenhuma seed nova.

    **Com ``modo_fonte_b="leitura_unica"``**, a semente da leitura deriva de
    ``seed_fonte_b`` por ``semente_rotulada``, sem spawn. Os dois modos são
    pareados: só os eventos do contrato na Fonte B diferem.

    Falhas são capturadas por janela individual, não abortam o lote — só
    propaga (`RuntimeError`) se TODAS as janelas de uma classe falharem
    (sinal de erro sistemático, não pontual).

    Parameters
    ----------
    params : dict
        Combinação da grade — só ``g``/``pi``/``delta_t``/``recompensa``/
        ``rho``/``beta`` são lidos.
    seed : int
    n_janelas : int
        Por classe (positiva e negativa geram `n_janelas` cada).
    populacionais : ParametrosPopulacionaisStub
    stub_geracao : ParametrosStubGeracao
    diretorio_output : Path
        Diretório onde o HDF5 é gravado (criado se não existir). O nome do
        arquivo é ``f"{run_id}.h5"``, recomputado aqui só a partir dos
        eixos de grade — consistente com o `run_id` que `orquestrar()` já
        usa para esta mesma combinação no manifesto.

    Returns
    -------
    dict
        ``{"n_janelas_ok", "n_janelas_falha", "n_contrato_nao_ativado",
        "caminho_output"}`` — formato que `orquestrar()` espera.

    Raises
    ------
    ValueError
        Se ``populacionais.n_candidatos <= 1`` — checado logo no topo,
        antes de qualquer geração de janela (`gerar_cenario_normal` exige
        `n_candidatos > 1`; sem essa checagem antecipada, o erro só
        apareceria depois de já ter gerado as janelas positivas inteiras).
    RuntimeError
        Se todas as janelas de uma classe falharem.
    """
    if populacionais.n_candidatos <= 1:
        raise ValueError(
            "populacionais.n_candidatos deve ser > 1 para gerar a classe negativa "
            f"(recebido {populacionais.n_candidatos}) — gerar_cenario_normal exige voto de "
            "base ativo (n_candidatos=1 degenera o resultado para zero em todo lugar). "
            "Ajuste ParametrosPopulacionaisStub antes de rodar o pipeline."
        )

    granularidade = params["g"]
    unidade_alvo = 0 if granularidade != "pool" else None
    resultado_alvo = K_RESULTADO_ALVO / populacionais.n_candidatos

    argumentos_semente: dict = {"versao_sementes": populacionais.versao_sementes}
    if populacionais.versao_sementes == "v5":
        idx_recompensa, idx_rho = indices_celula_v5(params["recompensa"], params["rho"])
        argumentos_semente |= {"idx_recompensa": idx_recompensa, "idx_rho": idx_rho, "delta_t": params["delta_t"]}
    seeds_positivas = derivar_seeds(seed, n_janelas, "positiva", **argumentos_semente)
    seeds_negativas = derivar_seeds(seed, n_janelas, "negativa", **argumentos_semente)

    grava_votos = populacionais.versao_sementes == "v5"
    votos_positivas: dict[int, VotosJanela] = {}
    votos_negativas: dict[int, VotosJanela] = {}

    janelas_positivas: list[JanelaPositiva] = []
    popularidade_alvo_positivas: dict[int, float] = {}
    falhas_positivas = 0
    ultimo_erro_positiva: Exception | None = None
    for window_id, (seed_modelo, seed_fonte_b) in enumerate(seeds_positivas):
        try:
            if populacionais.candidato_alvo is None:
                seed_candidato_alvo = seed_modelo.spawn(1)[0]
                candidato_alvo = int(np.random.default_rng(seed_candidato_alvo).integers(0, populacionais.n_candidatos))
            else:
                candidato_alvo = populacionais.candidato_alvo

            if populacionais.alpha_popularidade is not None:
                seed_popularidade = seed_modelo.spawn(1)[0]
                pesos_popularidade = np.random.default_rng(seed_popularidade).dirichlet(
                    [populacionais.alpha_popularidade] * populacionais.n_candidatos
                )
            else:
                pesos_popularidade = None

            modelo = ElectionModel(
                n_agentes=populacionais.n_agentes,
                alpha_beta=populacionais.alpha_beta,
                prop_racional=populacionais.prop_racional,
                n_secoes=populacionais.n_secoes,
                n_candidatos=populacionais.n_candidatos,
                candidato_alvo=candidato_alvo,
                prob_conformidade=populacionais.prob_conformidade,
                recompensa=params["recompensa"],
                resultado_alvo=resultado_alvo,
                delta_t=params["delta_t"],
                rho=params["rho"],
                beta=params["beta"],
                pi=params["pi"],
                granularidade=granularidade,
                unidade_alvo=unidade_alvo,
                pesos_popularidade=pesos_popularidade,
                seed=seed_modelo,
            )
            seed_pi_positiva = seed_modelo.spawn(1)[0]
            cenario = gerar_cenario_adversarial(
                modelo,
                stub_geracao.tau_kendall,
                _seed_sequence_para_int(seed_fonte_b),
                random_state_pi=seed_pi_positiva,
                modo_fonte_b=populacionais.modo_fonte_b,
                random_state_leitura=semente_rotulada(seed_fonte_b, ROTULO_LEITURA),
            )

            if populacionais.superpor_trafego_fundo_positiva:
                seed_fundo_a_positiva = seed_modelo.spawn(1)[0]
                seed_pi_fundo_a_positiva = seed_modelo.spawn(1)[0]
                seed_fundo_b_positiva = seed_modelo.spawn(1)[0]
                janela_fundo = _janela_trafego_fundo(params["delta_t"])
                fundo_a = gerar_fonte_a_normal(
                    janela_fundo,
                    stub_geracao.taxa_fonte_a,
                    stub_geracao.volume_medio_fonte_a,
                    random_state=seed_fundo_a_positiva,
                    pi=modelo.pi,
                    random_state_pi=seed_pi_fundo_a_positiva,
                )
                fundo_b = gerar_fonte_b_normal(janela_fundo, stub_geracao.taxa_fonte_b, random_state=seed_fundo_b_positiva)
                cenario = dataclasses.replace(
                    cenario,
                    fonte_a=fundir_fonte_a(fundo_a, cenario.fonte_a),
                    fonte_b=fundir_fonte_b(fundo_b, cenario.fonte_b),
                )

            votos_janela = _votos_da_janela(modelo, pesos_popularidade) if grava_votos else None
            janelas_positivas.append((window_id, cenario, seed_modelo, seed_fonte_b))
            if votos_janela is not None:
                votos_positivas[window_id] = votos_janela
            popularidade_alvo_positivas[window_id] = (
                float(pesos_popularidade[candidato_alvo])
                if pesos_popularidade is not None
                else 1.0 / populacionais.n_candidatos
            )
        except Exception as erro:  # noqa: BLE001 - falha por janela nao aborta o lote
            falhas_positivas += 1
            ultimo_erro_positiva = erro

    if falhas_positivas == n_janelas:
        raise RuntimeError(
            f"Todas as {n_janelas} janelas da classe positiva falharam — erro sistemático, "
            f"não pontual. Último erro: {ultimo_erro_positiva}"
        )

    janelas_negativas: list[JanelaNegativa] = []
    popularidade_alvo_negativas: dict[int, float] = {}
    falhas_negativas = 0
    ultimo_erro_negativa: Exception | None = None
    for window_id, (seed_modelo, seed_fonte_b) in enumerate(seeds_negativas):
        try:
            if populacionais.candidato_alvo is None:
                seed_candidato_alvo = seed_modelo.spawn(1)[0]
                candidato_alvo = int(np.random.default_rng(seed_candidato_alvo).integers(0, populacionais.n_candidatos))
            else:
                candidato_alvo = populacionais.candidato_alvo

            if populacionais.alpha_popularidade is not None:
                seed_popularidade = seed_modelo.spawn(1)[0]
                pesos_popularidade = np.random.default_rng(seed_popularidade).dirichlet(
                    [populacionais.alpha_popularidade] * populacionais.n_candidatos
                )
            else:
                pesos_popularidade = None

            modelo = ElectionModel(
                n_agentes=populacionais.n_agentes,
                alpha_beta=populacionais.alpha_beta,
                prop_racional=populacionais.prop_racional,
                n_secoes=populacionais.n_secoes,
                n_candidatos=populacionais.n_candidatos,
                candidato_alvo=candidato_alvo,
                prob_conformidade=populacionais.prob_conformidade,
                recompensa=0.0,
                resultado_alvo=resultado_alvo,
                delta_t=params["delta_t"],
                rho=params["rho"],
                beta=params["beta"],
                pi=params["pi"],
                granularidade=granularidade,
                unidade_alvo=unidade_alvo,
                pesos_popularidade=pesos_popularidade,
                seed=seed_modelo,
            )
            seed_fonte_a_negativa = seed_modelo.spawn(1)[0]
            seed_pi_negativa = seed_modelo.spawn(1)[0]
            cenario = gerar_cenario_normal(
                modelo,
                janela=_janela_trafego_fundo(params["delta_t"]),
                taxa_fonte_a=stub_geracao.taxa_fonte_a,
                volume_medio_fonte_a=stub_geracao.volume_medio_fonte_a,
                taxa_fonte_b=stub_geracao.taxa_fonte_b,
                random_state_fonte_a=seed_fonte_a_negativa,
                random_state_fonte_b=seed_fonte_b,
                random_state_pi=seed_pi_negativa,
            )
            votos_janela = _votos_da_janela(modelo, pesos_popularidade) if grava_votos else None
            janelas_negativas.append((window_id, cenario, seed_modelo, seed_fonte_b))
            if votos_janela is not None:
                votos_negativas[window_id] = votos_janela
            popularidade_alvo_negativas[window_id] = (
                float(pesos_popularidade[candidato_alvo])
                if pesos_popularidade is not None
                else 1.0 / populacionais.n_candidatos
            )
        except Exception as erro:  # noqa: BLE001 - falha por janela nao aborta o lote
            falhas_negativas += 1
            ultimo_erro_negativa = erro

    if falhas_negativas == n_janelas:
        raise RuntimeError(
            f"Todas as {n_janelas} janelas da classe negativa falharam — erro sistemático, "
            f"não pontual. Último erro: {ultimo_erro_negativa}"
        )

    eixos_grade = {eixo: params[eixo] for eixo in _EIXOS_GRADE}
    diretorio_output.mkdir(parents=True, exist_ok=True)
    caminho_output = diretorio_output / f"{run_id(eixos_grade, seed)}.h5"

    escrever_run_hdf5(
        caminho_output,
        janelas_positivas,
        janelas_negativas,
        popularidade_alvo_positivas=popularidade_alvo_positivas,
        popularidade_alvo_negativas=popularidade_alvo_negativas,
        votos_positivas=votos_positivas if grava_votos else None,
        votos_negativas=votos_negativas if grava_votos else None,
        n_candidatos=populacionais.n_candidatos if grava_votos else None,
    )

    n_contrato_nao_ativado = sum(1 for _, cenario, _, _ in janelas_positivas if not cenario.contrato_ativado)

    return {
        "n_janelas_ok": len(janelas_positivas) + len(janelas_negativas),
        "n_janelas_falha": falhas_positivas + falhas_negativas,
        "n_contrato_nao_ativado": n_contrato_nao_ativado,
        "caminho_output": str(caminho_output),
    }


def criar_gerador_real(
    populacionais: ParametrosPopulacionaisStub,
    stub_geracao: ParametrosStubGeracao,
    diretorio_output: Path,
) -> GerarParDeClasses:
    """Fecha `populacionais`/`stub_geracao`/`diretorio_output` via
    `functools.partial`, devolvendo um callable de 3 argumentos
    (`params, seed, n_janelas`) compatível com `runner.orquestrar()`.

    Não pedido explicitamente, mas necessário para ligar
    `gerar_par_de_classes_real` (6 parâmetros, bom para teste direto) ao
    contrato `GerarParDeClasses` (3 parâmetros) que `orquestrar()` já
    espera.
    """
    return functools.partial(
        gerar_par_de_classes_real,
        populacionais=populacionais,
        stub_geracao=stub_geracao,
        diretorio_output=diretorio_output,
    )
