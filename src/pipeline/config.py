"""Configuração da grade fatorial: dataclasses, expansão em combinações e seeds.

Camada de configuração pura — não chama nenhum dos geradores
(`ElectionModel`, `gerar_cenario_adversarial`, `gerar_cenario_normal`). O
runner que efetivamente executa cada combinação fica para uma tarefa futura.

Design fatorial (PLANO §5.2.2, §5.4.3): β ∈ {1, 5, 20} é explicitamente
listado como "experimento de robustez", separado dos outros cinco eixos do
fatorial principal (π × g × Δt × λ × ρ) — §5.4.3 confirma que o experimento
de β é "separado do fatorial principal, fixando a configuração de melhor
desempenho" dele. Por isso ``expandir_grade`` (grid principal) e
``expandir_grade_robustez`` (experimento de β) são duas funções distintas,
não uma só com uma flag — a separação reflete a estrutura do experimento no
PLANO, não é uma escolha de implementação.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from src.generator.adversarial_mode import MODOS_FONTE_B

N_JANELAS_POR_CLASSE_PADRAO: int = 1000
"""Janelas por classe (PLANO §5.2.4: "1.000 janelas... por classe") — único
valor nesta tarefa com lastro direto no PLANO; todo o resto em
``ParametrosPopulacionaisStub``/``ParametrosStubGeracao`` é stub v0 sem
calibração (ver CLAUDE.md)."""

K_RESULTADO_ALVO: float = 2.0
"""Multiplicador usado por `src.pipeline.geracao.gerar_par_de_classes_real`
para calcular ``ElectionModel.resultado_alvo = K_RESULTADO_ALVO /
n_candidatos`` — substitui o antigo default fixo (`0.5`, maioria absoluta),
que ficava acima do alcance de qualquer nível de ``recompensa`` do grid
principal com ``n_candidatos=5`` (baseline de voto uniforme ~0.20; achado:
``resultado_alvo=0.5`` produzia 0%/100%/100% de ativação em
``recompensa ∈ {0.5, 1.0, 1.5}``, não uma variação gradual — ver CLAUDE.md).
Escalar por `n_candidatos` (em vez de um valor fixo) mantém a interpretação
"o adversário precisa de `K_RESULTADO_ALVO` vezes o resultado que teria por
puro acaso" válida se `n_candidatos` mudar numa rodada futura (PLANO cita
explorar 6-10 candidatos). ``k=2.0`` é uma suposição v0 sem calibração
formal — mesma categoria de `tau_kendall`/`taxa_fonte_a`/`volume_medio_fonte_a`/
`taxa_fonte_b`, decidida por smoke test empírico (não por literatura), não
consenso com orientadores. Vive aqui (não em `ElectionModel`) porque é a
camada que já conhece `n_candidatos` como eixo populacional/design fatorial
— `ElectionModel.resultado_alvo` continua um `float` explícito, agnóstico a
essa fórmula, consistente com o resto do módulo (mesmo padrão de
`resultado_alvo`/`threshold_range` já documentado como fora do escopo de
`GradeFatorial`/`ParametrosPopulacionaisStub`)."""

JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO: float = 24.0
"""Janela de observação (`janela`) usada por
`src.pipeline.geracao.gerar_par_de_classes_real` ao chamar
`gerar_cenario_normal`/`gerar_fonte_a_normal`/`gerar_fonte_b_normal` da
classe negativa, especificamente quando ``delta_t == 0.0``.

**Achado que motivou esta constante:** antes desta tarefa, `geracao.py`
reusava `params["delta_t"]` diretamente como `janela` do tráfego de fundo
(Fonte A/B) — acoplamento sem justificativa de escopo, já que `delta_t`
(PLANO §5.1.2, "atraso de divulgação") e a janela de observação do tráfego
de fundo independente (outros contratos legítimos, sem relação com a
eleição sendo simulada — ver docstring de `normal_mode/trafego.py`) são
conceitos distintos. Com `delta_t=0.0` (nível legítimo do design fatorial,
`Δt ∈ {0h, 2h, 24h}`), isso zerava `Poisson(taxa * 0) = 0` e a classe
negativa ficava com Fonte A/B vazias em 100% das janelas — combinado com a
classe positiva concentrando eventos em `t=0` sob o mesmo `delta_t=0.0`
(comportamento correto do lado positivo, não tocado por esta mudança, ver
`layer2_copula/copula.py::gerar_fonte_b`, caso `janela<=0`), a mera
presença de linhas em Fonte A/B virava um separador trivial de classe nas
90 combinações com `delta_t=0.0` do design fatorial — não um sinal
adversarial real. Ver CLAUDE.md para o diagnóstico completo.

**Por que 24.0 e não outro valor:** é o maior nível de `delta_t` já
presente no design fatorial (`Δt ∈ {0h, 2h, 24h}`, PLANO §5.2.2) — reusa
uma magnitude já validada/gerada no dataset (a janela de 24h já produz
tráfego de fundo com contagem de eventos não-degenerada, ver os arquivos
`delta_t-24.0000` do dataset de produção v2) em vez de introduzir uma nova
ordem de grandeza sem lastro. Suposição v0 sem calibração formal — mesma
categoria de pendência de `K_RESULTADO_ALVO`/`tau_kendall`/`taxa_fonte_a`.

**Escopo — só a classe negativa, só `delta_t=0.0`:** para
`delta_t ∈ {2.0, 24.0}` (180 das 270 combinações do dataset v2), a janela
de tráfego de fundo continua sendo exatamente `delta_t` — comportamento
idêntico ao de antes desta tarefa, sem regressão. A classe positiva (Fase
2/desembolso, `ElectionModel.delta_t`, `_amostrar_timestamps_desembolso`,
`aplicar_batching`, `layer2_copula.gerar_fonte_b`) não é afetada em
nenhum caso — usa `params["delta_t"]` diretamente, sem alteração."""

SEEDS_PRODUCAO_V4: list[int] = [1, 2, 3, 4, 5]
"""Seeds de topo do grid fatorial principal do v4 — retomada do valor
original do PLANO (5 seeds), não uma nova decisão de design: o v3 foi
gerado com só 2 (`scripts/gerar_dataset_producao_v3.py::SEEDS_PRODUCAO`),
uma redução prática registrada como pendência em aberto no CLAUDE.md ("2
seeds em vez de 5"). Esta constante não existe em `config.py` por acaso —
`GradeFatorial.seeds`/`expandir_grade`/`run_id`/`derivar_seeds` já são
genéricos sobre o tamanho da lista (confirmado por auditoria antes desta
tarefa: nenhum consumidor do pipeline assume exatamente 2 seeds) — isto é
só a fonte única de verdade que um futuro script de geração v4 deve
referenciar, mesmo espírito de `K_RESULTADO_ALVO`/`ALPHA_POPULARIDADE_V4`/
`JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO`.

**As seeds DE TOPO 1 e 2 são os mesmos valores inteiros usados no v3**
(mesma raiz de `np.random.SeedSequence`, mesmo `derivar_seeds`) — **mas
isso não significa que uma geração v4 com essas seeds reproduza o v3
arquivo a arquivo**: o v4 roda com `alpha_popularidade=1.0` (confundidor
(a)) e `superpor_trafego_fundo_positiva=True` (confundidor (b)) LIGADOS,
e são justamente essas duas flags LIGADAS que mudam o conteúdo gerado em
relação ao v3 — com as duas flags desligadas o código reproduz o v3
tabela a tabela (já verificado em V1, ver CLAUDE.md). Só os valores
inteiros de seed coincidem; o dataset resultante de uma eventual rodada
v4 (com as flags ligadas) não é comparável linha a linha com
`output/dataset_producao_v3/`. 3 seeds novas (3, 4, 5) estendem o grid
além do que o v3 cobriu.

Não é um eixo do `GradeFatorial` em si — `seeds: list[int]` já aceita
qualquer lista; esta constante só fixa QUAL lista usar para o v4."""

ALPHA_POPULARIDADE_V4: float = 1.0
"""Concentração (α) da Dirichlet(α·1_n) usada para sortear
`ElectionModel.pesos_popularidade` por janela — mecanismo do confundidor
(a) (heterogeneidade de apoio orgânico entre candidatos, ver CLAUDE.md).
α=1 (simétrico) é o valor de desenvolvimento desta tarefa, não uma
calibração formal — mesma categoria de pendência de `K_RESULTADO_ALVO`/
`tau_kendall`/`taxa_fonte_a`.

Referências citadas para justificar a ordem de grandeza (a conferir no
texto primário — não verificadas linha a linha nesta tarefa). Três
papéis distintos, não uma cadeia de adaptação de um autor sobre o
outro: Berg (1985) fundamenta a família Dirichlet via urna de Pólya —
adaptada aqui de perfis ordenados para o caso de escolha única (não
eleição com múltiplos assentos); não é uma afirmação de que α=1
corresponde a independência de alternativas irrelevantes (IAC). Stoetzer
et al. (2019) usa regressão Dirichlet para shares de voto. Laakso &
Taagepera (1979) entra só como índice para INTERPRETAR α, não como fonte
do valor de α em si — com n=5 candidatos e α=1, o número efetivo de
candidatos (ENC) esperado é ≈3,2, cálculo próprio (simulação do índice
sobre Dirichlet(1,...,1), n=5), não um valor reportado por Laakso &
Taagepera. Limitação conhecida da Dirichlet simétrica: impõe covariância
rígida entre as coordenadas (Cov(p_i, p_j) < 0 para todo par, com
magnitude fixada por α e n) — não modela padrões de popularidade
correlacionados por outros fatores (região, bloco ideológico); fora de
escopo desta tarefa."""

VERSOES_SEMENTES: tuple[str, ...] = ("v4", "v5")
"""Versões de ``derivar_seeds``. ``"v4"`` reproduz todos os datasets até o v4;
``"v5"`` inclui a célula (recompensa × ρ) na semente da janela."""

RECOMPENSAS_V5: tuple[float, ...] = (0.5, 1.0, 1.5)
RHOS_V5: tuple[float, ...] = (0.0, 0.5, 1.0)
"""Níveis canônicos da v5. A POSIÇÃO de cada valor entra na semente: reordenar
ou inserir no meio muda os dados gerados. Níveis novos só no fim."""

DELTA_T_V5: float = 24.0
"""Único Δt aceito com sementes v5 (docs/desenho_v5.md, §3)."""

ROTULO_REFERENCIA = 0x52454631
ROTULO_LEITURA = 0x4C454954
"""Rótulos de ``semente_rotulada``: a referência da Fonte C
(``features_agregadas``) e a leitura única do oráculo (``geracao``). Os filhos
criados por ``.spawn()`` são numerados 0, 1, 2…, então rótulos grandes não
colidem com nenhum deles. Mudar um valor muda todos os sorteios dele."""

SEEDS_PRODUCAO_V5: list[int] = list(range(1, 11))
"""Seeds de topo da rodada v5 (docs/desenho_v5.md, §3)."""

_N_SECOES_DEFAULT: int = 5
"""Default de ``ParametrosPopulacionaisStub.n_secoes`` — extraído como
constante de módulo (não só um literal no default do campo) porque também
serve de referência única para a checagem de ambiguidade em
``eleitores_por_secao``: é o valor contra o qual ``__post_init__`` compara
para decidir se ``n_secoes`` "foi deixado no default" ou "foi setado
explicitamente". Uma dataclass não distingue "passado explicitamente com o
mesmo valor do default" de "não passado" — comparar contra este literal é
uma limitação conhecida e aceita (ver docstring de
``ParametrosPopulacionaisStub``), não contornada com um sentinel/Optional
mais complexo."""

_CASAS_DECIMAIS_RUN_ID: int = 4
"""Casas decimais fixas usadas para formatar floats em ``run_id`` — garante
que a string não varie por causa de representação de ponto flutuante."""

_CLASSES_VALIDAS = ("positiva", "negativa")


@dataclass
class GradeFatorial:
    """Eixos do design fatorial principal (PLANO §5.2.2), exceto β.

    Attributes
    ----------
    g : list[str]
        Rótulos de granularidade eleitoral. O mapeamento exato para
        ``ElectionModel.granularidade``/``unidade_alvo`` — que tem um
        quarto valor, ``"pool"``, fora do ``g ∈ {seção, município, estado}``
        do PLANO — fica para quando o runner existir; não decidido aqui.
    pi : list[float]
        Nível de privacidade (π), primeiro eixo do fatorial principal do
        PLANO ("π × g × Δt × λ × ρ", §5.2.2) — valores tipicamente em
        ``{0.50, 0.75, 0.90, 0.95}`` conforme o PLANO, mas sem default
        aqui: é o caller que decide os valores, mesma convenção de
        ``g``/``rho``/etc. Não confundir com o π já consumido por
        ``ElectionModel``/``gerar_fonte_a_normal`` (tarefas anteriores) —
        este campo só expõe π como eixo do GRID; a conexão entre uma
        combinação expandida e a construção real de ``ElectionModel``
        continua acontecendo em ``src/pipeline/geracao.py``, que ainda não
        lê a chave ``"pi"`` do dict retornado por ``expandir_grade``
        (pendência registrada em CLAUDE.md, não resolvida nesta tarefa).
    delta_t : list[float]
        Atraso de divulgação (Δt do design fatorial).
    recompensa : list[float]
        Proxy stub de λ (intensidade adversarial) já usado em
        ``ElectionModel`` — não posso nomear o campo ``lambda``, é palavra
        reservada em Python. Sem valor calibrado, mesma ressalva do resto
        do projeto (ver CLAUDE.md).
    rho : list[float]
        Grau de coordenação (ρ).
    beta : list[int]
        Fragmentação (β). Existe como campo aqui para completude da grade,
        mas **não é cruzado** por ``expandir_grade`` — β só varia no
        experimento de robustez (``expandir_grade_robustez``, ver docstring
        do módulo). Não fica sem uso por descuido; é a estrutura do PLANO.
    seeds : list[int]
        Sementes de topo, uma árvore de derivação por seed (ver
        ``derivar_seeds``).
    """

    g: list[str]
    pi: list[float]
    delta_t: list[float]
    recompensa: list[float]
    rho: list[float]
    beta: list[int]
    seeds: list[int]


@dataclass
class ParametrosPopulacionaisStub:
    """Parâmetros populacionais.

    ``n_agentes``, ``alpha_beta`` e ``prop_racional`` foram travados com
    os orientadores (Item 1, reunião 2026-09): ``alpha_beta=(2.0, 2.0)`` e
    ``prop_racional=0.9`` já coincidem com os defaults abaixo;
    ``n_agentes=500`` (principal) / ``5000`` (sensibilidade) — o default
    desta dataclass agora É ``500`` (cenário principal); o cenário de
    sensibilidade (``5000``) continua sendo um override explícito no
    PONTO DE CHAMADA, não um segundo default aqui. ``eleitores_por_secao``
    também foi travado nessa reunião, ver docstring do campo abaixo.
    ``n_candidatos`` foi travado numa reunião seguinte (Item 2, reunião
    2026-09): ``5`` como valor principal de desenvolvimento (primeira
    rodada) — a faixa 6–10 fica para exploração posterior, ao simular
    sistemas proporcionais, se houver tempo; não implementada nesta
    tarefa, só o default. Um ``n_secoes`` explícito fora do mecanismo de
    ``eleitores_por_secao`` segue stub v0, não calibrado, pendente de
    consenso com orientadores (mesma linguagem geral de CLAUDE.md).

    A maioria dos defaults ainda espelha ``ElectionModel.__init__``
    (`src/generator/layer1_abm/model.py`) — não são uma segunda fonte de
    verdade sobre o valor provisório, são a mesma — EXCETO ``n_agentes``
    e ``n_candidatos``: aqui são ``500``/``5`` (travados pelos Itens 1/2),
    enquanto os defaults de ``ElectionModel`` permanecem ``100``/``1``
    (não alterados, fora do escopo dessas decisões) — divergência
    deliberada, não um descuido.

    Attributes
    ----------
    candidato_alvo : int | None
        Índice do candidato-alvo, em ``[0, n_candidatos)`` quando ``int``.
        ``None`` significa "sortear o candidato-alvo por janela/cenário"
        — funcionalidade ainda não implementada aqui (fica para uma tarefa
        futura em ``src/pipeline/geracao.py``); esta tarefa só amplia o
        TIPO aceito, sem lógica de sorteio. Um ``int`` explícito preserva
        exatamente o comportamento atual — mesmo princípio de
        retrocompatibilidade estrita v0 já usado por ``pi=0.0``
        (`src/generator/privacidade.py`/`ElectionModel`) e ``beta=1``
        (`layer2_copula.aplicar_batching`): o valor por si só não muda
        nada até que o código consumidor (`geracao.py`) seja atualizado
        para reconhecer ``None`` e agir sobre ele. Default continua ``0``,
        idêntico ao de antes desta tarefa.
    eleitores_por_secao : int | None
        Forma PREFERENCIAL de configurar ``n_secoes`` de forma realista —
        aproximação de seções eleitorais brasileiras (~300–400
        eleitores/seção), decisão confirmada com os orientadores (Item 1,
        reunião de 2026-09) para uso EXCLUSIVO no cenário de sensibilidade
        (``n_agentes=5000``); no cenário principal (``n_agentes=500``),
        este campo deve ser deixado em ``None`` e ``n_secoes`` permanece
        fixo no valor default. Não hardcodado aqui como default diferente
        de ``None`` — o valor exato dentro da faixa 300–400 é escolhido no
        PONTO DE CHAMADA, não nesta dataclass. Quando setado (não
        ``None``), recalcula ``n_secoes = ceil(n_agentes / eleitores_por_secao)``
        em ``__post_init__`` (mesmo padrão de ``math.ceil`` já usado em
        ``ElectionModel`` para ``n_municipios``/``n_estados`` — nunca
        ``round()``/``floor()``). Mutuamente exclusivo com um ``n_secoes``
        explícito diferente do default (``_N_SECOES_DEFAULT``): setar os
        dois de forma ambígua (`n_secoes` explícito != default E
        `eleitores_por_secao` setado) levanta ``ValueError`` em
        ``__post_init__`` — ver `Raises` abaixo, e a limitação conhecida
        documentada em `_N_SECOES_DEFAULT`. Um ``n_secoes`` explícito
        continua válido para uso direto/testes onde o acoplamento com
        ``n_agentes`` não é relevante.

    Raises
    ------
    ValueError
        Se ``eleitores_por_secao is not None`` e ``n_secoes !=
        _N_SECOES_DEFAULT`` (os dois campos setados de forma ambígua —
        ver `eleitores_por_secao` acima), ou se ``alpha_popularidade`` não
        for ``None``/finito/positivo (ver `alpha_popularidade` abaixo).
    TypeError
        Se ``superpor_trafego_fundo_positiva`` não for ``bool`` (ver
        `superpor_trafego_fundo_positiva` abaixo).

    ``versao_sementes`` fora de ``VERSOES_SEMENTES`` também levanta
    ``ValueError``.

    alpha_popularidade : float | None
        Concentração (α) da Dirichlet(α·1_n) usada para sortear
        ``ElectionModel.pesos_popularidade`` por janela/cenário — mecanismo
        do confundidor (a) (ver CLAUDE.md e ``config.ALPHA_POPULARIDADE_V4``).
        ``None`` (default) é retrocompatibilidade estrita: nenhuma
        Dirichlet é sorteada, e ``ElectionModel`` recebe
        ``pesos_popularidade=None`` — comportamento idêntico ao de antes
        deste campo existir. Mesmo princípio de retrocompatibilidade v0 já
        usado por ``candidato_alvo``/``pi``/``beta``.
    superpor_trafego_fundo_positiva : bool
        Mecanismo do confundidor (b) (ver CLAUDE.md) — quando ``True``,
        ``gerar_par_de_classes_real`` soma à Fonte A/B da classe positiva
        (hoje só o desembolso do CSC/cópula) o MESMO tráfego de fundo
        Poisson que a classe negativa já recebe (``gerar_fonte_a_normal``/
        ``gerar_fonte_b_normal``, mesmos parâmetros/janela/π), em TODAS
        as janelas, ativas e inativas. Default ``False`` é
        retrocompatibilidade estrita: nenhuma seed nova é derivada, nenhum
        tráfego de fundo é gerado para a positiva — comportamento idêntico
        ao de antes deste campo existir (reproduz o v3). Validado como
        ``bool`` estrito em ``__post_init__`` (``isinstance``, não
        verificação de truthy) — rejeita qualquer valor que não seja
        literalmente ``True``/``False`` com ``TypeError``, para que um
        valor truthy não-bool (ex. a string ``"False"``, que é truthy em
        Python) não seja aceito silenciosamente. **Este campo vive
        aqui por PRECEDÊNCIA estrutural de ``alpha_popularidade`` (mesmo
        padrão de dataclass/default retrocompatível), não porque seja um
        eixo populacional (não descreve a população de agentes) nem um
        eixo do design fatorial (não é π/g/Δt/λ/ρ/β) — é uma opção de
        COMPOSIÇÃO do gerador que por acidente de precedente mora nesta
        dataclass.**
    versao_sementes : str
        Versão da derivação de sementes (``VERSOES_SEMENTES``), repassada a
        ``derivar_seeds`` por ``gerar_par_de_classes_real``. Default ``"v4"``
        reproduz os datasets existentes; a rodada v5 passa ``"v5"``
        explicitamente. Mesma ressalva do campo acima: é uma opção de
        composição do gerador, não um parâmetro populacional.
    modo_fonte_b : str
        Eventos do contrato na Fonte B (``MODOS_FONTE_B``). Default
        ``"por_desembolso"`` reproduz os datasets existentes. Mesma ressalva.
    """

    n_agentes: int = 500
    alpha_beta: tuple[float, float] = (2.0, 2.0)
    prop_racional: float = 0.9
    n_secoes: int = _N_SECOES_DEFAULT
    n_candidatos: int = 5
    candidato_alvo: int | None = 0
    prob_conformidade: float = 1.0
    eleitores_por_secao: int | None = None
    alpha_popularidade: float | None = None
    superpor_trafego_fundo_positiva: bool = False
    versao_sementes: str = "v4"
    modo_fonte_b: str = "por_desembolso"

    def __post_init__(self) -> None:
        if self.eleitores_por_secao is not None:
            if self.n_secoes != _N_SECOES_DEFAULT:
                raise ValueError(
                    "n_secoes e eleitores_por_secao não podem ser setados simultaneamente de forma "
                    f"ambígua: n_secoes={self.n_secoes!r} (diferente do default {_N_SECOES_DEFAULT!r}) "
                    f"e eleitores_por_secao={self.eleitores_por_secao!r} foram passados juntos. "
                    "Escolha um dos dois: deixe n_secoes no default para que eleitores_por_secao "
                    "determine n_secoes, ou deixe eleitores_por_secao em None e configure n_secoes "
                    "diretamente."
                )
            self.n_secoes = math.ceil(self.n_agentes / self.eleitores_por_secao)
        if self.alpha_popularidade is not None and not (
            math.isfinite(self.alpha_popularidade) and self.alpha_popularidade > 0
        ):
            raise ValueError(
                f"alpha_popularidade deve ser > 0 e finito, recebido {self.alpha_popularidade!r}."
            )
        if not isinstance(self.superpor_trafego_fundo_positiva, bool):
            raise TypeError(
                "superpor_trafego_fundo_positiva deve ser bool (True/False), recebido "
                f"{self.superpor_trafego_fundo_positiva!r} ({type(self.superpor_trafego_fundo_positiva).__name__}) "
                "-- valores truthy não-bool (ex. a string \"False\", que é truthy em Python) seriam "
                "aceitos silenciosamente sem esta checagem explícita."
            )
        _validar_versao_sementes(self.versao_sementes)
        if self.modo_fonte_b not in MODOS_FONTE_B:
            raise ValueError(f"modo_fonte_b deve ser um de {MODOS_FONTE_B}, recebido {self.modo_fonte_b!r}.")


@dataclass
class ParametrosStubGeracao:
    """Parâmetros de geração de Fonte A/B — stub v0, sem default (nenhum dos
    quatro), forçando quem constrói a reconhecer explicitamente que são
    valores não calibrados, em vez de deixar passar despercebido.

    Attributes
    ----------
    tau_kendall : float
        Força-alvo de dependência A↔B na cópula Clayton
        (``layer2_copula.gerar_fonte_b``). Independente de ρ — ρ controla a
        concentração temporal do timing de desembolso (Fase 2 de
        ``ElectionModel``), não a dependência estatística entre fontes.
        Pendência de validação com o Prof. Alexandre (mesma nota já
        registrada em ``adversarial_mode/cenario.py`` e em CLAUDE.md).
    taxa_fonte_a, volume_medio_fonte_a, taxa_fonte_b : float
        Parâmetros de ``normal_mode.gerar_fonte_a_normal``/
        ``gerar_fonte_b_normal`` — mesma convenção de "sem default,
        obrigatório" já usada nessas funções.
    """

    tau_kendall: float
    taxa_fonte_a: float
    volume_medio_fonte_a: float
    taxa_fonte_b: float


@dataclass
class RobustezBeta:
    """Experimento de robustez adversarial (PLANO §5.4.3): fixa uma única
    configuração-base do grid principal e varia só β (e a seed).

    Attributes
    ----------
    base_config : dict
        Uma combinação já expandida do grid principal (uma linha de
        ``expandir_grade``) — "a configuração de melhor desempenho", per
        §5.4.3. Obrigatório: não há valor do PLANO para qual configuração
        usar.
    seeds : list[int]
        Sementes para o experimento de robustez. Obrigatório, mesma razão.
    beta : list[int]
        Default ``[1, 5, 20]`` — não é um valor inventado, é o literal do
        PLANO (§5.2.2, §5.4.3).
    """

    base_config: dict
    seeds: list[int]
    beta: list[int] = field(default_factory=lambda: [1, 5, 20])


def expandir_grade(grade: GradeFatorial) -> list[dict]:
    """Produto cartesiano de ``g × pi × delta_t × recompensa × rho × seeds``.

    β fica de fora do produto (ver docstring do módulo e de
    ``GradeFatorial.beta``) — toda combinação retornada recebe ``beta=1``,
    o baseline do fatorial principal.

    Parameters
    ----------
    grade : GradeFatorial

    Returns
    -------
    list[dict]
        Uma combinação por dict, chaves ``g``, ``pi``, ``delta_t``,
        ``recompensa``, ``rho``, ``beta`` (sempre ``1``), ``seed``.
    """
    combinacoes = itertools.product(grade.g, grade.pi, grade.delta_t, grade.recompensa, grade.rho, grade.seeds)
    return [
        {"g": g, "pi": pi, "delta_t": delta_t, "recompensa": recompensa, "rho": rho, "beta": 1, "seed": seed}
        for g, pi, delta_t, recompensa, rho, seed in combinacoes
    ]


def expandir_grade_robustez(robustez: RobustezBeta) -> list[dict]:
    """Produto cartesiano de ``beta × seeds`` em torno de ``robustez.base_config``.

    Parameters
    ----------
    robustez : RobustezBeta

    Returns
    -------
    list[dict]
        Uma combinação por dict — todos os campos de ``base_config`` mais
        ``beta``/``seed`` daquela linha (sobrescrevendo qualquer ``beta``/
        ``seed`` já presente em ``base_config``, já que são os eixos
        variando neste experimento).
    """
    combinacoes = itertools.product(robustez.beta, robustez.seeds)
    return [{**robustez.base_config, "beta": beta, "seed": seed} for beta, seed in combinacoes]


def _formatar_valor(valor: object) -> str:
    if isinstance(valor, float):
        return f"{valor:.{_CASAS_DECIMAIS_RUN_ID}f}"
    return str(valor)


def run_id(params: dict, seed: int) -> str:
    """Identificador determinístico e legível de uma combinação de parâmetros.

    Formato ``"chave1-valor1_chave2-valor2..._seed-N"``, chaves ordenadas
    (independente da ordem de inserção do dict) e floats formatados com
    ``_CASAS_DECIMAIS_RUN_ID`` casas decimais fixas — dois floats que só
    diferem por erro de representação de ponto flutuante (ex. ``0.1 + 0.2``
    vs. ``0.3``) produzem o mesmo ``run_id``.

    Parameters
    ----------
    params : dict
        Parâmetros escalares (str/int/float/bool) de uma combinação — ex.
        uma linha de ``expandir_grade``/``expandir_grade_robustez``. Não
        lida com valores aninhados (não é o caso de uso aqui).
    seed : int

    Returns
    -------
    str
    """
    partes = [f"{chave}-{_formatar_valor(valor)}" for chave, valor in sorted(params.items())]
    return "_".join(partes) + f"_seed-{seed}"


def _validar_versao_sementes(versao_sementes: str) -> None:
    if versao_sementes not in VERSOES_SEMENTES:
        raise ValueError(f"versao_sementes deve ser um de {VERSOES_SEMENTES}, recebido {versao_sementes!r}.")


def validar_delta_t_v5(delta_t: float) -> None:
    """Recusa Δt diferente de ``DELTA_T_V5`` com sementes v5.

    A semente v5 não inclui Δt. Com mais de um Δt, as mesmas janelas se
    repetiriam entre células (as negativas de Δt = 0 e 24 são idênticas,
    porque usam a mesma janela de fundo)."""
    if not math.isclose(delta_t, DELTA_T_V5):
        raise ValueError(
            f"Sementes v5 só aceitam Δt = {DELTA_T_V5:g} h, recebido {delta_t!r}. A semente v5 não inclui Δt, "
            "então outros valores repetiriam janelas entre células. Incluir Δt na semente exige uma mudança "
            "explícita em derivar_seeds."
        )


def _posicao(valor: float, niveis: tuple[float, ...], nome: str) -> int:
    for i, nivel in enumerate(niveis):
        if math.isclose(valor, nivel, abs_tol=1e-9):
            return i
    raise ValueError(f"{nome}={valor!r} não está nos níveis canônicos da v5 {niveis}.")


def indices_celula_v5(recompensa: float, rho: float) -> tuple[int, int]:
    """Posições (a partir de 0) de ``recompensa`` em ``RECOMPENSAS_V5`` e de
    ``rho`` em ``RHOS_V5``. Vêm das tuplas canônicas, não da grade em uso,
    para que uma grade reduzida gere as mesmas janelas que a completa.

    Raises
    ------
    ValueError
        Se algum valor não estiver na tupla correspondente.
    """
    return _posicao(recompensa, RECOMPENSAS_V5, "recompensa"), _posicao(rho, RHOS_V5, "rho")


def semente_rotulada(semente: np.random.SeedSequence, rotulo: int) -> np.random.SeedSequence:
    """Semente derivada de ``semente`` sem chamar ``.spawn()``, que mudaria as
    sementes derivadas depois dela."""
    return np.random.SeedSequence(entropy=semente.entropy, spawn_key=(*semente.spawn_key, rotulo))


def derivar_seeds(
    seed: int,
    n_janelas: int,
    classe: str,
    *,
    versao_sementes: str = "v4",
    idx_recompensa: int | None = None,
    idx_rho: int | None = None,
    delta_t: float | None = None,
) -> list[tuple[np.random.SeedSequence, np.random.SeedSequence]]:
    """Hierarquia de três níveis de seeds: raiz por classe → uma por janela → (modelo, Fonte B).

    ``SeedSequence([seed, flag])`` como raiz, usando a lista ``[seed, flag]``
    como entropia (não um offset aritmético somado a ``seed``) — é isso que
    garante independência entre as árvores de classe positiva e negativa,
    nativamente via ``SeedSequence``. A raiz gera ``n_janelas`` sub-seeds
    (``.spawn``); cada uma gera, por sua vez, exatamente duas sub-seeds
    (``seed_modelo``, ``seed_fonte_b``) para aquela janela.

    Com ``versao_sementes="v5"`` a raiz é ``SeedSequence([seed, flag,
    idx_recompensa + 1, idx_rho + 1])``: cada célula (recompensa × ρ) tem
    janelas próprias. π e a escala do fundo ficam fora de propósito, porque
    as comparações entre π e entre escalas são pareadas.

    **O ``+ 1`` é necessário.** ``SeedSequence`` completa entropia curta com
    zeros, então ``[seed, flag, 0, 0]`` e ``[seed, flag]`` geram os mesmos
    estados: sem ele, a primeira célula da v5 repetiria as janelas do v4.

    Parameters
    ----------
    seed : int
        Semente de topo (mesma para as duas classes — a independência entre
        classes vem do ``flag``, não de usar seeds de topo diferentes).
    n_janelas : int
    classe : str
        ``"positiva"`` (flag ``0``) ou ``"negativa"`` (flag ``1``).
    versao_sementes : str
        ``"v4"`` (default, reproduz os datasets existentes) ou ``"v5"``.
    idx_recompensa, idx_rho : int | None
        Posições da célula (``indices_celula_v5``). Obrigatórias em
        ``"v5"``, proibidas em ``"v4"``.
    delta_t : float | None
        Obrigatório em ``"v5"``, proibido em ``"v4"``. Só é conferido
        (``validar_delta_t_v5``); não entra na semente.

    Returns
    -------
    list[tuple[np.random.SeedSequence, np.random.SeedSequence]]
        Um par ``(seed_modelo, seed_fonte_b)`` por janela, na ordem
        ``0..n_janelas-1`` — essa ordem define o ``window_id`` no runner,
        precisa ser estável.

    Raises
    ------
    ValueError
        Se ``classe`` não for ``"positiva"`` nem ``"negativa"`` — evita que
        um erro de digitação caia silenciosamente no ramo "negativa". Também
        para versão desconhecida, argumentos da célula ausentes em ``"v5"``
        ou presentes em ``"v4"``, índice negativo, e Δt ≠ 24 em ``"v5"``.
    """
    if classe not in _CLASSES_VALIDAS:
        raise ValueError(f"classe deve ser um de {_CLASSES_VALIDAS}, recebido {classe!r}.")

    _validar_versao_sementes(versao_sementes)

    flag = 0 if classe == "positiva" else 1
    celula = (idx_recompensa, idx_rho, delta_t)
    if versao_sementes == "v4":
        if any(valor is not None for valor in celula):
            raise ValueError("idx_recompensa, idx_rho e delta_t só valem com versao_sementes='v5'.")
        raiz = np.random.SeedSequence([seed, flag])
    else:
        if any(valor is None for valor in celula):
            raise ValueError("versao_sementes='v5' exige idx_recompensa, idx_rho e delta_t.")
        if idx_recompensa < 0 or idx_rho < 0:
            raise ValueError(f"índices da célula devem ser >= 0, recebidos {(idx_recompensa, idx_rho)}.")
        validar_delta_t_v5(delta_t)
        raiz = np.random.SeedSequence([seed, flag, idx_recompensa + 1, idx_rho + 1])

    return [tuple(sub_seed.spawn(2)) for sub_seed in raiz.spawn(n_janelas)]
