# Contexto do projeto

TCC sobre detecção de incentivos econômicos adversariais em eleições via
smart contracts com privacidade nativa. Especificação completa em
`docs/PLANO_TCC_ARTIGO_V4_1.md` — leia antes de propor qualquer mudança
estrutural.

## Fase atual
Implementação do gerador sintético: Camada 1 (ABM de agentes eleitores,
via Mesa), Camada 2 (estrutura de dependência via cópula Clayton, biblioteca
`copulas`) e o gerador de modo normal/classe negativa
(`src/generator/normal_mode/`, Poisson homogêneo independente).

## Convenções
- Parâmetros populacionais (n_agentes, alpha_beta, prop_racional,
  prob_conformidade, n_candidatos) são configuráveis, não hardcoded — ainda
  não fixados definitivamente (pendente de validação com orientadores).
- Parâmetros do gerador (π, g, Δt, λ, ρ, β) são distintos dos populacionais
  e fazem parte do design fatorial — não confundir os dois grupos.
- ρ (grau de coordenação), prop_racional e prob_conformidade são três eixos
  de heterogeneidade DIFERENTES — não devem ser conflados: prop_racional
  rege a decisão de adesão (Fase 1), ρ rege o timing do desembolso (Fase 2),
  prob_conformidade rege se um agente aderido efetivamente vota como
  prometido (também Fase 1, mas ortogonal a prop_racional).
- Testes em `tests/` devem cobrir os Sanity Checks descritos no plano
  (§5.2.3) assim que a Camada 1 estiver funcional.
- **Mecanismo de conformidade (v0):** `ElectionModel.prob_conformidade` +
  `VoterAgent.votou_conforme` modelam desistência entre agentes aderidos —
  cada agente aderido sorteia conformidade uma única vez via
  Bernoulli(prob_conformidade). Default `1.0` foi escolhido só por
  retrocompatibilidade (reproduz o comportamento anterior a este parâmetro,
  sem desistência), não é uma estimativa calibrada do valor real — pendente
  de validação com orientadores, como os demais parâmetros populacionais
  desta lista. O desembolso (Fase 2) continua pagando todo agente aderido,
  independente de conformidade: o oráculo só verifica o resultado agregado
  R, não pode auditar votos individuais sem violar sigilo do voto.
- **Decisão de escopo — R é calculado só sobre o pool visado:**
  `fonte_c_resultado()`/`fonte_c_resultado_agregado()` (proxy de R) usam
  como denominador `n_agentes` inteiro, não um eleitorado total mais amplo
  que incluiria não-visados — não há população-base separada no gerador.
  Decisão deliberada, não pendência esquecida: um CSC (criminal smart
  contract) é permissionless e autônomo, sem intermediário decidindo quem é
  alvo — o único filtro de participação é a autosseleção via utilidade do
  próprio agente (já implementada em `VoterAgent.step()`). Modelar uma
  segunda população estruturalmente separada reintroduziria implicitamente
  um avaliador de suscetibilidade, contrariando a própria motivação do CSC
  de eliminar esse intermediário (ver `docs/adversary_model_draft.tex`,
  Def. 1/§I-A). Implicação pendente: a normalização de C_min por "tamanho
  médio do grupo por seção" (PLANO §5.4.4), ao ser operacionalizada nas
  Semanas 5-6, precisará decidir se "grupo" = n_agentes (tautológico com o
  pool simulado, como está hoje) ou se essa decisão precisa ser revisitada.
- **Escolha de candidato (v0):** `VoterAgent.candidato_preferido` (voto de
  base, sorteado uma vez na criação, categórica uniforme sobre
  `range(n_candidatos)` — sem preferência ideológica/demográfica, fora de
  escopo) — **a distribuição uniforme deste sorteio deixou de ser a única
  opção: ver "Popularidade diferencial entre candidatos via Dirichlet
  (confundidor (a), v4)" mais abaixo neste arquivo para o mecanismo que
  torna essa distribuição configurável.** Só é consultado quando
  `ElectionModel.n_candidatos > 1`; com o
  default `n_candidatos=1` o voto de base nunca entra no cálculo do
  resultado (`ElectionModel._voto_e_candidato_alvo`), reproduzindo
  exatamente o comportamento anterior a esta funcionalidade — retrocompatibilidade
  estrita, não um valor calibrado. Decisão deliberada: o gerador NÃO
  implementa alocação de cadeiras (quociente eleitoral, D'Hondt, sobras
  partidárias) — complexidade desproporcional ao propósito do gerador;
  `resultado_alvo` é reusado como a fração de votos válidos que o
  candidato-alvo precisa atingir, o que já permite simular um quociente
  pequeno de sistema proporcional sem formalizar a regra de alocação. Nota
  de orientação (não é default de construtor): rodadas futuras explorando o
  efeito de sistemas proporcionais devem testar `n_candidatos` na faixa de
  6-10.
- **Hierarquia de granularidade seção→município→estado (v0):** `município =
  seção // secoes_por_municipio`, `estado = município // municipios_por_estado`
  — atribuição determinística (sem sorteio), calculada uma vez na criação
  dos agentes. Defaults (`secoes_por_municipio=None`→`n_secoes`,
  `municipios_por_estado=None`→`n_municipios` computado) colapsam tudo num
  único município e num único estado, retrocompatível com o comportamento
  anterior a esta hierarquia (só seção existia). `resultado_eleitoral_por_secao/
  municipio/estado()` compartilham a mesma lógica de voto
  (`_voto_e_candidato_alvo`); `fonte_c_resultado_agregado()` continua sendo
  o agregado do pool inteiro, independente da hierarquia — só coincide com
  `resultado_eleitoral_por_estado()` quando a hierarquia default colapsa tudo
  num estado só.
- **Limitação v0 — uma unidade territorial-alvo por vez:**
  `ElectionModel.resolver_desembolso()` decide ativação checando o resultado
  de uma única seção/município/estado (`granularidade`/`unidade_alvo`,
  default `granularidade="pool"` = comportamento anterior, todo o pool). O
  gerador não modela ataques simultâneos em múltiplas unidades territoriais
  — fica para trabalho futuro. A granularidade afeta só a condição de
  ativação: o desembolso (Fase 2) continua pagando todo agente aderido no
  pool inteiro, independente de `unidade_alvo` — não restringe pagamento à
  unidade-alvo, para não reabrir a decisão de escopo de R acima.
- **Gerador de modo normal / classe negativa (v0):**
  `src/generator/normal_mode/` (`gerar_fonte_a_normal`, `gerar_fonte_b_normal`,
  `gerar_cenario_normal`) produz a classe negativa dos datasets de detecção
  (PLANO §5.2.4) — Fonte A/B como processos de Poisson homogêneos
  independentes (fluxos de RNG separados, sem cópula, sem superposição de
  múltiplos tipos de contrato — decisão v0 deliberada) e Fonte C de uma
  `ElectionModel` real com `recompensa=0` (eleição de fato acontece, só sem
  CSC por trás). **Pendência explícita:** `taxa`/`volume_medio` de Fonte A/B
  não têm valor calibrado e não têm default nas funções — a ordem de
  grandeza correta só pode ser decidida depois que os níveis de λ
  (baixa/média/alta) do design fatorial tiverem valores numéricos no
  gerador, o que ainda não aconteceu. Não adivinhar um valor "razoável"
  antes disso — risco explícito do PLANO §5.2.4 é o detector aprender a
  separar as classes só pelo volume total se a ordem de grandeza for
  escolhida sem cuidado.
- **Gerador de modo adversarial / classe positiva (v0):**
  `src/generator/adversarial_mode/` (`gerar_cenario_adversarial`) é a função
  de composição de topo para a classe positiva, simétrica a
  `gerar_cenario_normal()` — antes dela, essa composição (Fase 1 → Fase 2 →
  timestamps brutos de `eventos_desembolso` → `gerar_fonte_b`) só existia
  manualmente repetida em `tests/test_integration.py`. Recebe uma
  `ElectionModel` já configurada e ainda não executada (mesmo padrão de
  `gerar_cenario_normal`), roda `run()` + `resolver_desembolso()`, e só
  chama `gerar_fonte_b` se `contrato_ativado` — sem essa checagem, a cópula
  rodaria sem dado de entrada. **`tau_kendall` é parâmetro obrigatório, sem
  default:** controla a força-alvo de dependência A↔B na cópula Clayton
  (Camada 2) — suposição v0 sem valor calibrado, mesma convenção de
  `taxa`/`volume_medio` em `normal_mode/trafego.py`. Não confundir com ρ:
  `tau_kendall` (aqui) controla a dependência estatística entre Fonte A e
  Fonte B; ρ (`ElectionModel`) controla só a concentração temporal do
  timing de desembolso dentro da Fase 2 — dois eixos diferentes, um não
  deriva do outro.
- **Sanity Check 1 (vazio) ≠ modo normal (tráfego de fundo) — dois cenários
  de teste diferentes, um não substitui o outro:** Sanity Check 1
  (`test_sanity_check_1_lambda_zero_nao_gera_sinal_espurio`) testa o caso
  degenerado "nada acontece" (`recompensa=0`, sem CSC ativo nem tráfego de
  fundo — Fonte A/B ficam vazias por construção). O gerador de modo normal
  (`gerar_cenario_normal`) testa o caso realista "há tráfego de fundo
  plausível e eleição de verdade, só não há CSC" — por isso exige
  `n_candidatos > 1` (ver `_voto_e_candidato_alvo`): com `n_candidatos=1` e
  `recompensa=0`, o resultado por seção degenera para exatamente zero em
  todo lugar, reproduzindo o cenário do Sanity Check 1 em vez do cenário
  realista que esta função existe para gerar.
- **Pendência metodológica — duas formas de medir τ_Kendall(A,B), ainda não
  unificadas:** `test_modo_normal_produz_independencia`
  (`tests/test_layer2_copula.py`) calcula τ_Kendall por pareamento direto dos
  timestamps brutos — só funciona porque a cópula Clayton gera Fonte B
  pareada 1:1 com Fonte A por construção. O gerador de modo normal
  (`src/generator/normal_mode/trafego.py::contagem_por_timestep`) usa
  binning por janela deslizante, porque Fonte A/B independentes têm
  contagens de eventos diferentes, sem pareamento natural. As duas
  abordagens medem grandezas relacionadas mas não idênticas. Quando a
  Camada 3 de feature engineering for implementada (Semanas 9-10, PLANO
  §5.3.1 — "τ_Kendall(A,B) estimado por janela deslizante"), será preciso
  escolher UM método canônico que funcione igual para classe positiva e
  negativa; o pareamento direto que a Sanity Check 4 usa hoje é um artefato
  conveniente da geração sintética acoplada, não necessariamente
  representativo de como o feature será calculado sobre dados observados
  quaisquer. Pendência registrada, não resolvida agora.
- **Fragmentação β integrada à Fase 2:** `ElectionModel.beta` (parâmetro do
  design fatorial, categoria de `delta_t`/`rho` — não populacional; default
  `1`) conecta `layer2_copula.aplicar_batching` a `resolver_desembolso()`.
  Cada evento de desembolso é fragmentado em β sub-eventos, cada um levando
  `recompensa/beta` em `fonte_a_eventos_fronteira()` (o total pago por
  agente não muda com a fragmentação, só a distribuição temporal e a
  granularidade da contagem). β=1 é retrocompatibilidade estrita:
  `aplicar_batching` é no-op exato nesse caso (nem consome números
  aleatórios). Isso destrava gerar Fonte A com β>1 a partir do fluxo real do
  modelo — pré-requisito do Sanity Check 3 (§5.2.3, degradação monotônica do
  F1 conforme β aumenta), que continua não implementado (depende do
  detector, que ainda não existe).
- **Redução de amplitude por β não é monotônica — achado documentado, não
  corrigido:** o pico de volume de Fonte A NÃO cai monotonicamente conforme
  β aumenta — cai abruptamente de β=1 para β=2, depois volta a subir
  gradualmente até β=20 (formato de V), com os parâmetros do notebook
  `validacao_visual_batching_granularidade_visao_geral.ipynb` (seção 1,
  células 2-7): pico=1040.0 em β=1, mínimo de 180.0 em β=2, subindo de novo
  até 898.5 em β=20 — quase de volta ao nível de β=1. Causa: a janela de
  fragmentação usada por `aplicar_batching` é `delta_t/beta` — ENCOLHE
  conforme β cresce, ao contrário da intuição "mais fragmentos = mais
  dispersão". Em β baixo, o salto de "nenhuma dispersão" (β=1) para uma
  janela de tamanho `delta_t/2` (β=2) é abrupto e dispersa bastante; em β
  alto, a janela fica tão estreita que os sub-eventos fragmentados voltam a
  se reconcentrar perto do timestamp original, revertendo parte do efeito
  de evasão. Não é um bug de implementação — `aplicar_batching` faz
  exatamente o que `copula.py` documenta e o que `tests/test_layer2_copula.py`
  verifica; é a fórmula `delta_t/beta` para a janela em si que é uma
  suposição v0 nunca validada com os orientadores, decisão de modelagem, não
  erro de código. **Implicação pendente, não decidida aqui:** a expectativa
  do Sanity Check 3 (§5.2.3, degradação monotônica do F1 conforme β aumenta)
  pode não se sustentar se o detector usar amplitude de pico como sinal
  principal, já que essa amplitude em si não é monotônica em β. Duas saídas
  possíveis, nenhuma escolhida: (a) mudar a fórmula da janela de fragmentação
  (ex.: janela fixa independente de β) — decisão que envolve o Prof.
  Alexandre, pois mexe na representação do mecanismo de evasão do adversário
  no smart contract; ou (b) manter a fórmula atual e reformular o critério
  do Sanity Check 3 para usar features potencialmente mais robustas a esse
  efeito (ex.: razão eventos/volume, o "indicador de batch" já citado no
  PLANO §5.3.1, ou contagem de sub-eventos por timestep), que podem continuar
  monotônicas mesmo quando a amplitude bruta não é.

  **Atualização — Item 4 ("Temas para decisão com os orientadores")
  desbloqueado, possivelmente já resolvido.** Este achado estava listado
  como Item 4 desse documento externo, deferido até o Item 3
  (`candidato_alvo`/`eleitores_por_secao`) estar completo — Item 3 fechou
  nesta sessão, então Item 4 está desbloqueado para decisão. **Mas note a
  tensão com a entrada "Janela de fragmentação de `aplicar_batching` —
  FIXA" (mais abaixo neste arquivo):** aquela entrada, de uma tarefa
  posterior a este achado, já implementa a opção (a) listada aqui (janela
  fixa em vez de `delta_t/beta`) e conclui explicitamente que "Sanity
  Check 3 NÃO precisa ser reformulado — a correção ataca a causa raiz, não
  o critério de validação". Isso pode significar que o Item 4 já está
  RESOLVIDO, não só desbloqueado — registrado aqui como desbloqueado (não
  como resolvido) porque não tenho o texto completo do Item 4 no documento
  externo para confirmar se ele cobre só esta questão específica ou algo
  mais amplo; fica para você (ou os orientadores) confirmar se pode ser
  fechado.
- **Sanity Check 2 (ρ=1.0, λ máximo) — limite conhecido, caracterizado por
  teste, não corrigido:** τ_Kendall(A,B) não atinge o limiar de 0.4 do PLANO
  nessa configuração (τ empírico ≈ 0.134 com os parâmetros do notebook
  `validacao_visual_desistencia.ipynb`, células 9-13). Causa: ρ=1.0 colapsa
  o desvio-padrão de Fonte A para perto de
  `_SIGMA_FRACAO_DELTA_T * delta_t` (≈4, contra ≈57 em ρ=0), e τ_Kendall,
  estatística de postos, perde poder discriminativo quando uma das
  variáveis tem variância própria muito pequena — mesmo com o θ interno da
  cópula pedindo dependência forte. Agora coberto por
  `test_sanity_check_2_rho_alto_caracteriza_limite_conhecido` e
  `test_tau_kendall_cai_monotonicamente_conforme_rho_aumenta`
  (`tests/test_integration.py`) — guardas de regressão do comportamento
  *conhecido*, não validação de que o Sanity Check 2 "passa". Não alterar
  `_SIGMA_FRACAO_DELTA_T`/`_amostrar_timestamps_desembolso` para forçar esse
  teste a "passar" sem validação com os orientadores. Pendência em aberto,
  não resolvida por esses testes: reformular o critério do Sanity Check 2 em
  termos de F1 do detector completo (§5.2.3) ou de features de amplitude de
  pico/entropia (§5.3.1), já que ambos dependem do pipeline de detecção
  ainda não implementado.
- **`gerar_par_de_classes_real` (`src/pipeline/geracao.py`) — fecha o loop
  do pipeline (grade → gerador real → HDF5), cinco decisões v0 tomadas ao
  ligar peças de tarefas anteriores que não previam exatamente como as
  outras ficariam:**
  1. Mapeamento `g` → `granularidade`/`unidade_alvo` de `ElectionModel`:
     `g` vira `granularidade` direto; quando `!= "pool"`, `unidade_alvo=0`
     — stub v0 (sempre válido, mas não é escolha definitiva de qual
     seção/município/estado mirar).
  2. `resultado_alvo`/`threshold_range` de `ElectionModel` não são campos
     de `GradeFatorial`/`ParametrosPopulacionaisStub` — ficam nos defaults
     da própria classe (`0.5`/`(0.2, 0.8)`). Limite de escopo desta camada
     de config, não esquecimento; se precisarem variar por combinação da
     grade, `GradeFatorial` precisa ganhar esses campos numa tarefa futura.
  3. **Achado de compatibilidade:** `copulas.bivariate.clayton.Clayton`
     (usada por `gerar_fonte_b` quando `tau_kendall != 0`) só aceita
     `int`/`np.random.RandomState` para `random_state` — rejeita
     `SeedSequence` e `np.random.Generator` diretamente, mais restrita que
     `gerar_fonte_b`'s próprio type hint (`RandomState = int | Generator |
     None`) sugere. Nenhum teste anterior pegou isso porque nenhum usava
     `SeedSequence` como seed até este pipeline existir
     (`config.derivar_seeds` produz `SeedSequence`). Contorno local em
     `geracao.py` (`_seed_sequence_para_int`, via
     `SeedSequence.generate_state`) — `layer2_copula/copula.py` não foi
     alterado.
  4. `derivar_seeds` só produz 2 seeds por janela (`seed_modelo`,
     `seed_fonte_b`) mas a classe negativa precisa de uma terceira fonte
     de aleatoriedade independente para `gerar_cenario_normal`'s
     `random_state_fonte_a`. Reusar `seed_modelo` diretamente (como uma
     primeira leitura da especificação desta tarefa sugeria) acoplaria
     deterministicamente o RNG do `ElectionModel` (Fonte C) ao tráfego de
     Fonte A — dois `np.random.default_rng` semeados com o MESMO valor
     compartilham o stream de bits do PCG64 subjacente, mesmo chamando
     métodos diferentes. Corrigido antes de codar: a seed de Fonte A da
     classe negativa é derivada localmente via `seed_modelo.spawn(1)[0]`
     — mesmo mecanismo de `SeedSequence.spawn` já usado no resto do
     pipeline, sem alterar o contrato de `derivar_seeds`.
  5. `window_id` em `escrever_run_hdf5` é por classe (`0..n_janelas-1` em
     cada uma), não um índice global — a coluna `classe` junto com
     `window_id` identifica uma janela unicamente nas 6 tabelas do HDF5.
  Achado adicional de implementação (PyTables, não do gerador): `pd.HDFStore.put(...,
  format="table")` com uma tabela de 0 linhas não escreve o grupo (falha
  silenciosa — `store.keys()` fica vazio, leitura posterior levanta
  `KeyError`). `escrever_run_hdf5` usa `format="fixed"` só para tabelas
  vazias (raro — só se nenhuma janela do run teve nenhum evento naquela
  fonte), `"table"` no caso normal.
- **`orquestrar_paralelo` (`src/pipeline/runner.py`) — paralelização por
  combinação×seed via `joblib.Parallel`/`backend="loky"`, não por janela
  individual.** Decisão apoiada em medição, não suposição: o benchmark de
  uma tarefa anterior (`scripts/benchmark_geracao.py`) mostrou ~7ms/janela,
  desvio baixo (~7% da média), sem cauda longa — o gargalo do grid completo
  (1.635 runs × 2.000 janelas) é volume de chamadas, não latência por
  janela; paralelizar dentro de uma combinação pagaria overhead de processo
  sem ganho correspondente. Cada worker (`_rodar_uma_combinacao`) roda uma
  combinação inteira (2.000 janelas, processadas serialmente por dentro,
  como já era) e SÓ RETORNA `(run_id, resultado)` — nunca escreve no
  `Manifesto` diretamente. Dois motivos, ambos no docstring da função: (1)
  `Manifesto` já documentava (antes desta tarefa) que não é
  thread-safe/process-safe para escrita concorrente — workers `loky` são
  processos separados, sem acesso à conexão SQLite já aberta no processo
  principal; abrir uma conexão própria por worker sobre o mesmo arquivo
  arriscaria `database is locked` sob escrita concorrente do SQLite; (2)
  mesmo que funcionasse, violaria essa garantia já assumida em outros
  lugares. `orquestrar_paralelo` agrega a lista completa de resultados de
  `Parallel` e escreve tudo serialmente, no processo principal, só depois —
  mesmo padrão two-phase (marcar `"running"` antes, `"success"`/`"failed"`
  depois) que `orquestrar` já usa, garantindo que uma interrupção no meio
  do lote paralelo deixe o manifesto num estado retomável (mesma lógica de
  "running órfã" já testada para a versão serial). `backend="loky"`
  (processos) em vez de threads: escolha estrutural, não reativa a um bug
  observado — `ElectionModel`/geradores usam RNGs com estado interno por
  instância; não há estado global compartilhado hoje, mas threads no mesmo
  processo Python teriam risco estrutural de introduzir esse acoplamento no
  futuro sem nenhum aviso de tipo ou teste que pegasse isso, enquanto
  processos separados isolam isso por construção. `n_jobs` default
  (`None` → `max(1, os.cpu_count() - 1)`) nunca cai abaixo de 1, mesmo se
  `os.cpu_count()` devolver `None` (ambientes onde a contagem não é
  detectável) ou a máquina tiver 1 núcleo só. Verificado empiricamente, não
  só assumido: `test_orquestrar_paralelo_usa_processos_separados_de_verdade`
  (`tests/test_pipeline_runner.py`) extrai o PID de cada worker (via
  `os.getpid()` embutido no `caminho_output` do fake — mutações de estado
  no fake dentro de um worker `loky` não se propagam de volta ao processo
  de teste, memória separada entre processos) e confirma que aparecem
  múltiplos PIDs distintos, todos diferentes do processo de teste — prova
  de que `n_jobs=2` roda em processos reais, não uma regressão silenciosa
  para execução serial disfarçada.
- **Tracking MLflow (`src/pipeline/tracking.py`) — sistema paralelo ao
  `Manifesto`, não um substituto.** `configurar_mlflow`/`registrar_run_mlflow`
  dão um painel consultável (`mlflow.search_runs()`) dos parâmetros e
  métricas de cada `run_id` do lote, com backend SQLite local — mas
  `Manifesto` continua sendo a única fonte de verdade para resumabilidade
  (`pendentes()`); os dois sistemas são escritos a partir do mesmo lugar em
  `orquestrar`/`orquestrar_paralelo`, mas não se comunicam entre si.
  **Decisão deliberada — sucesso E falha geram run do MLflow, seguindo
  sugestão do prompt da tarefa:** se só sucessos aparecessem, o MLflow
  daria uma vista parcial do lote (combinações que falharam simplesmente
  não apareceriam), forçando quem olha o painel a cruzar com o SQLite mesmo
  assim — contrariando o propósito de painel único. Falhas recebem tag
  `status="failed"` e a mensagem de erro como parâmetro (truncado no limite
  real de `mlflow.log_param`, `mlflow.utils.validation.MAX_PARAM_VAL_LENGTH`
  — 6000 chars na versão instalada, não um valor adivinhado; truncamento
  explícito em vez de deixar o comportamento da lib decidir, que levantaria
  erro de validação em vez de truncar silenciosamente). `caminho_output` é
  gravado como TAG, não como artifact — os HDF5s são grandes demais para
  copiar para dentro do storage do MLflow e já têm seu próprio local
  (`diretorio_output` do gerador real).
  **Paridade de parâmetros entre sucesso e falha, verificada explicitamente
  em teste (`test_registrar_run_mlflow_sucesso_e_falha_tem_mesmas_colunas_de_parametro`,
  `tests/test_pipeline_tracking.py`):** os dois branches (`orquestrar` e o
  laço serial de `orquestrar_paralelo`) passam o MESMO dict mesclado
  (`params_completos` — eixos da grade + `vars(parametros_stub)` +
  `vars(populacionais)`) para `registrar_run_mlflow`, nunca uma versão
  parcial no branch de falha. Sem essa paridade, uma linha
  `status="failed"` em `mlflow.search_runs()` teria colunas de parâmetro
  faltando/`NaN` que uma linha `status="success"` tem, impedindo
  filtrar/comparar as duas de forma confiável — quebraria o objetivo
  declarado de painel único. Em `orquestrar_paralelo`, isso exigiu uma
  mudança em `_rodar_uma_combinacao`: o worker agora devolve
  `params_completos` dentro do dict de resultado (não só implícito no
  escopo do worker), porque o laço serial que escreve no manifesto/MLflow
  depois de `Parallel` retornar só tem `resultados` em mãos, não as
  combinações originais.
  **Escrita do MLflow segue a mesma regra "sempre serial, processo
  principal" já documentada para o `Manifesto`:** nenhum worker `loky` abre
  sessão MLflow própria — mesmo raciocínio de `orquestrar_paralelo`
  (workers são processos separados, sem acesso ao estado do processo
  principal; abrir recursos por worker arriscaria inconsistência sem
  ganho correspondente).
  `orquestrar`/`orquestrar_paralelo` NÃO recebem parâmetro novo de URI do
  MLflow — assume-se que `configurar_mlflow()` já foi chamada por quem
  monta o pipeline antes de invocar qualquer uma das duas, mesma
  responsabilidade de setup que já cabia a quem constrói `Manifesto(caminho)`.
  **Achado de ambiente, não do código do projeto:** o tracking URI default
  do MLflow (quando `configurar_mlflow` não é chamado) é
  `sqlite:///mlflow.db`, relativo ao `cwd` — não `./mlruns/` como se poderia
  supor de versões antigas da lib. Os testes em `test_pipeline_runner.py`
  usam uma fixture `autouse=True` (`_tracking_uri_isolado`) apontando para
  `tmp_path` especificamente para evitar que rodar a suíte crie um
  `mlflow.db` poluindo a raiz do repositório.
- **Gap descoberto e documentado (não resolvido) — `RobustezBeta`/
  `expandir_grade_robustez` nunca foram conectados ao runner.**
  `orquestrar`/`orquestrar_paralelo` (`runner.py`) só aceitam UM
  `GradeFatorial`, e `expandir_grade()` sempre força `beta=1` em toda
  combinação que produz (`grade.beta` nunca entra no produto cartesiano —
  decisão deliberada do design fatorial, não bug, ver docstring do módulo
  em `config.py`). `RobustezBeta`/`expandir_grade_robustez` existem em
  `config.py` e de fato variam β, mas nenhuma tarefa até agora os ligou ao
  manifesto ou a `gerar_par_de_classes_real` — não há caminho de código
  que leve um `RobustezBeta` até uma execução real. Descoberto ao tentar
  escrever um teste e2e que pedia "grid principal + robustez de β via
  `orquestrar_paralelo()`" — pedido que descrevia uma integração
  inexistente. **Resolvido no teste (`tests/test_pipeline_e2e.py`) sem
  tentar simular robustez de verdade:** duas `GradeFatorial` diferentes
  (variando `rho`, não `beta` — ambas com `beta=1`) rodadas via
  `orquestrar_paralelo()` duas vezes sobre o MESMO manifesto, somando o
  número de combinações pedido sem fingir cobrir o eixo de β. A rede de
  segurança real para fragmentação de β mora em
  `test_pipeline_geracao.py::test_fragmentacao_beta_chega_ate_o_hdf5`, que
  chama `gerar_par_de_classes_real` diretamente (fora do runner) com
  `beta=5` e confirma que `len(fonte_b)`/`n_eventos` no HDF5 escalam
  exatamente por β para a classe positiva (achado ao escrever esse teste:
  a soma tem que ser filtrada por `classe == "positiva"` — a classe
  negativa usa tráfego de fundo independente de β, `gerar_cenario_normal`,
  e misturar as duas classes na soma mascara a relação exata). **Conectar
  `RobustezBeta` ao runner de verdade fica como pendência para uma tarefa
  futura, não decidida/implementada aqui.**
- **Teste e2e (`tests/test_pipeline_e2e.py`) — primeiro teste a rodar
  `orquestrar_paralelo` com o gerador REAL (`criar_gerador_real`), não um
  fake.** Todas as tarefas anteriores testaram `orquestrar`/
  `orquestrar_paralelo` com um `gerar_par_de_classes` fake
  (`test_pipeline_runner.py`) ou `gerar_par_de_classes_real` isolada, sem
  passar pelo runner (`test_pipeline_geracao.py`) — nunca as duas coisas
  juntas antes. Parâmetros reusados literalmente de
  `test_pipeline_geracao.py::_PARAMS_ATIVA_CONTRATO` (não inventados),
  `n_janelas_por_classe=10` (não o `N_JANELAS_POR_CLASSE_PADRAO=1000` de
  produção — só mecânica de encaixe entre camadas). **Achado de
  implementação, não do pipeline:** a verificação de "reexecução não
  chama o gerador de novo" não pode usar um contador mutado dentro de um
  closure passado a `orquestrar_paralelo`, porque os workers `loky` rodam
  em processos separados — mutações de estado local não se propagam de
  volta ao processo principal (mesmo problema já documentado para
  `FakeGeradorParDeClasses` em `test_pipeline_runner.py`). Resolvido com
  um gerador que sempre levanta (`gerador_envenenado`) na segunda
  execução: se a resumabilidade funcionar, `_registrar_grade` filtra por
  `manifesto.pendentes()` antes de montar a lista de trabalho, a lista
  fica vazia, e nenhum worker é sequer disparado — nenhuma exceção
  aparece. Se regredir, a exceção propaga e a asserção de status "success"
  pega isso — prova mais forte que um contador que poderia mentir por
  simplesmente nunca ser atualizado de volta.
- **π (privacidade) integrado ao `ElectionModel` — entra em
  `fonte_a_eventos_fronteira`, nunca em `resolver_desembolso`, ao
  contrário de β.** `mascara_sobrevivencia_pi`
  (`src/generator/privacidade.py`, tarefa anterior) é chamada dentro de
  `fonte_a_eventos_fronteira`, sobre uma CÓPIA local de
  `self.eventos_desembolso` — o atributo do modelo nunca é reatribuído
  nem filtrado in-place. Decisão deliberada, não um descuido em relação
  ao padrão já usado por β (que muta `eventos_desembolso` de verdade
  dentro de `resolver_desembolso`, afetando as duas fontes): π só pode
  mascarar o observável AGREGADO de Fonte A, porque
  `eventos_desembolso` também é a fonte bruta que
  `gerar_cenario_adversarial` (tarefa futura) usa para alimentar Fonte B
  via cópula, e Fonte B é estruturalmente irredutível — mesmo com π→1,
  interações com o oráculo permanecem na superfície observável residual
  do detector. Referência correta é `docs/adversary_model_draft.tex`,
  §"What Remains Observable Even as π→1"
  (`subsec:residual-observability`) — não existe uma "Property 1"
  numerada com esse enunciado específico no documento (o único
  `\begin{property}` do arquivo é o "Detector guarantee", sobre
  δ/α/λ*(π), assunto diferente); a citação correta é essa seção/subseção
  em prosa, corrigida aqui em relação ao pedido original da tarefa.
  `fonte_a_eventos_fronteira` ganhou o parâmetro `random_state_pi`
  (independente de `self.rng`, mesmo padrão de independência já usado
  entre `random_state_fonte_b` e o RNG interno do modelo em
  `adversarial_mode/cenario.py`). `pi=0.0` (default, novo parâmetro do
  `ElectionModel.__init__`, validado como `rho`) é retrocompatibilidade
  estrita: `mascara_sobrevivencia_pi` não consome nenhum número aleatório
  nesse caso, então nenhum código existente muda de comportamento — mesmo
  princípio já usado por β=1 em `aplicar_batching`. `resolver_desembolso`/
  `_amostrar_timestamps_desembolso` não foram tocados nesta tarefa.
  **Correção (tarefa posterior):** a formulação original desta entrada
  descrevia π como ocultando o cruzamento de fronteira em si; isso foi
  corrigido após verificação da documentação oficial da Aztec Network, que
  confirma que o cruzamento é estruturalmente público (a ponte L1↔L2
  registra publicamente o envio da mensagem; o que fica oculto é o
  conteúdo — remetente, valor — via provas de conhecimento zero). Ver a
  entrada abaixo sobre `gerar_fonte_a_normal` para a formulação corrigida
  de o que π representa (capacidade de atribuição do detector, não
  ocultação do cruzamento).
- **π integrado a `gerar_fonte_a_normal` (`src/generator/normal_mode/trafego.py`)
  — classe negativa também mascarada, não só a positiva.** Mesmo mecanismo
  de `fonte_a_eventos_fronteira` (`mascara_sobrevivencia_pi` sobre uma
  cópia local, antes da bucketização), mas a pergunta aqui é DIFERENTE:
  não é sobre ONDE π entra no fluxo de uma classe (isso já estava
  resolvido para a positiva), é sobre POR QUE as duas classes precisam do
  mesmo tratamento. Resposta, com o entendimento corrigido de o que π
  representa:

  π não modela a existência do cruzamento de fronteira em si — esse
  cruzamento é estruturalmente público mesmo em blockchains com
  privacidade nativa como Aztec Network: a ponte L1↔L2 precisa registrar
  publicamente que uma mensagem foi enviada, mesmo quando o conteúdo
  específico (remetente, valor exato) é ocultado por provas de
  conhecimento zero. A documentação da Aztec confirma isso diretamente:
  pontos de entrada/saída são descritos pela própria Aztec Labs como o
  principal ponto de vazamento de privacidade da rede, não o protocolo em
  si — e a mitigação recomendada é reduzir a frequência de cruzamentos (o
  que já corresponde ao mecanismo de fragmentação β do adversary model),
  não esconder o cruzamento. π modela, em vez disso, a capacidade efetiva
  do detector de ATRIBUIR um evento de cruzamento observado ao esquema de
  incentivo específico que o originou — conforme a privacidade da execução
  aumenta, o evento fica misturado num conjunto de anonimato maior junto
  com todo o resto do tráfego legítimo da rede, e menos metadado
  incidental sobra para correlacionar/atribuir aquele cruzamento
  especificamente ao esquema sob investigação. Uma fração crescente de
  eventos, portanto, escapa da atribuição efetiva do detector — mesmo que
  o cruzamento em si tenha ocorrido de forma pública.

  Essa é a razão de aplicar o mesmo π às duas classes: essa degradação de
  atribuição não distingue tráfego legítimo de adversarial — os dois tipos
  de evento se misturam no mesmo conjunto de anonimato — então mascarar só
  a classe positiva criaria uma diferença de densidade artificial entre
  classes (atalho espúrio para o detector: "amostra tem menos eventos ⇒ é
  positiva"), em vez de o detector aprender o padrão de coordenação
  genuíno (correlação A↔B) que é o alvo real da detecção.

  Suposição v0 pendente de validação formal com os orientadores (mesmo
  tratamento de `tau_kendall`/`candidato_alvo` etc.) — verificada contra a
  documentação oficial da Aztec Network
  (`docs.aztec.network/participate/basics/bridging`,
  `aztec.network/blog/explaining-the-network-in-aztec-network`), não é uma
  suposição sem lastro, mas ainda não é consenso formal do projeto.
  `gerar_fonte_b_normal` não ganhou parâmetro π — mesmo motivo de
  irredutibilidade estrutural de Fonte B já documentado acima, só
  referenciado brevemente no docstring da função, sem repetir a explicação
  completa.
- **π (privacidade) — síntese consolidada das 6 tarefas de integração,
  para referência única.** As três entradas acima registram cada decisão
  na ordem em que foi tomada (e uma correção retroativa no meio do
  caminho); esta entrada não substitui nem reescreve nenhuma delas — só
  reúne o quadro completo num único lugar, incluindo as camadas de
  `cenario.py`/`config.py`/`geracao.py`, que propagaram π sem gerar
  entrada própria (encanamento sobre decisões já tomadas nas tarefas
  anteriores).

  **Mecanismo:** `mascara_sobrevivencia_pi(n_eventos, pi, random_state)`
  (`src/generator/privacidade.py`) sorteia sobrevivência por evento,
  independentemente, via Bernoulli — `rng.random(n_eventos) >= pi`,
  probabilidade de sobrevivência `1-π`. Módulo deliberadamente
  compartilhado entre as duas classes, para não duplicar a lógica.

  **Onde entra, e assimetria com β:** classe positiva via
  `ElectionModel.fonte_a_eventos_fronteira(random_state_pi=...)` — mascara
  uma CÓPIA local dos eventos, nunca `self.eventos_desembolso` (que
  continua intacto para alimentar Fonte B via `gerar_cenario_adversarial`/
  cópula, propagado com `random_state_pi` próprio nessa função também).
  Classe negativa via `gerar_fonte_a_normal(..., pi=..., random_state_pi=...)`
  (`normal_mode/trafego.py`), mesmo padrão — filtra `timestamps`/`volumes`
  locais antes da bucketização, propagado por `gerar_cenario_normal` lendo
  `modelo_eleicao.pi` (nunca um parâmetro `pi` solto, para não duplicar o
  valor em dois lugares que poderiam divergir). Assimetria deliberada com
  β: β MUTA `eventos_desembolso` de verdade (dentro de
  `resolver_desembolso`), afetando as duas fontes — decisão correta para
  β, mas que NÃO deve ser copiada para π. π só pode mascarar o observável
  agregado, porque Fonte B é estruturalmente irredutível mesmo sob π→1
  (`docs/adversary_model_draft.tex`, §"What Remains Observable Even as
  π→1" — não uma "Property 1" numerada, ver correção já registrada acima).
  `GradeFatorial.pi`/`expandir_grade` (`src/pipeline/config.py`) expõem π
  como sexto eixo do grid; `gerar_par_de_classes_real`
  (`src/pipeline/geracao.py`) lê `params["pi"]` e constrói
  `ElectionModel(pi=params["pi"], ...)` nos dois blocos (positiva e
  negativa), derivando uma quarta fonte de aleatoriedade local
  (`seed_pi_positiva`/`seed_pi_negativa`, via `seed_modelo.spawn(1)[0]`,
  mesmo mecanismo já usado para `seed_fonte_a_negativa`) — passada direta
  como `SeedSequence` para `random_state_pi`, SEM a conversão
  `_seed_sequence_para_int` que só a seed da cópula Clayton precisa.

  **Por que as duas classes são mascaradas com o mesmo π:** π não oculta a
  existência do cruzamento de fronteira (estruturalmente público mesmo em
  blockchains com privacidade nativa, ex. Aztec — a ponte L1↔L2 registra
  publicamente o envio da mensagem). π modela a capacidade efetiva do
  detector de ATRIBUIR um evento de cruzamento observado ao esquema
  específico que o originou — conforme a privacidade aumenta, o evento se
  mistura num conjunto de anonimato maior com todo o tráfego legítimo da
  rede. Essa degradação de atribuição não distingue tráfego legítimo de
  adversarial — mascarar só a classe positiva criaria uma diferença de
  densidade artificial entre classes (atalho espúrio/shortcut learning:
  "menos eventos ⇒ é positiva"), em vez do detector aprender o padrão de
  coordenação genuíno (correlação A↔B) que é o alvo real da detecção.

  **Divergência conhecida com a leitura literal do PLANO §5.1.2, ainda não
  resolvida com os orientadores:** a definição formal de O(π) descreve
  Fonte A como categoricamente observável (timestamp + volume agregado),
  sem condicionar isso a π — só o conteúdo interno (identidade, valores
  individuais) é que nunca fez parte da definição de Fonte A. O mecanismo
  implementado aqui (Bernoulli por evento, removendo linhas inteiras de
  Fonte A conforme π cresce) é mais forte do que essa definição formal
  sustenta na letra do texto. Isso não é um erro de implementação — é uma
  operacionalização necessária para dar ao design fatorial um efeito
  quantitativo contínuo em π, que o §5.1.2 como está escrito não
  especifica como produzir. Mas é uma divergência real entre o modelo
  formal (o que vai para o artigo/adversary model) e o mecanismo do
  gerador (o que produz os dados), que precisa de resolução explícita com
  os orientadores: ou (a) documentar esta operacionalização como
  simplificação deliberada do gerador, ou (b) ajustar a redação de §5.1.2
  para refletir o mecanismo real. Nenhuma das duas foi escolhida ainda.

  **`pi=0.0` como retrocompatibilidade estrita**, em todas as camadas
  (`mascara_sobrevivencia_pi`, `ElectionModel.__init__`,
  `gerar_fonte_a_normal`): quando `pi=0.0`, a máscara não consome nenhum
  número aleatório (mesmo princípio já usado por `aplicar_batching` com
  `beta=1`), então nenhum código existente muda de comportamento, mesmo
  recebendo um `random_state_pi` "errado".

  **Teto do design fatorial é decisão do PLANO, não da implementação:**
  `GradeFatorial.pi: list[float]` aceita qualquer lista de floats em
  `[0, 1]` — é a `ElectionModel`/`mascara_sobrevivencia_pi` que validam o
  intervalo completo `[0,1]`, sem hardcodar um teto. O PLANO (§5.2.2) cita
  valores tipicamente em `{0.50, 0.75, 0.90, 0.95}` — escolha de QUAIS
  valores rodar no experimento, não uma restrição de código.

  **Evidência concreta do porquê o teto importa:** em `pi=1.0`,
  `fonte_a_eventos_fronteira()`/`gerar_fonte_a_normal()` retornam
  DataFrame vazio (0 linhas) — confirmado numericamente em
  `notebooks/validacao_visual_pi_fonte_a.ipynb` (célula de checagem
  numérica, fração observada = 0.0 em `pi=1.0`). É o caso degenerado mais
  extremo da divergência descrita acima — em `pi=1.0` o mecanismo do
  gerador remove Fonte A por completo, enquanto a leitura literal do
  PLANO diria que Fonte A permanece observável mesmo aí. O teto do PLANO
  (0.50–0.95, nunca 1.0) provavelmente já evita esse extremo por uma boa
  razão, mesmo que o PLANO não explicite isso — vale essa constatação ir
  junto com o ponto anterior para os orientadores.

  **Suposição v0, alinhamento informal:** mesma linguagem de pendência já
  usada para `tau_kendall`/`taxa`/`volume_medio` — a interpretação de "π =
  capacidade de atribuição do detector" foi verificada contra a
  documentação oficial da Aztec Network (já citada nas entradas
  anteriores), e está alinhada informalmente com o orientando, mas ainda
  NÃO é consenso formal com os orientadores — inclui as duas pendências
  em aberto registradas acima (divergência com §5.1.2, e o porquê do
  teto).

- **`ParametrosPopulacionaisStub.candidato_alvo` amplia o tipo para
  `int | None` — só o tipo, sem lógica de sorteio ainda.**
  `src/pipeline/config.py`. `None` é reservado para "sortear o
  candidato-alvo por janela/cenário", funcionalidade que fica para uma
  tarefa futura em `src/pipeline/geracao.py` (que hoje lê
  `populacionais.candidato_alvo` só como `int`, passado direto a
  `ElectionModel(candidato_alvo=...)` — não reconhece `None` ainda; passar
  `None` hoje quebraria `ElectionModel.__init__`, que valida
  `0 <= candidato_alvo < n_candidatos`). Mesmo princípio de
  retrocompatibilidade estrita v0 já usado por `pi=0.0`
  (`src/generator/privacidade.py`) e `beta=1`
  (`layer2_copula.aplicar_batching`): o default continua `0`, idêntico ao
  de antes desta tarefa — um `int` explícito não muda nenhum
  comportamento existente. Diferença importante em relação a `pi`/`beta`:
  lá, o valor "neutro" (`0.0`/`1`) já era suficiente para o mecanismo
  inteiro funcionar como no-op; aqui, `None` sozinho não faz nada — só
  passa a ser aceito PELO TIPO, sem nenhum código consumidor reagindo a
  ele ainda. Não confundir "tipo aceito" com "funcionalidade implementada".
- **`candidato_alvo` — síntese consolidada das duas tarefas (tipo +
  sorteio), mesmo padrão da síntese de π.** A entrada acima registrou só a
  ampliação de tipo (`int | None`); esta consolida o mecanismo completo,
  já implementado em `gerar_par_de_classes_real` (`src/pipeline/geracao.py`).

  **Onde o sorteio acontece:** dentro de cada um dos dois loops (positiva
  e negativa), ANTES de construir `ElectionModel` — quando
  `populacionais.candidato_alvo is None`, uma seed local
  `seed_candidato_alvo = seed_modelo.spawn(1)[0]` é derivada e o valor é
  sorteado via
  `int(np.random.default_rng(seed_candidato_alvo).integers(0, populacionais.n_candidatos))`
  (o `int(...)` evita vazar `np.int64` para um campo `int` puro). Quando
  `candidato_alvo` é um `int` explícito, nenhuma seed nova é derivada —
  branch sem sorteio, idêntico ao código anterior a estas duas tarefas.

  **Independência entre classes do MESMO `window_id` — decisão
  deliberada, não um descuido:** positiva e negativa sorteiam com
  `seed_modelo`s distintas (raízes diferentes de `derivar_seeds`, por
  construção), então a mesma janela pode ter candidatos-alvo diferentes
  nas duas classes. Verificado em teste
  (`test_candidato_alvo_none_positiva_e_negativa_sorteiam_independentemente`,
  `tests/test_pipeline_geracao.py`) — não assumido.

  **Efeito colateral no `spawn_key` das seeds já existentes, nas DUAS
  classes, só quando `candidato_alvo is None`:** como
  `seed_candidato_alvo` precisa existir antes da construção do
  `ElectionModel` (é argumento do construtor), ela vira o PRIMEIRO
  `.spawn()` chamado sobre `seed_modelo` nesse caminho, empurrando os
  spawns seguintes em uma posição — SIMETRICAMENTE nas duas classes:
  - Classe positiva: `seed_pi_positiva` passa de `spawn_key=0` para `1`.
  - Classe negativa: `seed_fonte_a_negativa`/`seed_pi_negativa` passam de
    `spawn_key=0,1` para `1,2`.
  Isso muda os valores numéricos dessas seeds em relação ao código
  anterior, mas só no caminho `candidato_alvo=None`, que não era
  executável antes (não havia HDF5 de produção nesse caminho para
  quebrar). Quando `candidato_alvo` é `int` explícito (sem `.spawn()`
  novo), a ordem/valores de `seed_pi_positiva`/`seed_fonte_a_negativa`/
  `seed_pi_negativa` permanecem BYTE-A-BYTE idênticos ao código anterior
  — **verificado empiricamente, não só argumentado:**
  `test_candidato_alvo_zero_explicito_reproduz_hdf5_do_codigo_anterior_a_esta_tarefa`
  compara o HDF5 gerado pelo código novo contra fixtures
  (`tests/fixtures/candidato_alvo_retrocompat/*.pkl`) geradas ANTES da
  edição desta tarefa, via `pd.testing.assert_frame_equal(check_like=False)`
  em cada uma das 6 tabelas.

  **Achado de metodologia de teste, não do gerador:** hash SHA-256 do
  arquivo `.h5` bruto não serve para checar retrocompatibilidade de
  conteúdo — `pd.HDFStore`/PyTables embute timestamp/metadado interno a
  cada escrita, então duas escritas do MESMO DataFrame produzem arquivos
  com hashes diferentes mesmo sem nenhuma mudança de conteúdo (verificado
  empiricamente: ~11 bytes divergiram entre duas escritas idênticas com
  poucos segundos de intervalo). Por isso as fixtures de referência salvam
  o CONTEÚDO lido de volta (`pd.read_hdf` → `.to_pickle()`), não o arquivo
  `.h5` em si — `.pkl` em vez de `.parquet` porque `pyarrow`/`fastparquet`
  não são dependências diretas do projeto (`pyarrow` aparece só como
  transitiva de outra lib já instalada; `.pkl` é nativo do pandas e
  preserva dtype exatamente).
- **`ParametrosPopulacionaisStub.eleitores_por_secao` — forma preferencial
  de derivar `n_secoes` de `n_agentes`, exclusiva do cenário de
  sensibilidade.** `src/pipeline/config.py`. Aproximação de seções
  eleitorais brasileiras reais (~300–400 eleitores/seção), decisão
  confirmada com os orientadores (Item 1, reunião de 2026-09) — mas só
  para uso no cenário de sensibilidade (`n_agentes=5000`); no cenário
  principal (`n_agentes=500`), o campo fica em `None` e `n_secoes`
  permanece fixo no default. Sem default diferente de `None` aqui
  deliberadamente: o valor exato dentro de 300–400 é escolha do ponto de
  chamada, não da dataclass — mesma disciplina de "quem chama decide o
  valor" já usada para `taxa`/`volume_medio`/`tau_kendall`.

  **Mecanismo:** quando setado, `__post_init__` recalcula
  `n_secoes = math.ceil(n_agentes / eleitores_por_secao)` — mesmo padrão
  de `math.ceil` (nunca `round()`/`floor()`) já usado em `ElectionModel`
  para `n_municipios`/`n_estados`. `_N_SECOES_DEFAULT` (constante de
  módulo, `5`, o valor que já era o default de `n_secoes` antes desta
  tarefa) foi extraída especificamente para servir de referência única na
  checagem de ambiguidade abaixo — não é uma segunda fonte de verdade
  duplicada, é a MESMA constante usada como default do campo.

  **Checagem de ambiguidade e sua limitação conhecida, aceita
  deliberadamente:** se `eleitores_por_secao is not None` e
  `n_secoes != _N_SECOES_DEFAULT`, `__post_init__` levanta `ValueError` —
  os dois campos setados juntos de forma ambígua (qual deveria "vencer"?
  não fica claro). **Limitação:** uma dataclass não distingue "`n_secoes`
  passado explicitamente com o MESMO valor do default" de "`n_secoes` não
  passado" — então `ParametrosPopulacionaisStub(n_secoes=_N_SECOES_DEFAULT,
  eleitores_por_secao=350)` NÃO levanta erro, mesmo `n_secoes` tendo sido
  passado explicitamente; `eleitores_por_secao` "vence" silenciosamente
  nesse caso específico. Não contornado com um sentinel/`Optional` mais
  complexo — aceito como limitação conhecida, documentada e testada
  explicitamente (`test_eleitores_por_secao_com_n_secoes_explicito_igual_ao_default_nao_levanta_erro`,
  `tests/test_pipeline_config.py`), para registrar que é comportamento
  esperado, não um bug a "corrigir" numa tarefa futura sem essa
  informação.

  **`runner.py`/`geracao.py` não precisaram de nenhuma mudança:** os dois
  só leem `populacionais.n_secoes` já resolvido (depois de
  `__post_init__` já ter rodado) — o recálculo é inteiramente interno à
  dataclass, transparente para o resto do pipeline.
- **Janela de fragmentação de `aplicar_batching` — FIXA (12s, tempo de
  bloco Ethereum pós-Merge), substituindo `delta_t/beta`.**
  `src/generator/layer2_copula/copula.py`. Fecha a pendência já registrada
  na entrada "Redução de amplitude por β não é monotônica — achado
  documentado, não corrigido" (acima): aquela entrada identificou que a
  fórmula `delta_t/beta` fazia a janela ENCOLHER conforme β crescia,
  produzindo amplitude de pico em formato de V em vez de degradação
  monotônica, e listava "mudar a fórmula da janela de fragmentação...
  decisão que envolve o Prof. Alexandre" como uma das duas saídas
  possíveis, nenhuma escolhida até então. **Decisão tomada na reunião de
  orientadores (2026-09):** janela fixa, independente de β e de `delta_t`.

  **Calibração:** `_JANELA_FRAGMENTACAO_FIXA = 12 / 3600 ≈ 0.00333`
  timesteps — 12 segundos é o tempo de bloco/slot do Ethereum pós-Merge
  sob Proof-of-Stake (determinístico por slot, especificação oficial do
  protocolo), convertido para a unidade já fixada no gerador (1 timestep
  = 1 hora, ver docstring de `delta_t` em `ElectionModel`). `delta_t`
  continua parâmetro obrigatório de `aplicar_batching` (usado como offset
  — os timestamps originais, que já vivem em `[0, delta_t]`, seguem sendo
  a base sobre a qual os sub-eventos são amostrados), mas deixa de
  determinar a LARGURA da janela; `beta` continua determinando quantos
  sub-eventos, não mais a largura.

  **Granularidade de bucketização (1 timestep = 1 hora) permanece
  inalterada — a correção opera em outra camada.** Esta mudança atua
  sobre o timestamp CONTÍNUO, antes da bucketização
  (`int(np.floor(t))` em `fonte_a_eventos_fronteira`/
  `gerar_fonte_a_normal`) — não afeta o schema do HDF5 (coluna
  `timestep`, inteiro, continua exatamente como antes). As duas
  granularidades (bucketização em hora vs. janela de fragmentação em
  frações de hora) são conceitos independentes, só compartilhavam a
  mesma unidade de medida (timestep) por convenção, nunca a mesma escala
  numérica.

  **Sanity Check 3 (PLANO §5.2.3) NÃO precisa ser reformulado — a
  correção ataca a causa raiz, não o critério de validação.** A entrada
  anterior listava "reformular o critério do Sanity Check 3" como a
  OUTRA saída possível (opção b, não escolhida); com a fórmula corrigida
  na origem, essa alternativa fica sem necessidade — a expectativa
  original do PLANO (degradação monotônica do F1 conforme β aumenta)
  permanece a hipótese válida a testar, não descartada nem substituída.
  Ainda não pode ser verificada (depende do detector/M1-M2-M3, que não
  existem) — fica como reverificação pendente para quando esses módulos
  existirem, não uma validação nova requerida por esta mudança.

  **Testes atualizados, não só ajustados:**
  `tests/test_layer2_copula.py::test_batching_fragmenta_em_beta_sub_eventos_na_janela_delta_t_beta`
  testava a fórmula antiga DIRETAMENTE na própria asserção (usava
  `delta_t/beta` para calcular os limites esperados da janela) — renomeado
  para `test_batching_fragmenta_em_beta_sub_eventos_na_janela_fixa` e
  reescrito para checar contra `_JANELA_FRAGMENTACAO_FIXA`, importada de
  `copula.py` (não reexportada no `__init__.py` do pacote — é privada por
  convenção, então os testes importam direto do módulo).
  `tests/test_layer1_abm.py::test_beta_maior_que_um_fragmenta_eventos_por_agente`
  calculava `janela_fragmento = modelo.delta_t / modelo.beta` como limite
  da asserção — continuaria "passando" sem alteração (a nova janela é
  numericamente menor, `0.00333 < 10.0`), mas testando um valor sem
  significado; corrigido para comparar contra a mesma constante importada,
  em vez de deixar um teste que passa por acidente. Nenhum outro teste de
  β/batching dependia da fórmula (confirmado por leitura antes de editar).

  **Pendência não resolvida nesta tarefa, sinalizada para decisão
  futura:** a docstring do parâmetro `beta` em `ElectionModel` ainda
  descreve o efeito como "reduzindo a amplitude do pico observável em
  Fonte A por fator `1/β`" — essa é uma afirmação sobre o EFEITO
  (consequência da fórmula antiga), não sobre a fórmula em si; não foi
  alterada aqui porque o efeito real pós-correção (a janela fixa restaura
  monotonicidade? em que medida?) ainda não foi validado numericamente. O
  notebook `validacao_visual_batching_granularidade_visao_geral.ipynb`
  também fica com números desatualizados (picos/`janela_fragmento`
  impressos refletem a fórmula antiga) — não regenerado nesta tarefa.
- **`timestamp_medio`/`dispersao_timestamp` — timestamp contínuo (pré-bucketização)
  de Fonte A preservado no HDF5, colunas adicionais, schema aditivo.**
  `src/pipeline/storage.py` (`_DTYPES_FONTE_A`), `src/generator/layer1_abm/model.py`
  (`fonte_a_eventos_fronteira`) e `src/generator/normal_mode/trafego.py`
  (`gerar_fonte_a_normal`). Motivação: `timestep` (bucket de 1 hora) já
  descartava, por `int(np.floor(t))`, qualquer timestamp contínuo antes de
  chegar ao HDF5 — tornando estruturalmente impossível, no dado persistido,
  observar qualquer efeito em escala de segundos (ex. a janela fixa de
  `aplicar_batching`/`_JANELA_FRAGMENTACAO_FIXA`, entrada acima) dentro de
  uma mesma hora. Mudança aditiva, sem alterar nenhum dos 6 eixos do design
  fatorial (π, g, Δt, λ, ρ, β) nem a coluna `timestep`/sua granularidade de
  bucketização — decisão defensável por si só, sem necessidade de aprovação
  dos orientadores (ao contrário da janela fixa acima, que mexia num
  mecanismo do adversary model). Aplicada às duas classes (positiva e
  negativa) por simetria — nenhuma política de schema/custo em `storage.py`
  desaconselhava isso (`_linhas_fonte_a` só copia `cenario.fonte_a` inteiro
  via `.copy()`, sem seleção de colunas por classe; custo de um `float64` a
  mais por linha é desprezível frente ao HDF5 total).

  **Mecanismo — duas colunas, não uma, calculadas por `groupby(timesteps)`
  sobre os timestamps contínuos (mesmo padrão já usado para
  `volume_por_timestep`, `trafego.py`):** `timestamp_medio` (média por
  bucket — satisfaz `int(np.floor(timestamp_medio)) == timestep` sempre,
  verificado em teste) e `dispersao_timestamp` (desvio-padrão POPULACIONAL,
  `ddof=0`, não o default do pandas — `ddof=1` produziria `NaN`, não `0.0`,
  para um bucket de um único evento; `ddof=0` dá exatamente `0.0`,
  verificado em teste). Refinamento feito em conjunto com o usuário durante
  o planejamento: uma única coluna agregada (média ou mínimo) mediria só
  tendência central — o efeito de β está na DISPERSÃO dos sub-eventos
  dentro do bucket, não na sua posição.

  **Achado central, com destaque — `dispersao_timestamp`, do jeito
  implementado, NÃO resolve o problema que motivou o pedido; não confundir
  "a coluna existe" com "o problema foi resolvido":** verificado
  empiricamente com a mesma configuração `kwargs_batching` do notebook
  `batching_janela_fixa.ipynb` (300 agentes, `rho=1.0`, `delta_t=50.0`) que
  `dispersao_timestamp` MÉDIA por bucket é praticamente idêntica entre β=1
  (`0.231287`) e β=20 (`0.231684`). Causa: com múltiplos agentes e
  `rho=1.0` concentrando o timing, dezenas de agentes DIFERENTES já caem no
  mesmo bucket de hora por coincidência (até 104 eventos no mesmo timestep,
  verificado diretamente em `eventos_desembolso`) — essa dispersão "de
  fundo" entre eventos de agentes distintos (ordem de grandeza ~0.23, a
  própria dispersão de `_amostrar_timestamps_desembolso`) domina
  completamente a dispersão que a fragmentação de β introduz (ordem de
  grandeza ~0.001, a escala de `_JANELA_FRAGMENTACAO_FIXA`) — confirmado
  isolando um único evento original via `aplicar_batching` diretamente,
  onde o efeito de β aparece claramente (`std` de `0.0` em β=1 para
  `~0.001` em β>1). A coluna, nesta agregação por bucket multi-agente, é
  preservação de dado bruto útil por si só (pode servir a outras decisões
  futuras), mas NÃO é uma feature funcional de detecção de β nesta
  granularidade — por isso não há teste de propriedade cross-β nesta
  tarefa (testar contra um efeito que sabidamente não aparece seria
  enganoso); só um teste de consistência (`timestamp_medio`/`timestep`,
  `dispersao_timestamp==0.0` em bucket de um único evento).

  **Pendência genuína, não resolvida aqui:** tornar o efeito de β
  observável de verdade exigiria uma granularidade por EVENTO (não por
  bucket) — mudança de schema real, a decidir com os orientadores quando o
  experimento de robustez de β (`RobustezBeta`/`expandir_grade_robustez`,
  desconectado do runner, ver entrada "Gap descoberto e documentado" acima)
  for de fato desenhado. Não é bloqueante agora: `expandir_grade()` sempre
  força `beta=1` no grid principal, β não está no caminho crítico da
  geração do dataset principal.

  **Fixture de retrocompatibilidade atualizada, não recriada do zero:**
  `tests/fixtures/candidato_alvo_retrocompat/fonte_a.pkl` (usada por
  `test_pipeline_geracao.py::test_candidato_alvo_zero_explicito_reproduz_hdf5_do_codigo_anterior_a_esta_tarefa`)
  precisou ser regenerada — as 2 colunas novas quebravam a comparação de
  shape contra a fixture antiga (6 colunas). Verificado antes de
  regenerar, não assumido: as 6 colunas antigas são BYTE-A-BYTE idênticas
  entre a fixture antiga e o HDF5 gerado pelo código novo
  (`df_novo[colunas_antigas].equals(df_referencia)` — `True`) — a
  regeneração só adiciona `timestamp_medio`/`dispersao_timestamp`, não
  reintroduz o teste do zero. As outras 5 fixtures (`fonte_b`,
  `fonte_c_*`, `metadados_janela`) não foram tocadas — fora do escopo desta
  mudança.
- **Bug corrigido — `delta_t=0.0` corrompia Fonte B com `NaN` silencioso;
  Fonte B = Fonte A quando `janela<=0`.** `src/generator/layer2_copula/copula.py`
  (`gerar_fonte_b`, `_pseudo_observacoes`). **Achado:** durante a geração
  de um dataset de validação de pipeline (não o dataset final), 22% dos
  arquivos HDF5 (60/270) — todos com `delta_t=0.0` (nível legítimo do
  design fatorial, PLANO §5.2.2, `Δt ∈ {0h, 2h, 24h}`) e contrato ativado
  — saíram com a coluna `fonte_b.timestamp` inteiramente `NaN`.

  **Causa raiz:** com `delta_t=0.0`, `_amostrar_timestamps_desembolso`
  (`layer1_abm/model.py`) produz timestamps todos exatamente `0.0` (não
  vazio — `rng.uniform(0,0,...)`/`rng.normal(loc,scale=0,...)` são casos
  degenerados válidos do NumPy, sem erro nem warning). `gerar_cenario_adversarial`
  repassa `janela=modelo_eleicao.delta_t=0.0` para `gerar_fonte_b`. Se
  `tau_kendall != 0` (o caso relevante — coordenação adversarial),
  `_pseudo_observacoes` calculava `timestamps/janela = 0.0/0.0 = NaN` —
  o `np.clip` seguinte NÃO filtra `NaN` (falha as duas comparações do
  clip, atravessa sem alteração) — corrompendo toda a coluna, propagado
  através de `Clayton.percent_point` e do `u_b * janela` final.
  **Assimetria encontrada entre classes:** a classe negativa (modo
  normal), alimentada pelo MESMO `delta_t=0.0` via `janela=` em
  `gerar_cenario_normal`, já degradava graciosamente para Fonte A/B
  vazias — `gerar_fonte_a_normal`/`gerar_fonte_b_normal`
  (`normal_mode/trafego.py`) fazem `rng.poisson(taxa * janela)`, e
  `Poisson(0)` sempre retorna `0`, caindo num early-return já existente
  (`if n_total == 0: return <vazio>`) — proteção acidental, não desenhada
  para este caso especificamente, já que `normal_mode` nunca chama a
  cópula. Só a classe positiva (via `_pseudo_observacoes`) não tinha
  proteção equivalente.

  **Decisão de correção — fundamentação matemática, não escolha
  arbitrária de negócio:** com `janela<=0`, todos os timestamps de Fonte
  A coincidem no mesmo instante — massa pontual, sem variância. τ_Kendall
  (estatística de postos) não é estatisticamente definível nesse caso —
  não há variação para medir dependência entre Fonte A e Fonte B.
  `gerar_fonte_b` agora retorna `fonte_a_timestamps.copy()` quando
  `janela<=0` (antes de qualquer chamada à cópula Clayton) — é a única
  leitura matematicamente consistente de "sem janela de observação", não
  uma convenção escolhida entre alternativas equivalentes. Documentado no
  docstring da função.

  **Defesa em profundidade:** `_pseudo_observacoes` agora levanta
  `ValueError` explícito se `janela<=0`, em vez de permitir `0/0=NaN`
  silencioso — não deveria disparar no fluxo normal (o early-return de
  `gerar_fonte_b` intercepta antes), mas protege qualquer chamador futuro
  que reintroduza o mesmo bug.

  **Pesquisa no PLANO, sem resposta encontrada:** não há, em
  `docs/PLANO TCC ARTIGO V4_2.md` nem em `docs/adversary_model_draft.tex`,
  nenhuma prosa descrevendo o comportamento esperado de Fonte A/B quando
  Δt=0h — só a lista do design fatorial (`Δt ∈ {0h, 2h, 24h}`, PLANO
  linha 194). A interpretação usada na correção (massa pontual → Fonte B
  = Fonte A) é inferência da fundamentação matemática do problema, não
  algo já especificado no projeto — registrado aqui para o caso de essa
  leitura precisar ser revisitada com os orientadores no futuro.

  **Fora do escopo desta correção:** nenhuma mudança em Item 5 (λ/taxa/
  volume não calibrados), Item 6 (ρ/prop_racional na utilidade do
  adversário), ou qualquer outra pendência já registrada acima.
- **`resultado_alvo = K_RESULTADO_ALVO / n_candidatos`, substituindo o
  default fixo `0.5` de `ElectionModel` — achado: `0.5` produzia ativação
  binária 0%/100%/100% em `recompensa ∈ {0.5, 1.0, 1.5}`, não um
  gradiente.** `src/pipeline/config.py` (`K_RESULTADO_ALVO`, `k=2.0`),
  `src/pipeline/geracao.py` (`gerar_par_de_classes_real`).

  **Achado que motivou a mudança, verificado diretamente no dataset de
  produção v1 (270 arquivos, 270.000 janelas positivas, não estimativa):**
  com `resultado_alvo=0.5` (maioria absoluta) e `n_candidatos=5`
  (baseline de voto uniforme ~0.20, `_voto_e_candidato_alvo`), a taxa de
  ativação (`contrato_ativado`, coluna já persistida em `metadados_janela`
  — `storage.py:82-89`) era **0/90.000 em `recompensa=0.5`, 90.000/90.000
  em `recompensa=1.0`, 90.000/90.000 em `recompensa=1.5`** — em TODA
  combinação de π/Δt/ρ, sem exceção, sem interação desses três eixos com
  a taxa de ativação (confirmado em quebras π×recompensa, Δt×recompensa,
  ρ×recompensa, todas idênticas ao padrão agregado). Não era "recompensa
  baixa ativa pouco" — era um degrau perfeito entre 0.5 e 1.0, tornando
  `recompensa` sozinho um preditor trivial e determinístico da classe
  positiva/negativa dentro da própria classe positiva.

  **Por que `k/n_candidatos` e não um valor fixo:** `_voto_e_candidato_alvo`
  compara a fração de votos do candidato-alvo contra `resultado_alvo`; o
  baseline SEM incentivo (voto de base uniforme sobre `n_candidatos`)
  escala com `1/n_candidatos`, não é uma constante — um `resultado_alvo`
  fixo re-escolhido para `n_candidatos=5` ficaria desalinhado se uma
  rodada futura explorar `n_candidatos` 6-10 (nota de orientação já
  registrada acima, "Escolha de candidato (v0)"). `k=2.0` (`config.py`)
  é decidido por smoke test empírico nesta sessão, não calibração formal
  — mesma categoria de pendência de `tau_kendall`/`taxa_fonte_a`/
  `volume_medio_fonte_a`/`taxa_fonte_b`.

  **Achado conceitual central, relevante para avaliação de M1/M2/M3
  (Semanas 9-10) — os três níveis de recompensa testam "abaixo / próximo
  / acima do limiar de ativação" (C_min), NÃO uma escala contínua
  fraco→forte.** Confirmado por smoke test empírico com `k=2.0`
  (`resultado_alvo=0.40`, `n_candidatos=5`): a distribuição de
  `fracao_candidato_alvo` em cada nível de `recompensa` é estreita e bem
  separada das outras —
  ```
  recompensa=0.5: fracao_candidato_alvo mean=0.373 (std=0.049) -> ativação 11.5%
  recompensa=1.0: fracao_candidato_alvo mean=0.640 (std=0.048) -> ativação 100%
  recompensa=1.5: fracao_candidato_alvo mean=0.802 (std=0.041) -> ativação 100%
  ```
  Por construção matemática do modelo (a relação entre `recompensa` e a
  fração de adesão racional satura rapidamente — ver a curva de adesão já
  documentada na nota de calibração de `recompensa` nos scripts de
  produção), **não existe nenhum valor de `k` que produza um gradiente
  suave nos três pontos ao mesmo tempo**: qualquer `resultado_alvo` fica
  ou abaixo da distribuição de 1.0/1.5 (saturando as duas em ~100%) ou
  acima da distribuição de 0.5 (zerando a ativação nesse nível) — as três
  distribuições estão longe demais entre si para um único limiar
  intermediário produzir uma rampa. **Implicação para M1/M2/M3:** baixa
  performance do detector especificamente em `recompensa=0.5` é
  ESPERADA E REPORTÁVEL — a maioria das janelas positivas desse nível
  tem Fonte A/B genuinamente vazias (ver achado seguinte), não um sinal
  fraco a ser detectado; não deve ser interpretada como falha do
  detector nem como indicação de que o design fatorial precisa de mais
  níveis intermediários de recompensa (isso resolveria o gradiente de
  `fracao_candidato_alvo`, mas não o de `contrato_ativado`, que continua
  binário por natureza — é uma condição `if resultado >= alvo`, não uma
  variável contínua).

  **Achado adicional, verificado nas janelas NÃO-ativadas de
  `recompensa=0.5` (~88.5% delas) — Fonte A/B ficam genuinamente vazias,
  mas Fonte C carrega um resíduo real de adesão sincera não paga.**
  Verificado diretamente no código e em dados: `resolver_desembolso()`
  (`model.py:355-357`) retorna IMEDIATAMENTE se `contrato_ativado=False`,
  antes de construir a lista de agentes pagos ou amostrar qualquer
  timestamp — `eventos_desembolso` permanece vazio, `fonte_a_eventos_fronteira`
  retorna 0 linhas, `gerar_cenario_adversarial` tem um branch explícito
  que nem chama `gerar_fonte_b` (`cenario.py:149-151`). Confirmado
  empiricamente em 56 janelas não-ativadas amostradas: Fonte A/B/
  `eventos_desembolso` vazios em 100% dos casos, zero exceções — é
  exatamente "if oracle.result==R: transfer(...)" (PLANO §5.1.1),
  condicional binária, não um efeito parcial.

  MAS `agent.aderiu`/`agent.votou_conforme` são decididos na Fase 1
  (`VoterAgent.step()`, `agent.py:82-100`), **antes e independente** de
  a Fase 2 sequer rodar — `_voto_e_candidato_alvo()`, usada por TODAS as
  variantes de Fonte C (`resultado_eleitoral_por_secao/municipio/estado`,
  `fonte_c_resultado_agregado`), conta como voto no candidato-alvo
  qualquer agente com `aderiu and votou_conforme`, **sem checar se o
  contrato ativou**. Confirmado empiricamente (5 seeds, `recompensa=0.5`,
  todas com `contrato_ativado=False`): 90-118 de 500 agentes aderiram e
  votaram conforme sem receber nenhum pagamento, e esses votos SOMAM em
  Fonte C — `fonte_c_resultado_agregado()` fica em ~0.36-0.39, bem acima
  do baseline puro da classe negativa (~0.28, ver achado abaixo). Não é
  um bug — é decorrência direta de `_voto_e_candidato_alvo` já existente
  e coerente com a mecânica real (a decisão de voto acontece na cabine;
  o pagamento é condicional e posterior; um eleitor pode cumprir a
  promessa mesmo que o pagamento nunca chegue). **Implicação para o
  estudo de ablação de fontes (C1-C7):** janelas positivas com
  `contrato_ativado=False` são, se detectáveis, detectáveis SÓ via Fonte
  C isolada — Fonte A/B não carregam nenhuma informação nessas janelas.
  Isso é relevante para interpretar resultados de ablação que removem
  Fonte C: um detector sem Fonte C não tem NENHUM sinal disponível nessas
  janelas especificamente, distinto de janelas ativadas (onde A/B/C
  carregam sinal simultaneamente).

  **Achado auxiliar, não específico desta mudança mas usado para calibrar
  `k` — o baseline da classe negativa (~0.28) é maior que o baseline
  teórico de voto uniforme (0.20), por um mecanismo já existente antes
  desta tarefa.** `VoterAgent.step()` (`agent.py:87-91`): agentes NÃO
  racionais decidem por `rng.random() < propensao`, sem nunca consultar
  `recompensa` — com `recompensa=0.0` (classe negativa), agentes
  racionais nunca aderem, mas os ~10% não-racionais (`prop_racional=0.9`)
  continuam "aderindo" por ruído puro, independente de existir incentivo
  real. Reproduzido isoladamente: `ElectionModel(n_agentes=5000,
  recompensa=0.0, seed=1)` → 527/5000 agentes não-racionais aderem (0
  racionais) → `_voto_e_candidato_alvo().mean() = 0.2822`, batendo com a
  média de 0.2804 observada no grid v1 inteiro (1.350.000 linhas
  janela×seção, idêntica em todo nível de `recompensa`, como esperado —
  a negativa nunca lê esse eixo). Não é um bug — é consequência do
  desenho já existente da regra de decisão não-racional; registrado aqui
  porque foi o dado que corrigiu a calibração de `k` (o baseline
  relevante para "quanto o adversário precisa superar" não é 0.20 puro,
  é ~0.28 com o ruído de adesão já embutido).

  **Progresso parcial do Item 6 ("Temas para decisão com os
  orientadores" — utilidade do adversário nunca formalizada), commit
  `1213144`.** Esta decisão não formaliza a função de utilidade do
  adversário por completo, mas resolve uma peça dela: define
  explicitamente o que CONTA COMO SUCESSO para o adversário (o
  candidato-alvo atingir `K_RESULTADO_ALVO/n_candidatos` dos votos
  válidos) — esse limiar de sucesso é, por definição, parte de qualquer
  função de utilidade do adversário (o termo que a utilidade deveria
  maximizar/satisfazer). Registrado aqui como progresso PARCIAL, não
  fechamento do Item 6: `k=2.0` continua sem calibração formal (decidido
  por smoke test empírico nesta sessão, não por literatura ou consenso
  com orientadores — mesma pendência já registrada acima), e a utilidade
  do adversário provavelmente envolve mais termos além do limiar de
  sucesso (custo/detectabilidade, mencionados no próprio Item 6) que
  esta mudança não toca.

  **Recomendação de avaliação para Semana 9-10 — M1/M2/M3 devem reportar
  métricas separadas por sub-classe, não só positiva-vs-negativa
  agregada.** Verificado no smoke test desta sessão (grade reduzida, 18
  combinações × 300 janelas/classe: 5400 janelas negativas, 3786
  positivas-ativas, 1614 positivas-inativas): ~29,9% das janelas da
  classe positiva (1614/5400, ~14,9% do total das duas classes) têm
  `contrato_ativado=False` — o CSC não ativou, e Fonte
  A/B ficam vazias por construção (não é ruído nem sinal fraco: é
  ausência estrutural de sinal). Recomendação: avaliar M1/M2/M3 com
  métricas separadas para três grupos — (1) negativa, (2) positiva com
  `contrato_ativado=True` (Fonte A/B/C todas carregam sinal), (3)
  positiva com `contrato_ativado=False` (só Fonte C carrega o resíduo
  de adesão sincera não paga, ver achado acima) — além da métrica
  agregada positiva-vs-negativa tradicional. Sem essa separação, baixa
  performance do detector no grupo (3) seria indistinguível de "detector
  fraco" quando na verdade reflete a ausência estrutural de sinal em
  A/B para esse subconjunto — risco de má interpretação dos resultados,
  não um problema do detector em si.
- **`g=["pool"]` é a única granularidade usada no dataset de produção
  v1/v2 — pendência não-bloqueante para hoje, mas vinculada a OE5/OE6/
  §5.4.6/§7 do PLANO, merece pauta com os orientadores antes de
  qualquer implementação.** OE5 declara granularidade eleitoral (`g`)
  como um dos cinco eixos do design fatorial principal (junto com π, Δt,
  λ, ρ); OE6/§5.4.6/§7 prometem caracterizar `g*` (valor crítico de
  granularidade além do qual a detecção colapsa) e a curva `C_min(π, g,
  Δt)`. **Nenhum dos dois é sustentável com `g` fixo em `"pool"`** — não
  há variação nesse eixo em nenhum dos datasets gerados até agora.

  **O que já funciona, confirmado nesta sessão (não é limitação de
  capacidade do código):** `ElectionModel`/`resolver_desembolso` já
  suportam `secao`/`municipio`/`estado` corretamente — testado tanto
  pelo teste já existente
  (`test_resolver_desembolso_respeita_granularidade_e_unidade_alvo`,
  `tests/test_layer1_abm.py:411-435`, mesma config variando só
  `granularidade`: pool ativa, seção isolada não ativa) quanto por
  verificação própria com a configuração de produção atual
  (`resultado_alvo=k/n_candidatos`): `recompensa=1.0` ativa pool e as 5
  seções individuais; `recompensa=0.5` não ativa nenhuma; `eventos_desembolso`
  reflete corretamente cada decisão (296 eventos quando ativa, 0 quando
  não). `município`/`estado` são DEGENERADOS com `n_agentes=500`
  (hierarquia default colapsa tudo em 1 município/1 estado, já
  documentado acima) — só `g="secao"` é uma granularidade real e não
  degenerada nesse tamanho de população (5 seções distintas, confirmado).

  **O que falta é decisão de design, não implementação de mecanismo:**
  `geracao.py` mapeia `g` para `granularidade` diretamente, mas hardcoda
  `unidade_alvo=0` sempre que `g != "pool"` — nunca sorteia/varia QUAL
  seção é mirada por janela. Mesmo tipo de decisão já resolvida para
  `candidato_alvo=None` (sorteio por janela, commit `0fffdd5`) — a
  mecânica de "sortear um índice por janela antes de construir
  `ElectionModel`" já existe como padrão no código, só precisa ser
  decidida e aplicada a `unidade_alvo` também.

  **Ação necessária antes da fase de caracterização de limites (§5.4.6),
  não hoje:** gerar uma rodada adicional variando `g` — não
  necessariamente o grid completo de 270 combinações, provavelmente
  `g ∈ {"pool", "secao"}` sobre um subconjunto do grid já validado —
  depois de decidir a política de sorteio/escolha de `unidade_alvo`.
  **Não bloqueia a regeneração de hoje nem o início da Semana 9-10** —
  registrado aqui só para não ser esquecido antes da etapa de
  caracterização de `g*`/`C_min(π,g,Δt)`.

- **Bug corrigido (2026-09-17) — `delta_t=0.0` reusado como janela do
  tráfego de fundo (Fonte A/B, classe negativa), zerando `Poisson(taxa*0)`
  e criando separador trivial de classe nas 90 combinações `delta_t=0.0`
  do dataset de produção v2. `dataset_producao_v2` INVALIDADO nessas 90
  combinações — CORRIGIDO no dataset de produção v3, gerado e validado
  (2026-09-17): `output/dataset_producao_v3/` (270/270 arquivos,
  `manifesto_producao_v3.db`/`mlflow_producao_v3.db` consolidados) é a
  versão atual a usar para feature engineering/Semana 9-10, não o v2.**
  `src/pipeline/geracao.py`, `src/pipeline/config.py`,
  `scripts/gerar_dataset_producao_v3.py`.

  **Diagnóstico (sessão anterior, não repetido aqui em detalhe):**
  `geracao.py` passava `params["delta_t"]` diretamente como `janela` em
  `gerar_cenario_normal` (linha que constrói a classe negativa) — mesmo
  valor usado para `ElectionModel.delta_t` (Fase 2/desembolso da classe
  positiva, papel legítimo, PLANO §5.1.2). Com `delta_t=0.0` (nível
  legítimo do design fatorial, `Δt ∈ {0h, 2h, 24h}`), isso zerava
  `Poisson(taxa*0)=0` e a classe negativa ficava com Fonte A/B vazias em
  **100% das janelas** — combinado com a classe positiva concentrando
  eventos em `t=0` sob o mesmo `delta_t=0.0` (comportamento correto do
  lado positivo, não tocado por esta correção — `layer2_copula.gerar_fonte_b`,
  caso `janela<=0`, já coberto por `test_janela_zero_retorna_fonte_a_sem_chamar_copula`
  e `test_delta_t_zero_com_contrato_ativado_nao_produz_nan`), "possuir
  alguma linha em Fonte A/B" virava separador perfeito entre positiva e
  negativa nas 90 combinações `delta_t=0.0` — não sinal adversarial real.

  **Correção:** nova constante `config.JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO
  = 24.0` (maior nível de `delta_t` já presente no design fatorial — reusa
  uma magnitude já validada/gerada no v2, em vez de introduzir uma nova
  ordem de grandeza sem lastro; suposição v0 sem calibração formal, mesma
  categoria de `K_RESULTADO_ALVO`/`tau_kendall`) e função local
  `geracao._janela_trafego_fundo(delta_t)`: retorna o próprio `delta_t`
  quando `!= 0.0` (no-op, 180 das 270 combinações — comportamento
  idêntico ao de antes), e `JANELA_TRAFEGO_FUNDO_QUANDO_DELTA_T_ZERO`
  quando `== 0.0` (90 combinações). `ElectionModel.delta_t` continua
  recebendo `params["delta_t"]` sem alteração — não afeta a Fase 2, Fonte
  C, `resolver_desembolso`, `_amostrar_timestamps_desembolso`,
  `aplicar_batching`, `copula.py` ou a máscara π, em nenhum caso.

  **Verificado empiricamente, não só argumentado (5 seeds de topo, 30
  janelas/seed = 150 janelas negativas):**
  ```
  ANTES do fix (delta_t=0.0 reusado direto): 150/150 janelas negativas
    vazias em fonte_a/fonte_b = 100.00%
  DEPOIS do fix (janela_trafego_fundo=24.0):   0/150 janelas negativas
    vazias em fonte_a/fonte_b =   0.00%

  Heurístico "possui linha em fonte_a OU fonte_b => prevê positiva"
  (150 positivas + 150 negativas, mesmas seeds):
    ANTES:  acurácia = 100.00% (separador perfeito de classe)
    DEPOIS: acurácia =  50.00% (equivalente a chute aleatório)
  ```
  Testes novos em `tests/test_pipeline_geracao.py`:
  `test_janela_trafego_fundo_identica_a_delta_t_quando_delta_t_nao_zero`
  (não-regressão, `delta_t ∈ {2.0, 24.0}`),
  `test_janela_trafego_fundo_usa_constante_quando_delta_t_zero`,
  `test_delta_t_zero_deixa_de_zerar_fonte_a_b_da_classe_negativa` e
  `test_delta_t_zero_possuir_linha_deixa_de_ser_separador_perfeito_de_classe`
  (os dois últimos estatísticos, 5 seeds, não uma seed isolada). Suíte
  completa (148 testes, 143 anteriores + 5 novos) passa sem modificar
  nenhum teste existente — incluindo `test_janela_zero_retorna_fonte_a_sem_chamar_copula`
  (`test_layer2_copula.py`) e `test_delta_t_zero_com_contrato_ativado_nao_produz_nan`
  (`test_adversarial_mode.py`), confirmados nominalmente sem alteração.

  **Docstrings corrigidas:** `normal_mode/cenario.py::gerar_cenario_normal`
  (parâmetro `janela`) não descreve mais `janela` como "tipicamente o
  próprio `delta_t` do cenário" — passou a explicar a distinção conceitual
  e apontar para `_janela_trafego_fundo`/a constante nova.

  **Dataset de produção v3 — gerado e validado (2026-09-17), substitui o
  v2 para qualquer uso a partir de agora.** `output/dataset_producao_v3/`
  (270/270 arquivos): as 180 combinações `delta_t ∈ {2.0, 24.0}` foram
  COPIADAS sem alteração de `output/dataset_producao_v2/` (não
  regeneradas — desnecessário, já que a não-regressão foi confirmada
  empiricamente antes da cópia: uma combinação amostrada, regenerada com
  o código pós-fix e comparada célula-a-célula (`pd.testing.assert_frame_equal`)
  contra o arquivo original do v2, resultou nas 6 tabelas idênticas). As
  90 combinações `delta_t=0.0` foram geradas do zero com o código
  corrigido, via `scripts/gerar_dataset_producao_v3.py`, mesmas seeds
  `[1, 2]` do v2. `output/dataset_producao_v2/` permanece intacto em
  disco (não deletado, não sobrescrito) — mantido só como registro
  histórico do estado pré-fix, não deve mais ser usado para feature
  engineering/Semana 9-10.

  **Checklist de validação nas 90 combinações novas — todos passaram:**
  manifesto vs. disco (90/90 `success`, 90 arquivos em disco, todos
  presentes); schema/NaN (0 falhas de schema em 8 colunas, 0 NaN em
  667.035 linhas de fonte_a e 22.052.955 linhas de fonte_b); `candidato_alvo`
  variando (5 valores distintos por seed, ex. seed=1:
  `{0:211, 1:197, 2:212, 3:181, 4:199}`); taxa de ativação por recompensa
  (`0.5`→9,55%, `1.0`→100%, `1.5`→100% — idêntico ao padrão já visto no
  dataset completo, confirmando que Fonte C/`resolver_desembolso` não foi
  afetado pelo fix, só o tráfego de fundo).

  **Separabilidade de classe, medida diretamente nas mesmas 90
  combinações, antes (v2) vs. depois (v3):**
  ```
  fração de janelas NEGATIVAS vazias em fonte_a/fonte_b (90.000 janelas):
    ANTES (v2):  100,00% (90000/90000)
    DEPOIS (v3):   0,00% (0/90000)

  acurácia bruta do heurístico "possui linha em A/B => prevê positiva"
  (90.000 positivas + 90.000 negativas):
    ANTES (v2):  84,93%
    DEPOIS (v3): 34,93%
  ```
  A queda da acurácia bruta não é piora — é um artefato de como esse
  heurístico fixo foi formulado (com quase todas as negativas passando a
  ter linha em A/B, "possui linha ⇒ positiva" vira essencialmente "sempre
  prever positiva", que erra toda negativa). A métrica correta de
  separabilidade trivial é a distância em relação ao acaso (classes
  balanceadas 1:1, baseline 50%): **34,93 pontos percentuais de vantagem
  sobre o acaso ANTES, caindo para 15,07pp DEPOIS** — redução real, mas
  não elimina toda a separabilidade residual (a fração de 30,15% de
  janelas positivas com contrato inativo, que também ficam sem linha em
  A/B, é um resíduo estrutural já documentado acima — "Achado conceitual
  central" — não afetado por esta correção, fora do escopo dela).

  **`manifesto_producao_v3.db`/`mlflow_producao_v3.db` (dentro de
  `output/dataset_producao_v3/`):** consolidados com 270/270 linhas/runs
  `status=success` (180 copiadas do manifesto/MLflow do v2 com
  `caminho_output` ajustado para `dataset_producao_v3/`, mesmo formato de
  `registrar_run_mlflow`, + 90 novas desta geração).

  **Nada mais pendente para destravar o uso do dataset em feature
  engineering/Semana 9-10** no que diz respeito a este bug específico —
  `output/dataset_producao_v3/` é a versão corrigida e validada. As
  demais pendências já registradas neste arquivo (placeholders de
  `taxa_fonte_a`/`volume_medio_fonte_a`/`taxa_fonte_b`, `g="pool"` fixo,
  2 seeds em vez de 5, resíduo de separabilidade de 15,07pp acima do
  acaso) continuam de pé, não resolvidas por esta correção.

## Peculiaridade — positiva_inativa e ausência total em Fonte A/B

`positiva_inativa` é 100,0000% vazia em Fonte A e B em todo o v3
(81.405/81.405 janelas, zero exceção), sem variação com π/Δt. Fonte C
carrega o único sinal (resíduo ~0,37). Mecanismo já documentado (linhas
988-1023): decorrência correta e esperada da ativação condicional do
contrato (`cenario.py:149-159`, `model.py::resolver_desembolso()`) —
quando `contrato_ativado=False`, `eventos_desembolso` fica vazio por
construção, e Fonte B nem é chamada.

**CONFIRMADO (verificação de 22/09):** a causa mecânica do determinismo
é estrutural, não de calibração de valor — as classes positivas (ativa e
inativa) NUNCA recebem tráfego de fundo independente
(`gerar_fonte_a_normal`/`gerar_fonte_b_normal`), diferente da negativa.
Fonte A/B nas positivas é composta EXCLUSIVAMENTE por eventos ligados ao
CSC. Essa assimetria de arquitetura (negativa = ruído de fundo + eleição
real; positiva = só eventos do contrato) existe no código mas nunca foi
registrada como decisão avaliada e descartada — tem assinatura de
simplificação não questionada, não de escolha deliberada. NÃO é a mesma
pendência que `taxa_fonte_a`/`volume_medio_fonte_a` (essas são sobre
valor de calibração; esta é sobre se deveria existir uma segunda camada
de eventos nas classes positivas).

**Decisão de M2 (22/09):** deixar o modelo aprender esse padrão como
feature legítima (NaN nativo nas estatísticas contínuas de Fonte A/B,
sem sentinela artificial nem supressão) — reflete o comportamento real
de um ataque que nunca ultrapassou C_min, e um detector em produção
veria a mesma ausência.

**RESSALVA:** se a arquitetura do gerador for revista para incluir
tráfego de fundo também nas classes positivas (endereço com atividade
on-chain não relacionada ao ataque, cenário plausível), `positiva_inativa`
deixaria de ser 100% determinística e qualquer métrica de M2 treinada
sobre o padrão de nulidade atual precisaria ser revalidada. Registrar
como novo item de pendência para avaliação com orientadores — categoria
"arquitetura do gerador", não "calibração de valor".

**Implicação de reporte:** métricas de M2 sempre quebradas por grupo
(como M1 já faz) — F1 de `positiva_inativa` tende a saturar perto de 1,0
por esse determinismo estrutural, e não deve ser lido como evidência de
que a Camada 3 (coordenação) está funcionando bem.

- **Camada agregada de features (Dia 4-5, 2026-09-24) — tempo real medido
  no grid completo: 1689,6s (28,18min) para 270 arquivos / 540.000
  janelas, MUITO acima da estimativa original de "poucos minutos
  adicionais além do binning" feita no planejamento.**
  `src/pipeline/features_agregadas.py`,
  `scripts/features_agregadas_grid_completo.py`. Registrado aqui como
  dado de calibração para estimativas futuras (M2/XGBoost sobre o mesmo
  grid, por exemplo) — não extrapolar de `binning.py`/CUSUM (que são
  vetorizados via `groupby` + operações em array) para módulos que somam
  um loop Python adicional por janela, como este.

  **Causa da discrepância com a estimativa, confirmada por profiling
  (`cProfile`) num único arquivo:** o gargalo é overhead de `pandas`
  por-janela (`groupby(...).groupby(...)` iterado com `sort_values`/`copy`/
  `_consolidate_inplace` internos a cada grupo — ~6000 grupos por arquivo
  de 2000 janelas), não o cálculo em si (`corrcoef`/`kendalltau` somam só
  ~25% do tempo de `extrair_features_coordenacao`). Diferente de
  `binning._bin_fonte_b_vetorizado`, que evita esse padrão chamando
  `contagem_por_timestep` uma vez por GRUPO com evento via
  `groupby(...).groupby(...)` só nos grupos não-vazios — os 4 blocos de
  `features_agregadas.py` (`extrair_features_bloco_a/b`,
  `extrair_features_coordenacao`, `extrair_features_bloco_c`) iteram por
  TODAS as ~540.000 janelas via loop Python explícito dentro de
  `groupby(...)`, vazias ou não. Medido isoladamente: ~6,2s/arquivo em
  condições limpas (sem contenda de CPU), consistente e reproduzível em 4
  execuções separadas do grid completo — não é degradação progressiva
  nem vazamento de memória (confirmado processando os arquivos 30-61
  isoladamente após a primeira execução "lenta", tempos idênticos aos
  dos primeiros 30). **Não otimizado nesta etapa** — decisão explícita:
  rodar como está (28min é aceitável para uma extração única, não
  repetida) em vez de vetorizar os loops antes de fechar o Dia 4-5;
  vetorizar seguindo o padrão de `_bin_fonte_b_vetorizado` fica como
  otimização futura se o tempo se tornar bloqueante (ex. se o design
  fatorial crescer, ou se a extração precisar rodar repetidamente).

  **Achado à parte, não relacionado à performance:** a extração em si
  nunca falhou nas 4 execuções do grid completo — todos os erros que
  ocorreram durante esta etapa estavam nas checagens de consistência do
  script de verificação (`scripts/features_agregadas_grid_completo.py`),
  não em `features_agregadas.py`. Dois deles eram o mesmo padrão de bug
  (merge por `(classe, window_id)`, chave não-única no dataset completo,
  já documentado em `binning.py`/`cusum.py` — ver a pendência abaixo sobre
  recorrência desse pitfall), corrigidos com junção posicional. Contagem
  final da suíte após esta etapa: 244 testes (227 baseline + 17 do módulo
  novo, incluindo o teste de regressão do caso `delta_t=0.0`/1 evento),
  244/244 passando.

- **Pendência — helper de junção por `(classe, window_id)`.** Erro de
  merge por chave não-global já ocorreu 3x no projeto (loader/binning,
  cusum, e no script de verificação do Dia 4-5) — `window_id` reinicia
  por classe em cada arquivo, então merge direto sobre múltiplos arquivos
  concatenados produz produto cartesiano espúrio. Documentado em
  docstrings de `binning.py`/`cusum.py`/`features_agregadas.py`, mas a
  documentação passiva não preveniu a recorrência (só quem já leu o
  docstring certo evita o erro; testes unitários com fixture de 1 arquivo
  nunca exercitam o caso). Considerar função centralizada (ex.
  `juntar_por_janela(df_a, df_b)`, com validação explícita de unicidade
  de chave antes do merge) na primeira vez que um novo consumidor
  precisar desse join — candidato natural: M2 (Dia 6), se precisar juntar
  features/metadados ou equivalente. **Não precisou entrar no Dia 6**
  (ver entrada abaixo): `features_agregadas_v3` já produz `features`/
  `metadados` alinhados posicionalmente (mesmo índice, mesma ordem,
  confirmado empiricamente antes de usar), sem merge adicional — pendência
  continua em aberto para um consumidor futuro que precise de fato juntar
  por essa chave.

- **M2 — XGBoost+SHAP (Dia 6, 2026-09-25) — módulo implementado, treinado
  no grid completo, achado central: Fonte C domina o sinal de detecção,
  ameaçando o critério de sucesso falsificável do TCC (§5.4.5).**
  `src/pipeline/m2_xgboost.py` (8 funções: `carregar_dataset_m2`,
  `preparar_matriz_treino`, `treinar_xgboost`, `calcular_metricas_m2`,
  `amostrar_para_shap`, `calcular_shap_values`, `ranking_importancia_shap`,
  mais as constantes `_COLUNAS_EXCLUIDAS_FEATURES`/`_COLUNAS_CAMADA_1_CRUA`),
  `scripts/rodar_m2_grid_completo.py`, `scripts/ablacao_c4_sem_fonte_c.py`,
  `scripts/medir_tempo_m2_amostra.py`. Target binário `negativa=0`,
  `{positiva_ativa, positiva_inativa}=1` (decisão do usuário, não
  reaberta); split intra-cenário já existente (`train`/`val`/`test`,
  70/15/15 por `window_id` dentro de cada arquivo) reaproveitado sem
  merge adicional; `val` usado para early stopping (não é tuning);
  métricas sempre estratificadas por `(delta_t, recompensa, pi) ×
  subgrupo_positivo`, mesma estrutura de `cusum.calcular_metricas_m1`
  (réplica exata: `grupo` nunca entra no `groupby` direto, pareamento
  separado negativa×positiva_ativa e negativa×positiva_inativa), com
  AUROC adicionada. SHAP via `TreeExplainer` sobre amostra estratificada
  `grupo × pi × delta_t` (~18.000 linhas), reportando duas visões
  (`"agregado"` e `"por_pi"`, emenda aprovada ao plano — PLANO §5.3.2
  exige a quebra por π, o ranking agregado sozinho não atende).

  **19 testes novos** (`tests/test_pipeline_m2_xgboost.py`), suíte
  completa em **263/263 passando**, sem regressão em nenhum dos 3
  commits desta etapa.

  **Tempo real medido no grid completo, MUITO abaixo do teto de 1h do
  gate do plano (decisão 5) e MUITO abaixo do padrão de discrepância já
  visto no Dia 4-5 — achado oposto ao do Dia 4-5, registrado aqui por
  simetria de calibração:** treino completo (378.000 linhas de treino +
  81.000 de val) em **2,79s**, parando em **28 árvores** via early
  stopping (bem antes do `n_estimators` default). SHAP em amostra de
  18.000 linhas: **0,80s**. Projeção do Prompt 2 (amostra de 25.000
  linhas, extrapolação linear) tinha estimado 25,5s — a medição real
  bateu bem próximo dessa ordem de grandeza. **Contraste deliberado com
  a entrada do Dia 4-5** (que rodou 5x mais devagar que o estimado, por
  overhead de `groupby` Python não-vetorizado): XGBoost é biblioteca C++
  compilada, hiperparâmetros default escalam de forma muito mais barata
  que o padrão de loop Python por-janela dos módulos anteriores do
  pipeline — não generalizar nenhuma das duas experiências para a outra
  sem medir de novo.

  **Achado principal — dominância de Fonte C no modelo completo (C7,
  A+B+C):** `fonte_c_media` domina o ranking SHAP agregado (6,898890,
  ~7x a segunda feature, `fonte_b_n_eventos_total` em 0,952816) — mesmo
  padrão de dominância se repete de forma praticamente idêntica em todos
  os 5 níveis de π (0,00 a 0,95) no ranking `"por_pi"`. **13 das 26
  features em SHAP=0,000000, incluindo TODO o Bloco de coordenação**
  (`tau_kendall_ab`, `lag_correlacao_cruzada_otimo`,
  `correlacao_cruzada_maxima`) e a maior parte das estatísticas de IET
  de Fonte A. F1/AUROC=1,000 para `positiva_ativa` em TODOS os níveis de
  π, **sem nenhuma degradação mesmo em π=0,95** (mascaramento máximo de
  Fonte A) — evidência independente do SHAP (via métricas, não só
  importância) de que o modelo não está usando sinal de Fonte A de forma
  detectável nesta configuração.

  **Achado secundário — ablação pontual C4 (A+B, sem Fonte C), Prompt
  3.5, não o estudo de ablação C1-C7 completo (esse continua em §5.4,
  Semanas 14-17):** removida Fonte C, a dominância **migra**, não
  desaparece — `fonte_b_n_eventos_total` passa a SHAP=10,260477 (ainda
  mais dominante que `fonte_c_media` era), seguida de
  `fonte_a_n_eventos_total` (2,003586). **O Bloco de coordenação
  permanece em SHAP=0,000000 mesmo sem Fonte C disponível** — o modelo
  não passa a usar coordenação só porque o atalho mais fácil (Fonte C)
  foi removido; migra para o próximo atalho mais fácil (contagem bruta
  de Fonte B). Métricas C4 vs. C7: idênticas em `delta_t=0,0` (ambas
  1,000 em todos os π); a diferença aparece só em `delta_t=2,0`, com
  precisão degradando conforme π aumenta (ex. `recompensa=0.5, π=0.95`:
  precisão cai de 0,933 em C7 para 0,491 em C4) — **recall permanece
  1,000 em todos os estratos onde há positivas em C4**, ou seja, toda a
  degradação de C4 vs. C7 é via aumento de falsos positivos, não perda
  de verdadeiros positivos.

  **Causa raiz diagnosticada (investigação separada, mesma sessão) —
  homogeneidade de apoio eleitoral orgânico entre candidatos, suposição
  v0 já deliberada e testada, não uma lacuna nova.**
  `model.py:259`: `candidatos_preferidos = self.rng.integers(0,
  n_candidatos, size=n_agentes)` — voto de base uniforme, sem nenhum
  peso/popularidade por candidato, em nenhum lugar do código (confirmado:
  não é "implementado e desconectado" como `RobustezBeta`, é simplesmente
  inexistente). Já documentado como suposição v0 deliberada
  (`agent.py:39-45`, "categórica uniforme... sem preferência
  ideológica/demográfica") e coberto por teste que a trata como
  comportamento ESPERADO, não como pendência
  (`tests/test_layer1_abm.py::test_n_candidatos_maior_que_um_conta_voto_de_base_sem_incentivo`,
  valida `fonte_c_resultado_agregado() ≈ 1/n_candidatos` com
  `abs=0.03`). **Verificado empiricamente no v3** (540.000 linhas):
  `fonte_c_media` na classe negativa varia só entre `0,279953` e
  `0,280450` — DUAS combinações de média possíveis em 90 combinações de
  `(delta_t, pi, rho, seed)`, diferindo exclusivamente por `seed` (1 vs.
  2), nunca por π/Δt/ρ/recompensa (esperado — negativa nunca lê esses
  eixos). Diferença de média entre as duas seeds: `0,0005` — desprezível
  frente ao desvio-padrão dentro-de-seed (~0,0205, ruído amostral
  janela-a-janela do ABM, não heterogeneidade estrutural entre
  cenários). `candidato_alvo` (sorteado independentemente por janela,
  `geracao.py`) usa uma seed própria (`seed_candidato_alvo =
  seed_modelo.spawn(1)[0]`, fora do `ElectionModel`), estatisticamente
  independente do sorteio de `candidato_preferido` (dentro do
  `ElectionModel`, via `self.rng`) — sem correlação possível por
  construção entre qual candidato é alvo do CSC e sua popularidade de
  base (que, de todo modo, hoje não existe).

  **Caminho de mudança identificado, NÃO implementado — pendência de
  gerador, mesma categoria de `taxa_fonte_a`/ρ/`g` fixo:** trocar
  `model.py:259` de `rng.integers(0, n_candidatos, size=n_agentes)`
  (uniforme) para `rng.choice(n_candidatos, size=n_agentes,
  p=pesos_popularidade)`, com `pesos_popularidade` como novo parâmetro
  do `ElectionModel` — ex. amostrado de uma Dirichlet por seed/cenário,
  para que a classe negativa deixe de ser quase-determinística perto de
  `1/n_candidatos` e passe a ter eleições organicamente apertadas em
  alguns cenários, forçando o detector a precisar de A/B/coordenação
  para diferenciar "candidato popular sem CSC" de "CSC ativo". Decisão
  de parametrização (Dirichlet? outro mecanismo? qual variância entre
  cenários?) não tomada — fica para decisão explícita com os
  orientadores, mesma disciplina de pendências de calibração já
  registradas neste arquivo.

  **Pendências abertas desta etapa, nenhuma bloqueante para o
  encerramento do Dia 6, registradas para retomada futura:**

  a. **Etapa 8b original (excluir Camada 1 crua de A/B) — NÃO
     executada, não por esquecimento.** Desenhada no plano original
     antes do achado de dominância de Fonte C; o achado do Prompt 3.5
     (remover Fonte C só desloca a dominância para
     `fonte_b_n_eventos_total`, não resolve o problema — revela outro,
     igualmente estrutural) torna a Etapa 8b como estava planejada
     (só excluir contagem/volume bruto de A/B, mantendo Fonte C)
     insuficiente para testar o problema real observado. Precisa ser
     redesenhada considerando os dois achados juntos (Fonte C E
     Camada 1 crua de A/B dominando em sequência, não isoladamente),
     não simplesmente executada como o plano original previa.
  b. **Heterogeneidade de apoio orgânico entre candidatos** — pendência
     de gerador, caminho de implementação já mapeado acima, decisão de
     parametrização em aberto.
  c. **Lacunas do §5.3.1 não implementadas** (z-score agregado por
     janela, entropia temporal, desvio de IET vs. Poisson, mutual
     information ativação×resultado por `g`) — já registrada na entrada
     do Dia 4-5, mantida sem alteração; nenhuma delas foi adicionada
     nesta etapa.
  d. **Ameaça ao critério de sucesso falsificável do TCC (§5.4.5) —
     risco explícito para discussão com os orientadores, não conclusão
     definitiva.** C3 (só Fonte C) parece já resolver o problema de
     detecção quase inteiramente dentro de C7 (A+B+C) — contrariando a
     premissa de que integração multimodal A+B+C é necessária para
     detecção eficaz, premissa central que §5.4.5 formaliza como
     critério de sucesso (C7 precisa superar significativamente
     max(C1,C2,C3)). **Qualificação obrigatória, não descartável:** este
     é um achado preliminar de uma prova de conceito — split
     intra-cenário (ver nota metodológica abaixo), um único regime de
     treino (hiperparâmetros default, sem tuning), um único conjunto de
     seeds (2), e a causa raiz já identificada (homogeneidade de apoio
     orgânico, pendência b acima) pode estar inflando artificialmente a
     separabilidade via Fonte C sozinha. Não é evidência de que a
     detecção multimodal é desnecessária em geral — é evidência de que,
     NESTE dataset com ESTAS calibrações, o atalho estrutural existe e o
     XGBoost o encontra. Precisa constar como risco explícito antes do
     design fatorial completo (§5.4, Semanas 14-17), não deve ser
     silenciado nem resolvido unilateralmente aqui.

  **Nota metodológica reafirmada (herdada do plano original, decisão 4)
  — essencial para não ler os números acima de forma otimista demais:**
  o split usado em todas as métricas desta etapa é **intra-cenário**
  (`train`/`val`/`test` da MESMA combinação de parâmetros, por `window_id`
  dentro de cada arquivo — `storage.calcular_split`). F1/AUROC=1,000
  significa "o modelo reconhece o padrão dentro de um regime paramétrico
  já visto no treino", não "o modelo generaliza para regimes nunca
  vistos" — essa segunda pergunta só é respondida pelo design fatorial
  completo (§5.4, Semanas 14-17), fora do escopo desta etapa. Os achados
  de dominância (Fonte C, depois Camada 1 crua de A/B) são igualmente
  sujeitos a essa ressalva: não se sabe ainda se a dominância se mantém
  sob um split intercenário.

- **Registro de 2026-10-07 — benchmark de custo de M3, consolidação e
  lista fechada de pendências (Dias 7-9).** `scripts/benchmark_m3_custo.py`
  mediu tempo/memória de uma época de LSTM Autoencoder de brinquede nos
  dois shapes reais de `binning.bin_janelas` (24 timesteps para
  Δt∈{0,24}; 2 timesteps para Δt=2) — projeção ponderada corrigida
  (commit `367a82d`) na faixa de ~0,23h a ~0,74h/época no design
  fatorial completo (11.340 runs), com variação de ~3,4x observada
  entre execuções por contenda de CPU (não bug de fórmula) —
  pendência de repetição controlada (5-10 execuções/shape, mediana +
  faixa) antes de número final, registrada.

  `docs/consolidacao_dia8_semana9-10.md` reexecutou M1 sobre o v3
  (determinístico) e confirmou que `Δt=0.0` e `Δt=24.0` produzem
  métricas IDÊNTICAS em M1 e M2, célula a célula (mesmo teto de janela
  de `binning._janela_teto`) — o bug de `Δt=0` pré-fix (separador
  trivial de classe) não reaparece pós-fix, com a ressalva de que os
  dados não distinguem "o fix funcionou" de "os dois níveis são
  indistinguíveis por construção do gerador".

  `docs/pendencias_fechadas_dia9_semana9-10.md` fecha a Semana 9-10 com
  12 pendências categorizadas (`[SÓ ORIENTADOR]`/`[AUTOSSUFICIENTE]`/
  `[BAIXA PRIORIDADE]`) mais o registro de McNemar/C_min como fora de
  escopo até o design fatorial completo, incluindo 4 verificações
  factuais feitas nesta etapa: seeds reais no v3 = 2 (PLANO linha 250
  diz 5); π reais no v3 = 5 níveis incluindo 0,00 (PLANO linha 192
  lista só 4); `RobustezBeta`/`expandir_grade_robustez` continuam
  desconectados do runner; e a assimetria de tráfego de fundo entre
  classes confirmada com as linhas exatas (`geracao.py:304-309`
  positiva via CSC só, `geracao.py:352-361` negativa com Poisson de
  fundo) — somada à heterogeneidade de apoio orgânico já diagnosticada
  no Dia 6, como SEGUNDO confundidor possível empilhado no risco ao
  critério de sucesso falsificável (§5.4.5).

  Redação de §5.3 adiada até os itens `[SÓ ORIENTADOR]` da lista
  fechada serem resolvidos com os orientadores.

  **Prazos (registrados para referência, não decisão desta etapa):**
  abstract IEEE em 10/11, TCC entregue à banca em 15/11, paper IEEE em
  17/11 (mesmo texto do TCC), defesa até 30/11.

- **Popularidade diferencial entre candidatos via Dirichlet (confundidor
  (a), v4) — mecanismo implementado, condicionado a V1/V2 e fundamentação
  na literatura; aceito por um dos orientadores, sem consenso formal dos
  dois.** Endereça o
  item 2 da lista `[SÓ ORIENTADOR]` de `docs/pendencias_fechadas_dia9_semana9-10.md`:
  o voto de base uniforme entre candidatos (`model.py:259`,
  `rng.integers(0, n_candidatos, ...)`) tornava `fonte_c_media` na classe
  negativa quase constante (~0,28 ± 0,0005 entre seeds), um proxy
  quase-determinístico de "houve CSC ativo" — diagnosticado no Dia 6,
  ver entrada "M2 — XGBoost+SHAP" acima.

  **Mecanismo (D1-D6, decisões fechadas com o usuário, não reabertas):**
  cada janela sorteia `p ~ Dirichlet(α·1_n)` (α=`ALPHA_POPULARIDADE_V4=1.0`
  em `config.py`, campo `ParametrosPopulacionaisStub.alpha_popularidade`,
  default `None`) e `VoterAgent.candidato_preferido` passa a ser sorteado
  via `rng.choice(n_candidatos, p=pesos)` em vez de `rng.integers`
  uniforme — `ElectionModel` recebe o novo parâmetro `pesos_popularidade`
  (`None` por default, retrocompatibilidade estrita: o ramo `None`
  preserva `rng.integers(...)` byte-a-byte, na mesma posição do stream;
  `rng.choice` com pesos uniformes NÃO é equivalente em stream, por isso
  os dois ramos não foram unificados). Sorteio por JANELA, nas duas
  classes, independente entre elas (mesmo padrão de `candidato_alvo=None`
  em `geracao.py`) — seed de popularidade é filha de `seed_modelo`,
  DISTINTA e derivada separadamente da seed de `candidato_alvo` (D3):
  os dois sorteios nunca compartilham entropia.

  **`popularidade_alvo` (= `pesos_popularidade[candidato_alvo]`, ou
  `1/n_candidatos` no caminho `None` — valor implícito exato do sorteio
  uniforme) é gravada em `metadados_janela` (`storage.py`) e exposta como
  metadado em `loader.COLUNAS_METADADO_JANELA` e
  `features_agregadas._COLUNAS_METADADO_JANELA_AGREGADA` — NUNCA entra no
  vetor de features do M2** (D5): `montar_vetor_features_agregadas`
  exclui todo nome presente na segunda constante de `colunas_features`,
  mesma lógica que já exclui `contrato_ativado`/`pi`/`delta_t`. Propagada
  via dois dicts novos (`popularidade_alvo_positivas`/`_negativas`,
  chave=`window_id`), parâmetros adicionais de `escrever_run_hdf5` com
  default `None` — decisão de design: NÃO estender as tuplas
  `JanelaPositiva`/`JanelaNegativa` de 4 para 5 elementos, porque múltiplos
  consumidores (`geracao.py`, `storage._linhas_fonte_a/b/c`, testes em
  `test_pipeline_storage.py`/`test_pipeline_loader.py`) desempacotam essas
  tuplas com exatamente 4 elementos, literalmente — estender quebraria
  todos eles.

  **Efeito nos `spawn_keys` de seeds já existentes — mesmo tipo de efeito
  colateral já documentado para `candidato_alvo=None`, só no caminho
  `alpha_popularidade is not None`:** `seed_popularidade` entra na
  sequência de `.spawn()` sobre `seed_modelo` logo depois de
  `seed_candidato_alvo` (se ativo) e antes de `seed_pi_positiva`/
  `seed_fonte_a_negativa`/`seed_pi_negativa`, empurrando essas últimas em
  mais uma posição — muda os valores numéricos dessas seeds, mas só nesse
  caminho novo (sem produção prévia nele). No caminho `None`, nenhum
  spawn novo ocorre — valores preservados, verificado em teste de
  retrocompatibilidade (fixture `metadados_janela.pkl` regenerada só
  com a coluna nova, as outras 6 colunas idênticas, valor a valor
  (`assert_frame_equal`, com a mesma tolerância default documentada no
  V1 abaixo), ao código anterior).

  **`run_id` (`config.py`) não inclui parâmetros populacionais** —
  `alpha_popularidade` não entra no nome do arquivo gerado; uma rodada de
  produção v4 (quando/se decidida) precisa de diretório de saída novo,
  não pode sobrescrever o v3 no mesmo diretório.

  **Achado de implementação, não previsto no plano original — retrocompatibilidade
  de leitura, não só de escrita.** `loader._metadados_com_grupo` lia
  `metadados_janela` direto via `pd.read_hdf`, sem checar a presença da
  coluna nova — arquivos `.h5` reais já em disco (`output/dataset_producao_v3/`,
  gerados ANTES desta tarefa) não têm `popularidade_alvo`, e
  `features_agregadas.montar_vetor_features_agregadas` levantava
  `KeyError` ao tentar selecioná-la via `_COLUNAS_METADADO_JANELA_AGREGADA`
  — pego pela suíte de testes de integração que lê o v3 real
  (`test_pipeline_features_agregadas.py`), não previsto na análise do
  plano (que só considerou escrita nova vs. leitura de HDF5 novos).
  Corrigido em `_metadados_com_grupo`: se `"popularidade_alvo" not in
  md.columns`, preenche com `NaN` — mesmo princípio de ausência=NaN já
  usado em toda a entrada acima, agora também no caminho de LEITURA de
  arquivos antigos, não só de escrita de arquivos novos.

  **Literatura citada para a ordem de grandeza de α (a conferir no texto
  primário — citações não verificadas linha a linha nesta tarefa, três
  papéis distintos, não uma cadeia de adaptação de um autor sobre o
  outro):**
  - Berg (1985, *Public Choice* 47(2):377–387, doi:10.1007/BF00127533):
    urna de Pólya com parâmetro de homogeneidade, que leva a uma família
    Dirichlet — aqui adaptada para escolha única (não ordenada).
  - Stoetzer et al. (2019, *Political Analysis* 27:255–262,
    doi:10.1017/pan.2018.49): regressão Dirichlet para fatias de voto.
  - Laakso & Taagepera (1979, *Comparative Political Studies* 12(1)):
    índice de número efetivo de partidos — usado aqui só para
    INTERPRETAR α, não como fonte do valor de α em si; ENC≈3,2 é cálculo
    próprio (simulação do índice sobre Dirichlet(1,...,1), n=5), não um
    valor reportado por Laakso & Taagepera. Berg (1985) NÃO adapta
    Laakso & Taagepera (1979) — são dois papéis independentes, citados
    aqui por motivos diferentes (Berg para justificar a família
    Dirichlet, Laakso & Taagepera só para dar sentido interpretativo ao
    α escolhido).

  Limitação conhecida: a Dirichlet simétrica impõe covariância rígida
  entre coordenadas (Cov(p_i,p_j)<0 para todo par, magnitude fixada por
  α e n) — não modela popularidade correlacionada por região/bloco
  ideológico; fora de escopo.

  **Registro prévio da expectativa (fixado ANTES de rodar V2, verbatim do
  autor — não editado depois do resultado real):**

  > Simulação analítica aproximada (Fonte C ≈ q+(1−q)·p_alvo, adesão
  > calibrada pelas médias do v3, ruído 0,02), feita antes do v4: AUC só
  > com Fonte C para α=1 ≈ 0,71 (r=0,5), 0,97 (r=1,0), 1,00 (r=1,5).
  > Expectativa: a correção (a) reduz a separabilidade de C3 só em
  > recompensa=0,5; em r≥1,0, C3 continua forte porque o efeito do CSC em
  > Fonte C (~+0,36) supera qualquer heterogeneidade plausível de
  > popularidade. Se isso se confirmar, é um achado sobre a magnitude de
  > λ/recompensa, não um bug, e não justifica alterar α.

  **Critério de confirmação (fixado ANTES de rodar V2 — vale só para a
  AUC negativa vs. TODAS as positivas, ativa+inativa, a comparação que a
  simulação analítica prévia modelou; AUC negativa vs. só
  `positiva_ativa` é reportada separadamente, a título descritivo, SEM
  critério de aprovação/reprovação associado):**

  > AUC(r=0,5) em [0,60; 0,85]; AUC(r=1,0) >= 0,90; AUC(r=1,5) >= 0,95
  > (n=200/classe, erro padrão ~0,03).

  **Resultados reais de V1 e V2 (rodados em diretórios temporários fora
  do repositório, não commitados):**

  **V1 (não-regressão, combinação π=0,5/recompensa=1,0/ρ=0,5/seed=1/
  Δt=0,0, arquivo completo, 1000 janelas/classe) — PASSOU.** As 6
  tabelas (`fonte_a`, `fonte_b`, `fonte_c_secao`, `fonte_c_municipio`,
  `fonte_c_estado`, e as colunas antigas de `metadados_janela`) geradas
  pelo código novo com `alpha_popularidade=None` são idênticas, valor a
  valor, ao arquivo real em `output/dataset_producao_v3/`. Comparação
  via `pd.testing.assert_frame_equal(df_novo, df_real, check_like=False)`
  — `check_exact` NÃO foi passado explicitamente no script de scratch,
  então usa o default do pandas instalado (2.3.3): `check_exact=False`
  para colunas float (`rtol=1e-5`, `atol=1e-8`), exceto colunas de
  dtype inteiro, que usam comparação exata automaticamente desde pandas
  2.2.0. `popularidade_alvo` (coluna nova) é constante em `1/5=0,2` em
  toda linha, como esperado no caminho retrocompatível.

  **V2 (medição-piloto, π=0,5/Δt=0,0/ρ=0,5/seed=1, 200 janelas/classe,
  3 níveis de recompensa, `alpha_popularidade ∈ {None, 1.0}`):**

  | recompensa | α | taxa_ativação | positiva_inativa | AUC(neg vs todas) | AUC(neg vs ativa) |
  |---|---|---|---|---|---|
  | 0,5 | None | 11,5% | 177/200 | 0,9987 | 1,0000 |
  | 1,0 | None | 100% | 0/200 | 1,0000 | 1,0000 |
  | 1,5 | None | 100% | 0/200 | 1,0000 | 1,0000 |
  | 0,5 | 1,0 | **36,5%** | 127/200 | **0,7033** | 0,8716 |
  | 1,0 | 1,0 | 100% | 0/200 | **0,9619** | 0,9619 |
  | 1,5 | 1,0 | 100% | 0/200 | **0,9929** | 0,9929 |

  **Escopo e limitações do V2:** uma única configuração (π=0,5, Δt=0,0,
  ρ=0,5), uma seed, n=200 janelas/classe, e apenas a AUC de Fonte C
  (`fonte_c_media`) — não substitui o M1/M2 completo sobre o v4.

  **Critério de confirmação (negativa vs. todas as positivas) —
  CONFIRMADO nos 3 níveis:** AUC(r=0,5)=0,7033 ∈ [0,60;0,85] ✓;
  AUC(r=1,0)=0,9619 ≥ 0,90 ✓; AUC(r=1,5)=0,9929 ≥ 0,95 ✓. Bate também
  com a ordem de grandeza do registro prévio (simulação analítica
  prévia: 0,71/0,97/1,00) — diferenças de poucos pontos percentuais,
  consistentes com `n=200/classe` e o erro padrão ~0,03 já antecipado.

  **Previsão secundária (fixada na etapa de planejamento, antes de
  rodar V2, e transcrita aqui):** "Ativação em r=0,5 sobe de ~10% (v3)
  para ~30–38% (A≈0,216: ativa se p_alvo ≥ ~0,235, P=0,765^4≈34% para
  Beta(1,4)); em r=1,0 e r=1,5 permanece ~100% (fração mínima ≈ 0,55 >
  0,40 mesmo com p_alvo=0); positiva_inativa concentrada em r=0,5.
  positiva_inativa em r=1,0 seria achado inesperado."

  **Previsão secundária (taxa de ativação) — resultado.** Medido:
  11,5%→36,5% em recompensa=0,5, consistente com a previsão (n=200 ⇒
  erro padrão da taxa de ativação ≈ 3,4 pontos percentuais). Em
  recompensa=1,0 e 1,5, ativação permaneceu 100% nos dois caminhos
  (`None` e α=1), e `positiva_inativa=0` em ambos — **não** ocorreu o
  achado que seria inesperado (`positiva_inativa` aparecer fora de
  recompensa=0,5). `positiva_inativa` ficou concentrada inteiramente em
  recompensa=0,5 (177/200 em `None`, 127/200 em α=1), como previsto.

  **Leitura conjunta:** a correção (a) reduz a separabilidade de C3 de
  forma grande em recompensa=0,5 (AUC negativa-vs-todas de 0,9987 para
  0,7033) e de forma pequena, mas mensurável, em r≥1,0 (1,0000→0,9619
  em r=1,0; 1,0000→0,9929 em r=1,5). Em r≥1,0, C3 continua alta
  (0,96–0,99): isso é compatível com o registro prévio ("continua
  forte") e implica pouco espaço para C7 superar C3 nesses níveis — a
  examinar no M2 completo do v4, sem ajustar α ou K por causa disso.

  Mecanismo implementado e testado (T1-T10, ver
  `tests/test_layer1_abm.py`/`test_pipeline_config.py`/
  `test_pipeline_geracao.py`) — **status: mecanismo aceito por um dos
  orientadores, condicionado a fundamentação na literatura; sem
  consenso formal dos dois** (mesma linguagem de pendência já usada
  para `tau_kendall`/π/`K_RESULTADO_ALVO`
  neste arquivo).

- **Superposição de tráfego de fundo na classe positiva (confundidor
  (b), v4) — mecanismo implementado, V1 passou, condicionado a V2/V3;
  decisão do autor, sem consenso formal com os orientadores.** Endereça
  o item 3(b) da lista `[SÓ ORIENTADOR]` de
  `docs/pendencias_fechadas_dia9_semana9-10.md`: a classe negativa
  recebe tráfego de fundo Poisson (Fonte A/B) e a positiva não — Fonte A
  da positiva era só o desembolso do CSC
  (`ElectionModel.fonte_a_eventos_fronteira`), Fonte B só a cópula
  (`layer2_copula.gerar_fonte_b`). Em janelas `positiva_inativa`
  (`contrato_ativado=False`), Fonte A/B ficavam 100% vazias por
  construção — confirmado nos HDF5 do V2 do confundidor (a) e já
  registrado acima ("Peculiaridade — positiva_inativa e ausência total
  em Fonte A/B") — um separador determinístico de classe, sem relação
  com o sinal adversarial; `m2_xgboost.py` documentava essa ausência
  como "estrutural, não vazamento", leitura que deixa de valer quando a
  positiva passa a ter tráfego de fundo também.

  **Mecanismo (D1-D6, decisões fechadas com o usuário, não reabertas):**
  a classe positiva passa a receber o MESMO tráfego de fundo que a
  negativa (mesmas funções `gerar_fonte_a_normal`/`gerar_fonte_b_normal`,
  não reimplementadas; mesmos `taxa_fonte_a`/`volume_medio_fonte_a`/
  `taxa_fonte_b` do `ParametrosStubGeracao`; mesma
  `geracao._janela_trafego_fundo(delta_t)`; mesmo `modelo.pi` aplicado
  ao fundo de A), em TODAS as janelas (ativas e inativas), atrás da
  flag `ParametrosPopulacionaisStub.superpor_trafego_fundo_positiva:
  bool = False` — default retrocompatível estrito (reproduz o v3 sem
  nenhuma seed nova derivada). A fusão em si fica num módulo novo e
  puro, `src/generator/adversarial_mode/fusao_trafego_fundo.py`
  (`fundir_fonte_a`/`fundir_fonte_b`, sem RNG/IO/conhecimento de
  `ElectionModel`), chamado só em `src/pipeline/geracao.py` — D5:
  `gerar_cenario_adversarial` (`adversarial_mode/cenario.py`) permanece
  INTOCADA e pura, `CenarioAdversarial` é substituída via
  `dataclasses.replace` (é `@dataclass(frozen=True)`), não mutada —
  isso preserva todos os testes já existentes sobre
  `gerar_cenario_adversarial` isolada (ex.
  `test_adversarial_mode.py::test_contrato_nao_ativa_fonte_b_vazia_e_copula_nao_chamada`,
  que chama a função direto, sem passar por `geracao.py`).

  **Fórmula de fusão de Fonte A** (`fundir_fonte_a`) — união externa por
  `timestep`: `n_eventos`/`volume` somam; `timestamp_medio` combinado é
  a média ponderada por `n_eventos`; `dispersao_timestamp` combinada
  usa a lei da variância total SOBRE AS VARIÂNCIAS (cada desvio-padrão
  elevado ao quadrado antes de entrar na fórmula — `dispersao_timestamp`
  é um desvio-padrão, não uma variância —, raiz quadrada no resultado
  final). Propriedade verificada em teste
  (`tests/test_fusao_trafego_fundo.py`, `rtol=1e-9`, não comparação
  bit-a-bit): o resultado é NUMERICAMENTE IDÊNTICO (até arredondamento
  de ponto flutuante — a média ponderada e a variância combinada podem
  divergir do recálculo em até 1 ULP pela ordem diferente de operações
  em float64) a recalcular média/desvio-padrão a partir dos timestamps
  brutos dos dois grupos concatenados — não uma aproximação algébrica,
  só não é garantia de identidade bit-a-bit. `timestep`/`n_eventos`
  permanecem `int64` no resultado (dtypes reforçados explicitamente, não
  deixados para inferência do pandas — concatenar com uma tabela vazia
  promoveria para `float`/`object` sem esse reforço). `fundir_fonte_b` é
  concatenação simples de timestamps, sem ordenar (nenhum consumidor a
  jusante depende de ordem). Identidade testada nas duas: fundo
  vazio+csc==csc, csc vazio+fundo==fundo, exatamente.

  **Seeds novas (D4), só com a flag ligada, derivadas DEPOIS de
  `seed_pi_positiva`:** `seed_fundo_a_positiva`,
  `seed_pi_fundo_a_positiva` (independente de `seed_pi_positiva`, que já
  mascara o desembolso do CSC) e `seed_fundo_b_positiva` — nunca reusam
  `seed_fonte_b` (cópula) nem `seed_pi_positiva`. Com a flag desligada,
  nenhuma seed nova é derivada e `spawn_key` de todas as seeds já
  existentes permanece idêntico — EXCETO uma ressalva encontrada durante
  a implementação (não prevista no plano original): mesmo com a flag
  ligada e `taxa_fonte_a=taxa_fonte_b=0.0` (fundo sempre vazio por
  `rng.poisson(0)==0`), os `.spawn()` das 3 seeds novas ainda ocorrem
  (são derivadas antes de saber que o fundo vai ficar vazio) — isso muda
  o estado interno do `SeedSequence` de `seed_modelo`
  (`n_children_spawned`), que aparece no `repr()` gravado em
  `metadados_janela.seed_modelo`. Mesmo efeito colateral já documentado
  para `candidato_alvo=None`/`alpha_popularidade` ("Efeito colateral no
  spawn_key", acima) — não é uma regressão desta mudança, é o mesmo
  padrão já aceito no projeto; os testes T2/T3 comparam todas as
  colunas de DADO (fonte_a/b/c, `contrato_ativado`, `popularidade_alvo`)
  mas excluem `seed_modelo`/`seed_fonte_b` dessa comparação específica,
  com a ressalva documentada no próprio teste.

  **D2 — onde vive a flag:** `ParametrosPopulacionaisStub`, não
  `ParametrosStubGeracao` (que é "sem default, obrigatório" por
  convenção — não combina com uma flag booleana default-`False`).
  **Precisão de redação:** esta flag vive nesta dataclass por
  PRECEDÊNCIA estrutural de `alpha_popularidade` (mesmo padrão de
  campo/default retrocompatível) — não porque seja, em si, um eixo
  populacional (não descreve nada sobre a população de agentes) nem um
  eixo do design fatorial (não é π/g/Δt/λ/ρ/β). É uma opção de
  COMPOSIÇÃO do gerador (liga/desliga um mecanismo estrutural do
  pipeline) que por acidente de precedente mora na mesma dataclass que
  os parâmetros populacionais reais — distinção registrada aqui para
  não confundir leitura futura.

  **Correções de texto (não lógica) em `features_agregadas.py`:**
  `ambas_vazias = fonte_a_vazia & fonte_b_vazia` (docstring do módulo e
  de `montar_vetor_features_agregadas`) não descreve mais
  "identifica `positiva_inativa` por construção" sem qualificação — a
  afirmação só vale com a flag desligada (default, comportamento do
  v3); com a flag ligada, `positiva_inativa` pode ter `ambas_vazias
  =False` também, vindo do tráfego de fundo. Nenhuma mudança de lógica:
  `ambas_vazias` já só existia em `"metadados"`, nunca em `"features"`
  — sem vazamento para o M2 em nenhum dos dois casos.

  **Achados de busca exaustiva (agent Explore) que NÃO quebram** (ponto
  (c) da tarefa — "A/B vazia ⇒ classe/ativação"): `m2_xgboost.py`
  (docstrings/decisão 1, categorização "flag de vazio = estrutural") e
  `scripts/rodar_m2_grid_completo.py` (mesma categorização) — scripts de
  produção já executados sobre o v3, não rerodados por esta tarefa, só
  texto desatualizado quando/se M2 rodar de novo sobre um v4 com a flag
  ligada; `tests/test_pipeline_features_agregadas.py::test_integracao_leve_com_arquivo_real_recompensa_0_5`
  (assert `fonte_a_vazia.all()` para `positiva_inativa`) — roda sobre o
  arquivo REAL do v3 em disco, nunca regenerado por esta tarefa, flag
  default-off; `tests/test_adversarial_mode.py::test_contrato_nao_ativa_fonte_b_vazia_e_copula_nao_chamada`
  — chama `gerar_cenario_adversarial` direto, função que D5 mantém pura
  e sem a flag. `loader._derivar_grupo` já deriva `grupo` via
  `contrato_ativado`, nunca via "A/B vazia" — seguro sem alteração.
  Relatórios/notebooks de EDA (`docs/consolidacao_dia8_semana9-10.md`,
  `scripts/eda/*.py`, 2 notebooks) ficam com narrativa/saída descritiva
  desatualizada — fora do escopo desta tarefa (não tocar `docs/`),
  revisão fica para quando o v4 completo for gerado/re-executado.

  **Limitações:** fundo Poisson homogêneo independente, sem picos/
  ciclos nem correlação com o CSC (mesma suposição v0 já usada para a
  classe negativa); razão sinal/fundo imposta pelos placeholders
  `taxa_fonte_a`/`volume_medio_fonte_a`/`taxa_fonte_b` (inalterados no
  grid principal, D3) — questão em aberto para o orientador, não
  ajustada para tornar as classes menos separáveis (seria ajuste de
  parâmetro orientado ao resultado). Caminho técnico para explorar
  multiplicadores grandes do fundo (V3, abaixo) sem estourar
  armazenamento: agregar Fonte B por timestep reaproveitando
  `contagem_por_timestep` (já existe em `normal_mode/trafego.py`, usado
  por `binning.py`) em vez de manter uma linha por evento — trabalho
  pós-gate, não implementado aqui. Lastro da suposição de que π se
  aplica ao fundo da positiva do mesmo jeito que já se aplica ao fundo
  da negativa: documentação oficial da Aztec Network (já citada nas
  entradas de π acima) — a conferir no texto primário, não reverificada
  nesta tarefa.

  **Registro prévio da expectativa, critério de confirmação e previsão
  secundária (fixados ANTES de rodar V2, verbatim do autor — não
  editados depois do resultado real):**

  > Derivado da caracterização somente-leitura do v3 (π=0,5, ρ=0,5,
  > β=1, seed=1; medianas por janela): CSC ativo gera ΣeventosA=138 (59
  > em r=0,5) e ~275 eventos de B (118 em r=0,5); o fundo da negativa
  > gera ΣeventosA=12 e 24 de B (Δt=0 e 24) ou 1 e 2 (Δt=2). Logo a
  > superposição soma ≤~9% (Δt=24) e <1% (Δt=2) ao sinal das janelas
  > ativas.
  > E1 (inativas): flag off, AUC(neg vs inativa; só A/B) ≥ 0,95
  > (esperado ≈1,00 em Δt∈{0,24} e ≈0,975 em Δt=2, onde ~5% das
  > negativas têm A e B ambas vazias). Flag on: AUC ∈ [0,45; 0,55]. Só
  > células com n_inativa≥100.
  > E2 (ativas): flag on, AUC(neg vs ativa; só A/B) ≥ 0,99 em toda
  > célula com n_ativa≥50.
  > E3 (global): flag on, r=1,0: AUC(neg vs todas) ≥ 0,99; r=0,5: AUC
  > dentro de ±0,03 de 0,5+f_ativa/2 (f_ativa medido no arquivo). Flag
  > off: AUC global ≥ 0,97.
  > E4 (paridade): flag on, janelas inativas vs negativas: KS (discreto,
  > conservador) com p>0,01 e medianas de ΣeventosA e de B iguais, nas
  > células com n_inativa≥100.
  > E5 (V3, aproximação normal AUC≈Φ(d/(s√2)) com d_A=138, s_A=√(12m);
  > d_B=275, s_B=√(24m)): AUC de ΣeventosA ≈ 1,00 (m=1, 10), ≈0,998
  > (m=100), ≈0,81 (m=1000), ≈0,61 (m=10000); AUC do nº de eventos de B
  > ≈ 1,00 (m=1, 10, 100), ≈0,90 (m=1000), ≈0,66 (m=10000). Tolerância
  > ±0,08 onde a previsão é <0,97 e ≥0,97 onde é ≥0,99 (n=100
  > janelas/classe). Desvio maior é para investigar, não para ajustar.
  > Critério de confirmação: E1–E4 todos satisfeitos (E5 é descritivo,
  > com a tolerância acima). Falha de qualquer um é para investigar e
  > reportar, NÃO para ajustar parâmetros.
  > Previsão secundária (fixada antes do V2): em r≥1,0 o AUC só-A/B
  > permanece ≈1,0 com o fundo no placeholder, então a correção (b) NÃO
  > devolve espaço para C7>max(C1,C2,C3) nessas células; isso é
  > esperado e será reportado como achado. A separabilidade só-contagem
  > só se aproxima de 0,6–0,8 com m≈10³–10⁴ (V3), fora do alcance do
  > grid atual por custo de armazenamento (B é uma linha por evento); a
  > decisão sobre a escala fica para o orientador.

  **V1 — PASSOU.** Flag off, config exata do v3 (`alpha_popularidade=None`,
  `candidato_alvo=None`): as 6 tabelas (colunas antigas de
  `metadados_janela` incluídas) são idênticas, valor a valor
  (`assert_frame_equal`), ao arquivo real do v3.

  **V2 — resultado real (π=0,5, ρ=0,5, β=1, seed=1, g=pool,
  α_popularidade=1,0, 1000 janelas/classe, 12 células):**

  | Δt | r | flag | n_ativa | n_inativa | AUC(neg vs todas) | AUC(neg vs ativa) | AUC(neg vs inativa) | KS p (inativa×negativa) |
  |---|---|---|---|---|---|---|---|---|
  | 0 | 0,5 | off | 339 | 661 | 0,3390 | 1,0000 | **0,0000** | 0,0000 |
  | 0 | 0,5 | on | 339 | 661 | 0,6615 | 1,0000 | **0,4880** | 0,9385 |
  | 0 | 1,0 | off | 1000 | 0 | 1,0000 | 1,0000 | NaN | NaN |
  | 0 | 1,0 | on | 1000 | 0 | 1,0000 | 1,0000 | NaN | NaN |
  | 2 | 0,5 | off | 339 | 661 | 0,3542 | 1,0000 | **0,0230** | ≈0 |
  | 2 | 0,5 | on | 339 | 661 | 0,6700 | 1,0000 | **0,5007** | 0,9323 |
  | 2 | 1,0 | off | 1000 | 0 | 1,0000 | 1,0000 | NaN | NaN |
  | 2 | 1,0 | on | 1000 | 0 | 1,0000 | 1,0000 | NaN | NaN |
  | 24 | 0,5 | off | 339 | 661 | 0,3390 | 1,0000 | **0,0000** | 0,0000 |
  | 24 | 0,5 | on | 339 | 661 | 0,6615 | 1,0000 | **0,4880** | 0,9385 |
  | 24 | 1,0 | off | 1000 | 0 | 1,0000 | 1,0000 | NaN | NaN |
  | 24 | 1,0 | on | 1000 | 0 | 1,0000 | 1,0000 | NaN | NaN |

  **Tempo por janela — overhead real medido, não desprezível.** Tempo
  por janela nas 12 células: 0,029–0,043s. Comparando cada par
  (mesmo Δt/recompensa, flag off vs. on): overhead de **+4,1% a
  +19,0% (média +11,5%)** — correção de uma formulação anterior desta
  entrada ("sem diferença relevante"), que subestimava o custo real do
  tráfego de fundo extra.

  **Duas medições de tempo de geração do v4 completo, cada uma com sua
  base e configuração — não um número único, para não confundir
  contextos de medição diferentes:**

  1. **Projeção a partir de `scripts/benchmark_geracao.py`** (medição
     SERIAL, um único processo, sem `orquestrar_paralelo` — confirmado
     lendo o script: chama `gerar_cenario_adversarial`/
     `gerar_cenario_normal` direto em loop, nenhum `Parallel`/`joblib`):
     `N_RUNS_GRID_PRINCIPAL=1620` × `N_JANELAS_POR_CLASSE_PADRAO=1000`
     × 2 classes, à taxa medida no V2 (média 0,0318s/janela sem a flag,
     0,0355s/janela com a flag) → **≈28,9h sem a flag, ≈32,3h com a
     flag** (projeção serial).
  2. **Medição real do v3 em produção** (via `gerar_dataset_producao_v3.py`,
     que usa `orquestrar_paralelo` — `n_jobs` default
     `max(1, cpu_count()-1)`, não passado explicitamente no script):
     **~1h de parede para as 90 combinações `delta_t=0.0`, ~40s/arquivo**
     — fonte: não localizada uma medição explícita desse tempo total no
     CLAUDE.md nem em log persistido; valor conforme informado pelo
     autor, não reverificado por este agente. Projeção para o v4
     completo (675 arquivos, mesma ordem de grandeza por arquivo):
     **≈7,5h sem a flag; com o overhead medido (+4,1% a +19,0%) ≈7,8h a
     ≈8,9h (ponto central +11,5% ≈8,4h) com a flag.**

  **Hipótese para a diferença ~4× entre as duas medições (28,9h serial
  vs. ~7,5h paralelo) — plausível e consistente com o código, NÃO
  confirmada quanto ao hardware exato:** `benchmark_geracao.py` roda em
  1 processo; `gerar_dataset_producao_v3.py` roda via
  `orquestrar_paralelo`/`joblib`/`loky`, `n_jobs` default. Se a máquina
  que gerou o v3 tivesse 4 núcleos (ex. i3-8100T, hipótese do autor),
  `n_jobs=3` (`cpu_count()-1`) explicaria boa parte do fator: 28,9h/3
  ≈ 9,6h, próximo da ordem de grandeza da medição real (~7,5h) — a
  diferença residual é esperada, já que os parâmetros de teste do
  benchmark (`n_agentes=100`, `recompensa=10.0` fixo) diferem dos
  parâmetros reais do grid v3 (`n_agentes=500`, recompensa/π/ρ
  variando). **Não confirmado: o número exato de núcleos da máquina que
  gerou o v3** — não é um fato recuperável do código-fonte, só do
  hardware usado naquela sessão; registrado aqui como hipótese razoável,
  não como medição verificada.

  **Procedimento/classificador usado — item exigido explicitamente,
  para comparar com o V2 do confundidor (a):** idêntico ao V2 do (a) —
  `sklearn.metrics.roc_auc_score` sobre um ÚNICO score/feature
  univariado, SEM classificador (nenhum XGBoost/M1/M2), SEM split
  treino/teste (`calcular_split` não é lido, o arquivo completo entra
  direto na métrica). V2(a) usava `fonte_c_media` (Fonte C); V2(b) usa
  `ΣeventosA + nº eventos B` (Fonte A+B). **Nenhuma divergência de
  procedimento entre os dois** — mesmo padrão de AUC univariada direta,
  só a feature de entrada muda (consistente com o escopo de cada
  confundidor). O pipeline M2 completo (XGBoost, split) é tratado
  separadamente, ver V2b pós-hoc abaixo.

  **Avaliação contra o critério de confirmação (E1-E4; reportado, NÃO
  ajustado — nenhum parâmetro de `src/` foi alterado por causa destes
  números):**

  - **E2 CONFIRMADO**: AUC(neg vs ativa; flag on) = 1,0000 em toda célula
    com n_ativa≥50 (previsto ≥0,99).
  - **E4 CONFIRMADO**: flag on, nas 3 células com n_inativa≥100 (661 em
    cada), KS p=0,9323–0,9385 (>0,01) e medianas de ΣeventosA/nº eventos
    B idênticas entre inativa e negativa (12=12/24=24 em Δt∈{0,24};
    1=1/2=2 em Δt=2) — paridade completa confirmada.
  - **E1-ligada CONFIRMADO**: AUC(neg vs inativa; flag on) =
    0,4880/0,5007/0,4880 ∈ [0,45;0,55] — bate com a previsão.
  - **E1-desligada FALHOU, literalmente, como medido no V2 original
    (score = ΣeventosA + nº eventos B, sem inversão de sinal):**
    AUC(neg vs inativa; flag off) = **0,0000/0,0230/0,0000** — previsto
    ≥0,95 (esperado ≈1,00 em Δt∈{0,24}, ≈0,975 em Δt=2). FALHA real,
    registrada sem ajuste de parâmetro.
  - **E3-desligada (r=0,5) FALHOU, literalmente:** AUC(neg vs todas;
    flag off, r=0,5) = **0,339/0,354/0,339** — previsto ≥0,97 ("flag
    off: AUC global ≥ 0,97"). FALHA real, registrada sem ajuste.
  - **E3-ligada e E3-desligada (r=1,0) CONFIRMADOS**: flag on, r=1,0 →
    AUC(neg vs todas)=1,0000 em todo Δt (previsto ≥0,99); r=0,5 flag on
    → AUC=0,6615–0,6700, dentro de ±0,03 de 0,5+f_ativa/2=0,6695
    (f_ativa=0,339 medido); flag off, r=1,0 → AUC=1,0000 (≥0,97,
    confirmado).

  **Nota rotulada "PÓS-HOC" (análise feita DEPOIS de ver o resultado,
  não parte do registro prévio — o bloco "Registro prévio..." acima
  permanece intocado, verbatim, sem nenhuma edição) — causa raiz de
  E1-desligada e E3-desligada(r=0,5):** o score univariado usado
  (`ΣeventosA + nº eventos B`) é MONÓTONO — um único sentido, "score
  alto ⇒ rótulo 1" — mas o registro prévio não fixou explicitamente a
  convenção de sinal esperada. Com a flag desligada, `positiva_ativa`
  tem MAIS eventos que `negativa` (score alto ⇒ positiva, convenção
  correta), enquanto `positiva_inativa` tem MENOS eventos que
  `negativa` (score BAIXO ⇒ positiva — convenção oposta). Um score
  monótono não pode capturar os dois padrões simultaneamente: ele
  acerta `positiva_ativa` (AUC=1,0000, correto) e erra sistematicamente
  `positiva_inativa` (AUC→0, invertido) — e, ao juntar os dois
  subgrupos em "todas as positivas" (E3), o resultado fica no meio
  (0,339-0,354), porque os dois efeitos se cancelam parcialmente. **Não
  é "célula combinando níveis de recompensa"** (formulação anterior,
  incorreta, já substituída aqui) — é a MESMA causa em E1 e E3: um
  único score monótono não separa "ativas com mais eventos" e "inativas
  com menos eventos" ao mesmo tempo, com o mesmo sinal.

  **Verificação pós-hoc, com o sinal do score invertido (score =
  -(ΣeventosA + nº eventos B)), rodada sobre os MESMOS HDF5 já gerados
  (sem regenerar nada):** AUC(neg vs inativa; flag off, sinal invertido)
  = **1,0000/0,9770/1,0000** (Δt=0/2/24) — bate com o que o registro
  prévio esperava (≈1,00 em Δt∈{0,24}, ≈0,975 em Δt=2 — 0,9770 medido
  está a 0,002 do previsto). Isso confirma a causa: a previsão de E1
  estava correta em MAGNITUDE, só a convenção de sinal do score não
  havia sido fixada antecipadamente. `positiva_inativa` com flag off
  continua sendo uma propriedade real e já documentada do gerador
  ("Peculiaridade — positiva_inativa e ausência total em Fonte A/B") —
  perfeitamente separável da negativa, só que por ter MENOS eventos,
  não mais. Com a flag ligada, essa separabilidade (em qualquer sinal)
  cai para o acaso (AUC≈0,49-0,50/0,51), confirmando que o mecanismo do
  confundidor (b) funciona como pretendido — a falha estava na
  convenção de sinal não fixada no registro prévio, não no mecanismo.

  **Leitura conjunta:** apesar de E1-desligada e E3-desligada(r=0,5)
  terem FALHADO literalmente contra o critério fixado (causa: convenção
  de sinal não especificada no registro prévio, não um erro do
  mecanismo — ver nota pós-hoc acima, confirmada pela verificação com
  sinal invertido), o mecanismo do confundidor (b) em si funciona como
  pretendido: com a flag ligada, a separabilidade trivial de
  `positiva_inativa` (antes perfeita, numa direção ou outra) cai para
  praticamente acaso (AUC≈0,49-0,51) nas 3 células testadas, com
  paridade estatística completa confirmada contra a classe negativa
  (E4). Em r≥1,0 (sem `positiva_inativa` nessas células, `f_ativa=1,0`),
  a separabilidade via A+B continua perfeita com ou sem a flag — AUC=
  1,0000 em toda combinação — confirmando a previsão secundária do
  registro prévio: a correção (b) não devolve espaço para
  C7>max(C1,C2,C3) nessas células, resultado esperado e não um problema
  do mecanismo.

  **V2b — NÃO PRÉ-REGISTRADO, pós-hoc: pipeline M2 completo (XGBoost
  sobre features A+B — bloco A, bloco B, bloco de coordenação, SEM
  Fonte C —, partição `calcular_split` via `metadados["split"]`,
  `train`/`val`/`test` 70/15/15) nos arquivos r=0,5 já gerados pelo V2
  (3 Δt × flag off/on), reusando `montar_vetor_features_agregadas`
  (`features_agregadas.py`) sem reescrever nenhuma lógica de extração.
  Diferença de procedimento em relação ao V2 original: AQUI há
  classificador real (`XGBClassifier`, hiperparâmetros default, early
  stopping em `val`) e split treino/teste — resolve o problema de
  convenção de sinal do score univariado (um classificador aprende a
  direção certa para cada subgrupo, não fica preso a um único sentido
  monótono).**

  Previsões fixadas ANTES de rodar este script (novas, pós-hoc — não
  são o registro prévio original do confundidor (b), que trata só do
  score univariado sem classificador):
  > desligada: AUC(neg vs inativa) ≥ 0,97 e AUC global ≥ 0,97.
  > ligada: AUC(neg vs inativa) ∈ [0,43; 0,57] e AUC global ≈ 0,67 ± 0,05.

  | Δt | flag | n_train/val/test | AUC global (test) | AUC(neg vs inativa, test) |
  |---|---|---|---|---|
  | 0 | off | 1400/300/300 | 1,0000 | 1,0000 |
  | 0 | on | 1400/300/300 | 0,6788 | 0,4981 |
  | 2 | off | 1400/300/300 | 0,9829 | 0,9733 |
  | 2 | on | 1400/300/300 | 0,6614 | 0,4710 |
  | 24 | off | 1400/300/300 | 1,0000 | 1,0000 |
  | 24 | on | 1400/300/300 | 0,6856 | 0,5088 |

  **Todas as 6 previsões pós-hoc CONFIRMADAS**: desligada bate ≥0,97 em
  AUC global E AUC(neg vs inativa) nos 3 Δt; ligada bate ≈0,67±0,05 em
  AUC global e dentro de [0,43;0,57] em AUC(neg vs inativa) nos 3 Δt.
  Confirma, com um classificador real (não um score univariado fixo),
  que: (1) sem a flag, `positiva_inativa` é perfeitamente detectável
  (o classificador aprende a direção certa, ao contrário do score
  monótono do V2 original); (2) com a flag, a detecção cai para a
  faixa ≈0,67 global/≈0,50 inativa — consistente com o que o score
  univariado medido com sinal correto (verificação pós-hoc acima)
  também indicava. Não substitui M1/M2 completo sobre um v4 inteiro
  (continua fora do escopo desta tarefa) — é um ponto de verificação
  pontual sobre os mesmos 6 arquivos do V2(r=0,5), não pré-registrado.

  **V3 — resultado real (Δt=24, r=1,0, π=0,5, ρ=0,5, β=1, seed=1,
  g=pool, α_popularidade=1,0, flag on, 100 janelas/classe;
  `volume_medio_fonte_a` inalterado, só `taxa_fonte_a`/`taxa_fonte_b`
  multiplicadas por m):**

  | m | tamanho (MB) | mediana ΣeventosA ativa/negativa | mediana nB ativa/negativa | AUC ΣeventosA | AUC nEventosB | AUC max evts/timestep A |
  |---|---|---|---|---|---|---|
  | 1 | 2,0 | 149 / 12 | 299 / 25 | 1,0000 | 1,0000 | 1,0000 |
  | 10 | 4,0 | 255,5 / 121 | 515,5 / 243 | 1,0000 | 1,0000 | 1,0000 |
  | 100 | 21,6 | 1337 / 1204 | 2673 / 2413,5 | 0,9975 | 1,0000 | 0,9990 |
  | 1000 | 195,8 | 12164 / 12012,5 | 24267 / 24043,5 | 0,8575 | 0,8771 | 0,7816 |

  **PAROU em m=10000, conforme a condição de parada do plano — risco
  real de OOM, não hipotético.** No momento em que o processo de
  m=10000 foi interrompido, o sistema tinha apenas 1,4 GB livres de
  15,81 GB totais, e o processo já consumia ~2,7 GB (`WorkingSet`
  reportado negativo pelo PowerShell — overflow de inteiro de 32 bits
  na leitura da API, consistente com o valor real estar acima de
  2^31 bytes). Extrapolando o crescimento observado (2,0→3,95→21,6→
  195,8 MB, m=1→10→100→1000 — mais que linear, já que Fonte B é uma
  linha por evento e o nº de eventos escala com `taxa*m`), m=10000
  produziria um arquivo de ordem de 1,5–2 GB, e o pico de memória do
  processo Python durante a geração/gravação seria proporcionalmente
  maior — processo interrompido (`Stop-Process`) antes de completar,
  arquivo parcial (400 KB, gravação incompleta) removido do disco de
  scratch. Nenhuma otimização de armazenamento foi tentada (fora do
  escopo desta tarefa, conforme instruído).

  **Registrado explicitamente como LIMITE CONHECIDO, não resolvido:**
  V3 NÃO rodou m=10000 por risco real de falta de memória (1,4 GB
  livres no momento da interrupção) — não foi uma escolha de
  conveniência, foi uma parada de segurança diante de um risco real de
  OOM na máquina usada para esta verificação. O ponto E5 em m=10000
  (onde a previsão caía mais, ≈0,61/0,66) permanece sem dado real até
  que a questão de escala (agregar Fonte B por timestep, caminho
  técnico já citado acima, ou rodar em máquina com mais memória
  disponível) seja resolvida — fica registrado como lacuna conhecida
  do diagnóstico V3, não como um desvio a investigar.

  **E5 (descritivo) CONFIRMADO nos 4 níveis disponíveis** — comparação
  com a aproximação normal `AUC≈Φ(d/(s√2))`, `d_A=138, s_A=√(12m)`,
  `d_B=275, s_B=√(24m)`:

  | m | AUC ΣeventosA prevista | medida | AUC nEventosB prevista | medida |
  |---|---|---|---|---|
  | 1 | ≈1,00 | 1,0000 | ≈1,00 | 1,0000 |
  | 10 | ≈1,00 | 1,0000 | ≈1,00 | 1,0000 |
  | 100 | ≈0,998 | 0,9975 | ≈1,00 | 1,0000 |
  | 1000 | ≈0,81 | 0,8575 | ≈0,90 | 0,8771 |

  Todos os 4 pontos caem dentro da tolerância ±0,08 (onde a previsão é
  <0,97) fixada no registro prévio — a aproximação normal usada para
  derivar E5 descreveu bem o comportamento real nos níveis testados.
  m=10000 (onde a previsão caía mais, ≈0,61/0,66) não pôde ser
  confirmado — pendência genuína, não um desvio a investigar, só dado
  faltante por limite de memória da máquina usada nesta verificação.

  **Leitura conjunta de V3:** confirma a previsão secundária do
  registro prévio — a separabilidade só-contagem cai de forma suave e
  previsível conforme m aumenta, mas só se aproxima da faixa 0,6-0,8
  em m≈1000, não antes; m≈10³-10⁴ (a faixa onde a separabilidade ficaria
  próxima do acaso) está fora do alcance do grid de produção atual tanto
  por custo de armazenamento (confirmado empiricamente aqui: Fonte B
  crescendo mais que linear com m) quanto, agora confirmado também, por
  risco de memória na geração em si — a decisão sobre se/como explorar
  essa escala (via agregação de Fonte B por timestep, caminho técnico já
  registrado acima, ou outra abordagem) fica para o orientador.

- **Grid do v4 com 5 seeds (hoje 2) — preparação de configuração,
  nenhum dataset gerado nesta tarefa.** Endereça o item "2 seeds em vez
  de 5" já registrado como pendência em aberto (entrada "Bug corrigido
  (2026-09-17)" e síntese de M2, acima). `SEEDS_PRODUCAO_V4: list[int] =
  [1, 2, 3, 4, 5]` (`src/pipeline/config.py`, ao lado de
  `ALPHA_POPULARIDADE_V4`) é a fonte única de verdade para um futuro
  script `gerar_dataset_producao_v4.py` referenciar — retomada do valor
  original do PLANO (5 seeds), não uma nova decisão de design (os
  próprios comentários de `scripts/benchmark_geracao.py`/
  `benchmark_m3_custo.py` já citavam "5(seeds)" na contagem teórica do
  grid, mesmo nunca tendo sido usado na geração real). Nenhuma mudança em
  `GradeFatorial`/`expandir_grade`/`run_id`/`derivar_seeds` — já genéricos
  sobre o tamanho de `seeds`.

  **As seeds DE TOPO 1 e 2 são os mesmos valores inteiros do v3, mas uma
  eventual geração v4 NÃO reproduz o v3 arquivo a arquivo** — o v4 roda
  com `alpha_popularidade=1.0` (confundidor (a)) e
  `superpor_trafego_fundo_positiva=True` (confundidor (b)) LIGADOS, e são
  justamente essas duas flags LIGADAS que mudam o conteúdo gerado em
  relação ao v3 — com as duas flags desligadas o código reproduz o v3
  tabela a tabela (já verificado em V1, ver as duas entradas acima). Só
  os valores inteiros de seed coincidem, não o dataset resultante.

  **Metodologia de auditoria, verificável por outra pessoa (não só "nada
  quebra" afirmado):** grep dos padrões `"[1, 2]"`, `"seeds="`,
  `"len(seeds)"`, `"== 2"` (e variantes `seed == 1`/`seed == 2`/`seed in
  (1, 2)`), recursivo em todo o repositório (`*.py`), com cada match
  inspecionado individualmente (o padrão `"== 2"` sozinho é ruidoso —
  bate com qualquer asserção numérica sem relação a seed). Complementada
  por um agente Explore independente cobrindo os mesmos arquivos — os
  dois levantamentos convergem. Resultado, por categoria:
  - **Sem nenhum match em `src/`** — `GradeFatorial`/`expandir_grade`/
    `derivar_seeds`/`run_id`/`loader.py`/`binning.py`/`cusum.py`/
    `m2_xgboost.py` não contêm nenhum literal `1`/`2` ligado a seed, nem
    checagem `==`/`nunique` sobre contagem de seeds.
  - **Scripts históricos de geração** (`SEEDS_PRODUCAO`/`SEEDS_VALIDACAO`
    hard-coded `[1, 2]`, não re-executados, não tocados por esta
    tarefa): `scripts/gerar_dataset_producao_v1.py`, `_v2.py`, `_v3.py`,
    `scripts/gerar_dataset_validacao_pipeline.py`.
  - **Scripts de EDA/relatório** (texto/amostra fixa, cosmético, não
    lógica): `scripts/eda/eda_dataset_producao_v2.py`,
    `scripts/eda/relatorio_visual_dataset_v3.py`.
  - **Testes com `== 2`/`seeds=[1,2]`** (tamanho de fixture ou valor
    numérico sem relação a seed, inspecionados individualmente, nenhum é
    checagem de contagem de seeds): `tests/test_pipeline_config.py`,
    `tests/test_pipeline_runner.py`, `tests/test_pipeline_e2e.py`
    (`seeds=[1,2,3,4]`/`[1,2]`, mecânica de encaixe —
    `test_pipeline_completo_com_5_seeds`, nova, roda 5 seeds de ponta a
    ponta sem editar essas fixtures), `tests/test_pipeline_loader.py`
    (`SeedSequence(i) for i in range(N)`, RNG interno por janela, não o
    eixo `GradeFatorial.seeds`), `tests/test_pipeline_binning.py`
    (`test_referencia_poola_seeds_dentro_da_mesma_combinacao`, 2 seeds
    sintéticas como exemplo mínimo — generaliza trivialmente, agora com
    variante explícita de 5 seeds,
    `test_referencia_poola_5_seeds_dentro_da_mesma_combinacao`),
    `tests/test_pipeline_geracao.py`/`test_fusao_trafego_fundo.py`/
    `test_pipeline_m2_xgboost.py`/`test_pipeline_cusum.py`/
    `test_pipeline_storage.py`/`test_pipeline_tracking.py` (valores
    numéricos coincidentemente iguais a 2 — contagem de linhas, matriz
    de confusão, timesteps — sem relação com o eixo seeds).

  **O pitfall de merge por `(classe, window_id)` sem seed/arquivo no
  join key (já documentado 3× acima neste arquivo) está estruturalmente
  prevenido no código atual, não dependente de quantas seeds existem:**
  `loader.carregar_arquivo` faz o join DENTRO do loop por arquivo (nunca
  entre arquivos concatenados); `binning.bin_janelas` levanta
  `ValueError` explícito se `(classe, window_id)` vier duplicado —
  recusa processar dados concatenados sem desambiguação (agora com
  variante de teste simulando 5 "arquivos"/seeds,
  `test_bin_janelas_window_id_duplicado_entre_5_seeds_simuladas_levanta_erro`,
  além da já existente simulando 2);
  `m2_xgboost.carregar_dataset_m2` usa alinhamento POSICIONAL (não
  merge) entre `features`/`metadados`, com `ValueError` explícito se a
  checagem de alinhamento falhar. `binning.calcular_referencia_negativa_treino`/
  `cusum.calcular_metricas_m1` agrupam por `_COLUNAS_COMBINACAO`/
  `(delta_t, recompensa, pi)` — seed NUNCA entra no agrupamento, de
  propósito ("poolando as seeds disponíveis") — 5 seeds só aumentam
  `n_janelas` da referência, sem quebrar nada.

  **Coerência de diretório M1/M2/EDA com um v4 futuro, confirmada por
  leitura direta (não assumida):** todo script que faz `glob("*.h5")`
  usa uma constante de diretório PRÓPRIA e distinta
  (`scripts/m1_cusum_grid_completo.py`,
  `scripts/features_agregadas_grid_completo.py`,
  `scripts/eda/relatorio_visual_m1_cusum.py`: `.../dataset_producao_v3`;
  `scripts/gerar_dataset_producao_v1.py`: `.../v1`;
  `scripts/gerar_dataset_producao_v2.py`: `.../v2`) — `Path(...).glob("*.h5")`
  só lista arquivos DENTRO do diretório apontado, nunca num diretório
  irmão. Um futuro `output/dataset_producao_v4/` não é alcançado por
  nenhum glob existente apontando para `v3`. **v4 deve usar diretório e
  manifesto NOVOS** (`run_id` não inclui parâmetros populacionais —
  nunca reutilizar o diretório/manifesto do v3).

  **Projeção de tamanho/tempo (só leitura, nenhum dataset gerado),
  grid de referência S2 = 5(π) × 3(Δt) × 3(recompensa) × 3(ρ) × 5(seeds)
  = 675 combinações, g=["pool"], β=1:**
  - Mediana por arquivo no v3 (`output/dataset_producao_v3/`, 270
    arquivos): 14,3 MB.
  - Projeção v4 (675 arquivos): **9,7 GB** (+30% margem: 12,6 GB).
  - Espaço livre no disco onde fica `output/`: **191 GB** — folga ampla,
    sem alerta.
  - Tempo: `os.cpu_count()=4` nesta máquina → `n_jobs=3`
    (`max(1, os.cpu_count() - 1)`, default de `orquestrar_paralelo`).
    A ~60ms/janela/worker (2000 janelas/combinação: 1000/classe × 2
    classes): tempo serial total ≈ 22,5h (675 combinações); paralelo
    (n_jobs=3) ≈ **7,5h sem a flag do confundidor (b)** — consistente
    com a medição real de produção do v3 já registrada acima (~1h/90
    combinações, mesma ordem de grandeza por combinação). **Com
    `superpor_trafego_fundo_positiva=True`:** overhead já medido no V2
    do confundidor (b) (+4,1% a +19,0%, média +11,5%) aplicado sobre as
    7,5h → **≈8,4h** (faixa ≈7,8h a ≈8,9h) — não um número novo, é o
    mesmo overhead já medido, propagado para esta projeção de 675
    arquivos.

  Status: decisão do autor, infraestrutura de configuração preparada —
  nenhum dataset v4 gerado por esta tarefa, nenhum script
  `gerar_dataset_producao_v4.py` criado (fica para tarefa futura). As
  demais pendências já registradas (placeholders de calibração, `g="pool"`
  fixo, heterogeneidade de apoio orgânico) continuam de pé.

- **`scripts/gerar_dataset_producao_v4.py` criado, piloto rodado e
  validado — geração completa (675 combinações) ainda NÃO rodada,
  decisão do usuário sobre quando/onde rodar.** Fecha o loop deixado em
  aberto na entrada anterior: liga as duas flags do v4
  (`alpha_popularidade=ALPHA_POPULARIDADE_V4` — confundidor (a) — e
  `superpor_trafego_fundo_positiva=True` — confundidor (b)) ao grid
  completo de 675 combinações (5π×3Δt×3recompensa×3ρ×5seeds,
  `config.SEEDS_PRODUCAO_V4`), mantendo `TAU_KENDALL`/placeholders de
  Fonte A/B IDÊNTICOS ao v3 (nenhum parâmetro ajustado). Output em
  diretório/manifesto NOVOS (`output/dataset_producao_v4/`,
  `manifesto_producao_v4.db`, `mlflow_producao_v4.db`) — nunca
  sobrescreve o v3.

  **CLI via `argparse`, primeira vez no projeto** (nenhum script
  v1/v2/v3 tinha argumentos de linha de comando):
  `--n-jobs INT` **obrigatório, sem default** — força quem roda a
  decidir com base no hardware real da máquina (sugestão no `--help`:
  3, baseada em `cpu_count()=4` nesta máquina, não aplicada
  automaticamente); `--retomar` (permite rodar sobre diretório
  já-existente, reabrindo o `Manifesto` — a idempotência de
  `orquestrar_paralelo`/`pendentes()` já cobre "pular arquivos
  completos", nenhuma lógica nova precisou ser escrita para isso);
  `--piloto` (grid reduzido de validação).

  **Proteção dupla contra sobrescrever um dataset por engano:** (1) sem
  `--retomar`, recusa rodar se o diretório já tiver `.h5`; (2) **com**
  `--retomar`, compara `METADATA.json` existente (se houver) contra os
  parâmetros desta execução — `git_commit`, `alpha_popularidade`,
  `superpor_trafego_fundo_positiva`, `seeds`, resumo do `grid` — e
  RECUSA (`SystemExit`, lista os campos divergentes) se qualquer um
  diferir. `git_dirty`/`data_inicio` ficam de fora dessa comparação de
  propósito (informativos, não afetam o conteúdo gerado — só
  `git_dirty` sozinho divergindo não deve bloquear uma retomada
  legítima). `METADATA.json` é a forma escolhida de registrar
  `git_commit`/`git_dirty`/data — o schema do `Manifesto` (SQLite,
  compartilhado com v1/v2/v3) não tem campos para isso e não recebeu
  migração; `alpha_popularidade`/`superpor_trafego_fundo_positiva`/`seed`
  já são cobertos automaticamente pelo MLflow (`orquestrar_paralelo` já
  passa `vars(populacionais)` para `registrar_run_mlflow` em todo run,
  sucesso ou falha), sem mudança nenhuma de código para isso.

  **Pré-checagens ao iniciar:** espaço livre em disco (`shutil.disk_usage`,
  recusa se `<12 GB` na produção completa, `<1 GB` no piloto) e RAM
  livre (`psutil.virtual_memory().available`, só avisa — não bloqueia —
  se `<2 GB`, já que RAM livre flutua e o pior caso de OOM já observado,
  V3 m=10000 do confundidor (b), não se aplica a este script, que não
  usa multiplicador de tráfego de fundo).

  **`SetThreadExecutionState` (Windows, impede suspensão/hibernação
  durante a geração):** `ES_CONTINUOUS | ES_SYSTEM_REQUIRED` logo antes
  de `orquestrar_paralelo`, restaurado (`ES_CONTINUOUS` sozinho) num
  `finally` — uma rodada de produção completa (~7,8-8,9h projetadas) não
  deve ser interrompida por suspensão automática. No-op em qualquer
  `sys.platform` diferente de `"win32"`.

  **Piloto rodado de fato nesta sessão (8 combinações reais, não um
  mock — `pi=[0.0,0.5] × Δt=[0.0,24.0] × recompensa=[0.5,1.5] × ρ=[0.5]
  × seed=[1]`, `n_janelas_por_classe=1000`, `n_jobs=3`):**
  ```
  Espaço livre em disco: 204,4 GB (mínimo exigido: 1,0 GB) -- OK
  RAM livre: 6,23 GB -- OK
  [...]
  Todos os 8 arquivos abrem corretamente, contagens de linhas conferem.
  Confirmado: janelas positiva_inativa têm Fonte A/B NÃO vazias (efeito
  do confundidor (b)).

  Tempo total do piloto (8 combinações, n_jobs=3): 245,2s
  Média por arquivo (tempo de parede, já com 3 workers): 30,7s
  Projeção INDICATIVA para 675 arquivos -- cota superior: 5,75h; cota
  inferior: 5,10h

  Pico de RSS da árvore de processos: 1,19 GB (RAM livre no início:
  6,23 GB)
  ```

  **Bug corrigido antes do commit — a fórmula original de projeção
  dividia por `n_jobs` duas vezes, subestimando o tempo em ~3×.**
  `duracao_total_s / n_combinacoes` já é tempo de PAREDE por arquivo sob
  `n_jobs` workers rodando em paralelo (não um tempo serial por arquivo
  que precisasse ser dividido de novo) — a versão original
  (`média × 675 / n_jobs`) reaplicava o paralelismo sobre um número que
  já o continha, produzindo 1,92h em vez do valor correto. Corrigido
  para duas cotas (`calcular_projecao_piloto`,
  `scripts/gerar_dataset_producao_v4.py`), nenhuma delas reaplicando
  `n_jobs` sobre o tempo por arquivo diretamente: **cota superior**
  (pior caso) = `(duracao_total_s / n_combinacoes) × 675`; **cota
  inferior** (assume que o paralelismo em lotes maiores se comporta
  igual ao do piloto, sem efeito de cauda do último lote parcial) =
  `duracao_total_s / ceil(n_combinacoes / n_jobs) × 675 / n_jobs` — essa
  normaliza pelo número de "rodadas" de workers que o piloto de fato
  precisou (`ceil(8/3)=3` rodadas) antes de escalar para 675 arquivos.
  Teste de regressão cobrindo os números reais medidos
  (`test_calcular_projecao_piloto_usa_numeros_reais_medidos`,
  `tests/test_gerar_dataset_producao_v4.py`).

  **Leitura correta, com os números medidos:** 245,2s para 8 arquivos
  com 3 workers projeta **≈5,75h (cota superior) a ≈5,10h (cota
  inferior)** para 675 arquivos — abaixo da projeção estática já
  registrada acima (≈7,5h sem a flag (b), ≈8,4h com), mas na MESMA ORDEM
  de grandeza (diferente da leitura anterior, incorreta, que comparava
  1,92h contra ≈8,4h como se fossem ordens de grandeza diferentes). A
  projeção estática permanece a referência mais conservadora para
  planejar a execução completa — o piloto cobre só 8 das 675 combinações
  (**π∈{0,75;0,9;0,95} e ρ∈{0,0;1,0} ausentes**), 1 seed, e **o tempo
  por célula (Δt × recompensa) pedido no plano não foi impresso** —
  só o tempo total agregado do lote; pendência registrada, não
  resolvida nesta correção (rodar novamente o piloto para capturar essa
  granularidade fica para quando a execução completa for de fato
  planejada, não antes). RAM: pico de RSS (1,19 GB) bem abaixo da RAM
  livre no início (6,23 GB) nesta amostra pequena — não é garantia de
  que a execução completa (675 arquivos, múltiplos workers por mais
  tempo) não aproxime mais do limite; monitorar RAM durante a execução
  completa continua recomendado.

  **Teste automatizado** (`tests/test_gerar_dataset_producao_v4.py`, 11
  testes) — nunca gera as 675 combinações de produção, só conta
  (`expandir_grade`) e roda o grid do PILOTO de fato com
  `n_janelas_por_classe=20` (não 1000) via `rodar_grade` isolado, mais
  testes unitários da lógica de recusa (`--retomar`/`METADATA.json`
  divergente/compatível/ausente) e da fórmula de projeção corrigida.
  Suíte completa: 324/324 passando (313 anteriores + 11 novos).

  **Geração completa (675 combinações) NÃO rodada por esta tarefa —
  comando exato para rodar em terminal separado, quando decidido:**
  ```
  python -m scripts.gerar_dataset_producao_v4 --n-jobs 3
  ```
  (ajustar `--n-jobs` conforme o hardware real da máquina de execução;
  ver as projeções de tempo acima — estática ≈7,5-8,4h e piloto
  indicativo ≈5,10-5,75h — para planejamento). Nenhum nome/e-mail de
  orientador.

- **Geração completa do v4 CONCLUÍDA — tempo real: 3h10, `n_jobs=4`,
  675 arquivos, 8,4 GB em disco.** Confirmado diretamente nesta tarefa
  (`manifesto_producao_v4.db`: 675/675 `success`, 0 `failed`/`pending`;
  `output/dataset_producao_v4/`: 675 arquivos .h5, 8,4 GB;
  `METADATA.json`: `alpha_popularidade=1.0`, `superpor_trafego_fundo_positiva=true`,
  `seeds=[1,2,3,4,5]` — confundidores (a) e (b) ligados, como esperado).

  **Comparação com as projeções anteriores — três estimativas
  lado a lado, nenhuma escolhida retroativamente como "a certa":**
  - Projeção estática (`scripts/benchmark_geracao.py`, serial,
    `n_jobs=3` assumido): ≈7,5h sem a flag (b), ≈7,8-8,9h com (ponto
    central ≈8,4h).
  - Piloto corrigido (8 combinações reais, `n_jobs=3`, ver entrada
    acima): ≈5,10-5,75h.
  - **Real medido**: 3h10 (≈3,17h), `n_jobs=4`.

  **Hipótese mais provável para a discrepância (não resolvida,
  registrada para calibração futura):** a geração real usou `n_jobs=4`,
  não `n_jobs=3` como as duas projeções anteriores assumiram — se o
  tempo escala aproximadamente com `1/n_jobs` (hipótese já usada na
  correção da fórmula do piloto, ver entrada acima), 5,10-5,75h ×
  3/4 ≈ 3,8-4,3h, mais próximo do real (3,17h) que as 5,10-5,75h
  originais, mas ainda não exatamente igual — a diferença residual pode
  vir de contenda de CPU/disco diferente entre a máquina/momento do
  piloto (poucos minutos, isolado) e a execução completa (3h10,
  provavelmente com variação de carga ao longo do tempo) ou de
  variação real de tempo por célula não capturada pelas 8 amostras do
  piloto (que não cobriam π∈{0,75;0,9;0,95} nem ρ∈{0,0;1,0}). Não
  investigado a fundo nesta tarefa — registrado como dado bruto de
  calibração para uma eventual geração v5, não uma conclusão fechada.

- **Scripts de features/M1/M2/ablação parametrizados com
  `--diretorio-entrada` obrigatório (antes: `DIRETORIO_V3`/
  `DIRETORIO_FEATURES_V3` fixos, sem argumento) — v3 preservado,
  intocado; validação de integridade do v4 rodada e aprovada.** Fecha o
  loop das duas entradas anteriores (grid v4 com 5 seeds; script de
  geração + piloto): agora é possível rodar a mesma camada de
  features/M1/M2/ablação sobre QUALQUER diretório de dataset, sem editar
  código a cada troca de versão.

  **4 scripts parametrizados, mesma mudança estrutural nos 4** —
  `argparse` com `--diretorio-entrada` sem default (nem v3 nem v4,
  força escolha explícita a cada execução); `main()` refatorado para
  receber o diretório como parâmetro (não um bloco monolítico sob
  `if __name__ == "__main__"`), mesmo padrão já usado em
  `gerar_dataset_producao_v4.py`:
  - `scripts/features_agregadas_grid_completo.py`: caminho de saída
    DERIVADO do nome do diretório de entrada
    (`_diretorio_saida_para`, regex sobre `dataset_producao_{sufixo}`)
    — `.../dataset_producao_v4` → `output/features_agregadas_v4/`,
    mesma convenção já usada manualmente para o v3, agora automática.
  - `scripts/m1_cusum_grid_completo.py`: não salva nada em disco (só
    imprime) — só a origem dos `.h5` muda, sem destino a derivar.
  - `scripts/rodar_m2_grid_completo.py`/`scripts/ablacao_c4_sem_fonte_c.py`:
    `--diretorio-entrada` aponta para o diretório de FEATURES já
    extraído (`output/features_agregadas_v4`, saída do script
    anterior), não para os `.h5` brutos — esses dois leem
    `features.parquet`/`metadados.parquet`, nunca `.h5` diretamente;
    mesmo nome de argumento nos 4 scripts por consistência, tipo de
    diretório esperado documentado no `--help` de cada um.
  Reprodutibilidade do v3 preservada passando
  `--diretorio-entrada output/dataset_producao_v3` (ou
  `output/features_agregadas_v3`) explicitamente — não é mais o
  comportamento padrão sem argumento, precisa ser pedido.
  **Nenhuma mudança de critério/métrica/hiperparâmetro**
  (`K_CUSUM=0.5`, `H_CUSUM=5.0`, `N_AMOSTRA_SHAP=18000`,
  `SEED_AMOSTRA_SHAP=42`, colunas `fonte_c_*` excluídas na ablação) —
  só origem/destino de arquivo mudou.

  **Script novo, só leitura: `scripts/validar_integridade_dataset.py`**
  — recomendado rodar ANTES de qualquer processamento pesado sobre um
  dataset recém-gerado. 5 verificações: (1) contagem de arquivos ==
  `len(expandir_grade(grade))` teórico; (2) cada combinação
  `(g, pi, delta_t, recompensa, rho, seed)` aparece exatamente uma vez
  (via `loader.extrair_parametros_cenario`, reusado); (3) as 6 tabelas
  abrem e `metadados_janela` tem `2*n_janelas_por_classe` linhas por
  arquivo; (4) manifesto (lido via `sqlite3` DIRETO — `Manifesto` não
  expõe um dump completo de linhas, só `pendentes()`/`obter(run_id)`
  unitário) confirma `success==len(grid)`,
  `failed==pending==running==0`; (5) fração de `positiva_inativa` com
  Fonte A/B não-vazias POR CÉLULA (não um booleano único) — reusa
  `fracao_positiva_inativa_nao_vazia_por_celula`, função nova extraída
  de `gerar_dataset_producao_v4.validar_piloto` para evitar duplicar a
  lógica entre os dois scripts. Grava `output/validacao_integridade_v4/
  resumo_por_celula.csv` (diretório já cobertos pelo `.gitignore`
  existente, `output/`).

  **Resultado real da validação sobre o v4 completo (rodada nesta
  tarefa, só leitura, confirmado antes de liberar os comandos de
  processamento pesado abaixo):**
  ```
  Arquivos encontrados: 675 (esperado: 675) -- OK
  Schema dos arquivos: OK
  Manifesto: {'success': 675} -- OK (failed=0, pending=0, running=0)
  ```
  **Fração de `positiva_inativa` com Fonte A/B não-vazias, por célula
  (45 células com `positiva_inativa` — todas em `recompensa=0,5`,
  nenhuma em `recompensa∈{1,0;1,5}`, confirmando o padrão já conhecido
  do v3/piloto):** `1,000` em `delta_t∈{0,0;24,0}` (todas as 5 células
  de π, pooladas sobre ρ); em `delta_t=2,0`, a fração cai
  conforme π aumenta — `0,984` (π=0,00), `0,955` (π=0,50), `0,926`
  (π=0,75), `0,895` (π=0,90), `0,880` (π=0,95) — **achado não previsto
  explicitamente nos planos anteriores do confundidor (b)**, que só
  verificaram V1/V2/V3 numa configuração única (`delta_t=0,0` e
  `delta_t=24,0`, nunca `delta_t=2,0` com π variando). Padrão plausível
  (não investigado a fundo nesta tarefa — a validação de integridade
  não é o lugar para isso): com `delta_t=2,0` (janela de observação
  pequena) e π alto (mascaramento forte da Fonte A agregada,
  `mascara_sobrevivencia_pi`), uma fração crescente das janelas
  `positiva_inativa` pode ficar com Fonte A mascarada por completo
  mesmo tendo tráfego de fundo gerado — hipótese razoável, não
  verificada; registrada como achado novo para investigação futura,
  não um problema do mecanismo em si (a fração nunca cai abaixo de
  0,88, continua MUITO acima do determinismo 100% vazio do v3 sem a
  flag (b)).

  **Ressalva sobre a hipótese acima, verificada nesta rodada de
  correção — o mascaramento por π NÃO explica o desvio sozinho:** em
  `π=0,00` (sem mascaramento algum — `mascara_sobrevivencia_pi` é no-op
  nesse caso) a fração já é `0,984`, não `1,000`. Isso significa que
  parte da queda em `delta_t=2,0` precede qualquer efeito de π.
  Hipótese COMPLEMENTAR, igualmente não verificada: com janela de
  observação pequena (`delta_t=2,0`), o tráfego de fundo Poisson
  (`taxa × janela`) tem probabilidade não-desprezível de sortear ZERO
  eventos por variância amostral pura, independente de π — isso já
  explicaria o desvio em π=0,00, e o mascaramento por π se somaria por
  cima, explicando a queda adicional conforme π aumenta. Mantido como
  pendência de investigação, não uma causa afirmada.

  **Comandos para rodar os processos longos (entregues, NÃO executados
  por esta tarefa — ficam para o usuário rodar em terminal separado;
  `-u` desativa o buffer de stdout, `Tee-Object` grava uma cópia em
  `output/logs/` enquanto ainda mostra no terminal):**
  ```
  New-Item -ItemType Directory -Force -Path output\logs | Out-Null

  python -u -m scripts.features_agregadas_grid_completo --diretorio-entrada output/dataset_producao_v4 | Tee-Object -FilePath output\logs\features_agregadas_v4.txt

  python -u -m scripts.m1_cusum_grid_completo --diretorio-entrada output/dataset_producao_v4 | Tee-Object -FilePath output\logs\m1_cusum_v4.txt

  python -u -m scripts.rodar_m2_grid_completo --diretorio-entrada output/features_agregadas_v4 | Tee-Object -FilePath output\logs\m2_xgboost_v4.txt

  python -u -m scripts.ablacao_c4_sem_fonte_c --diretorio-entrada output/features_agregadas_v4 | Tee-Object -FilePath output\logs\ablacao_c4_v4.txt
  ```
  Ordem obrigatória — cada etapa depende da anterior (M2/ablação lêem a
  saída do passo de features). **Estimativa de tempo das features,
  base real citada e verificada nesta sessão** (entrada "Camada
  agregada de features (Dia 4-5)", acima): 1689,6s para 270 arquivos do
  v3 (~6,26s/arquivo) — projeção LINEAR para os 675 arquivos do v4:
  ~4224s ≈ **70,4min** (não ~175min, como uma leitura inicial equivocada
  desta tarefa chegou a propor antes de qualquer execução — erro já
  corrigido no planejamento, nunca chegou a ser executado). Ainda uma
  PROJEÇÃO, não uma medição no v4 — a linearidade em si (tempo/arquivo
  igual entre v3 e v4, apesar das duas flags novas ligadas) não foi
  reverificada especificamente para o v4. M1 (~7min no v3) e M2/ablação
  (minutos, não escalam com nº de arquivos do `.h5`, só com o tamanho
  do parquet de features já extraído) ficam com estimativas
  proporcionais ao v3, sem base tão direta quanto a de features.

  **Ablação C1-C7 completa e McNemar (§5.4.5) ainda NÃO existem no
  projeto — pendência explícita, não resolvida nesta tarefa.** O único
  script de ablação até aqui é `ablacao_c4_sem_fonte_c.py` (C4
  pontual — A+B, sem Fonte C —, não o estudo C1-C7 completo, já
  registrado como tal na entrada "M2 — XGBoost+SHAP", Dia 6). **"C3 vs.
  C7" (Fonte C isolada vs. A+B+C completo) ainda NÃO é calculável** com
  a infraestrutura de scripts existente — não há um script C3 nem um
  teste de McNemar implementado em nenhum lugar do projeto. O critério
  de sucesso falsificável do §5.4.5 (C7 precisa superar
  SIGNIFICATIVAMENTE max(C1,C2,C3), via McNemar) permanece não avaliável
  sobre o v4 por esta tarefa — fica para uma tarefa seguinte,
  explicitamente fora do escopo desta. Nenhum nome/e-mail de
  orientador.

## Estilo
- Código Python com type hints
- Docstrings estilo NumPy
- Sem comentários óbvios; comentar apenas decisões não triviais

## REGISTRO PRÉVIO — critério §5.4.5 no v4
(Escrito e commitado ANTES de qualquer execução da ablação C1–C7 sobre o v4.)

Desenho
- Modelo: M2 (XGBoost), única configuração implementada; M1 não usa features e M3 não existe. O critério "pelo menos um dos três modelos" só é avaliado para o M2.
- Níveis de π do critério: {0,5; 0,75; 0,9; 0,95}. π=0,00 (sem mascaramento) é referência, reportado à parte e fora da contagem.
- Configurações: C1=A, C2=B, C3=C, C4=A+B, C5=A+C, C6=B+C, C7=A+B+C+cruzadas. Um modelo por configuração, mesmo split, seed e hiperparâmetros do M2 atual. Limiar de decisão: o do M2 atual, fixo, sem ajuste no teste.
- Comparação: C7 vs a melhor configuração isolada (C1, C2 ou C3), escolhida pelo maior F1 no teste, por π. Limitação: escolher no teste favorece o baseline, então é conservador para C7.
- Teste: McNemar exato (binomial bilateral nos pares discordantes), pareado por janela. Discordante = uma configuração acerta a janela e a outra erra. Pooling dentro de cada π sobre Δt, recompensa, ρ e seeds.
- Critério: atendido se C7 tem F1 estritamente maior E p<0,05 em ≥3 dos 4 níveis de π. Menos de 4 níveis disponíveis → não avaliável. Sem correção para múltiplas comparações (4 testes); a regra ≥3/4 é proteção parcial.
- Limitações: (i) janelas do mesmo contrato/cenário são dependentes, então os p-valores são otimistas; (ii) o McNemar testa acerto por janela, não F1, e os dois podem divergir; (iii) com n grande, p<0,05 pode ocorrer com ΔF1 desprezível, e nesse caso o critério é atendido apenas formalmente.

Previsão (fixada antes dos resultados)
- Estrato r≥1,0: a melhor isolada (C1, C2 ou C3) ≈ C7, com |ΔF1| < 0,02, porque com a escala placeholder o sinal domina o fundo e as Fontes A/B ficam quase separáveis (F1 perto de 1,0). Não se prevê qual isolada será a melhor.
- Estrato r=0,5: sem previsão direcional.
- Pooled (base do critério): sem previsão direcional; o critério pode ou não ser atendido. Se atendido, será lido como atendimento formal (efeito de n grande e/ou do r=0,5).
- Se a previsão se confirmar, o critério pode não ser atendido. O resultado será registrado como achado, sem ajustar α, K, H, taxas de fundo, limiar nem hiperparâmetros para alterá-lo.

## ADENDO AO REGISTRO PRÉVIO — critério §5.4.5 no v4
(Escrito e commitado ANTES de qualquer execução da ablação C1–C7 sobre o v4; não altera o bloco anterior.)
- Leitura do critério: F1 e McNemar usam TODAS as janelas positivas (positiva_ativa + positiva_inativa) contra as negativas. A estratificação por subgrupo e por recompensa é descritiva, sem p-valores.
- Duplicatas: no teste do v4, ~75% das linhas têm vetor de features idêntico a outra linha (todas as negativas, em grupos de 9 a 45). O pooling do critério conta essas janelas repetidas, então os p-valores são inflados. O critério é calculado como registrado; uma análise de sensibilidade com deduplicação é reportada ao lado, fora do critério e sem substituí-lo.
- Comando de execução da ablação C1–C7 (não executado ainda sobre o v4):
  `mkdir output\logs -Force; python -u -m scripts.ablacao_c1_c7_m2 --diretorio-entrada output\features_agregadas_v4 | Tee-Object -FilePath output\logs\ablacao_c1_c7_v4.txt`
  (saída em `output/ablacao_v4/`; `--sobrescrever` só se a saída já existir).

## RESULTADO — critério §5.4.5 no v4 (ablação C1–C7, M2)
(Escrito DEPOIS da execução. Não altera o REGISTRO PRÉVIO nem o ADENDO.)

Execução
- Script: scripts/ablacao_c1_c7_m2.py, commit 34114f2; registro prévio 83397ad; adendo af0fbd0. Código idêntico em todas as execuções.
- Primeira execução abortou por UnicodeEncodeError do console (cp1252) ao imprimir "π", depois do treino e antes de qualquer métrica aparecer. A execução válida foi refeita com PYTHONUTF8=1 e --sobrescrever, sem alterar código. Os modelos são determinísticos (mesmo split, seed e config).
- Logs e CSVs em output/logs/ablacao_c1_c7_v4.txt e output/ablacao_v4/ (fora do Git).

Critério (Leitura A: todas as positivas vs negativas; limiar 0,5; teste pooled sobre Δt, recompensa, ρ e seeds)
- Resultado: NÃO ATENDIDO (4 de 4 níveis de π avaliados).
- A melhor isolada foi C2 nos 4 níveis. ΔF1 = C7 − C2: −0,0011 (π=0,50, 0,75 e 0,90; F1 C7 0,8772 vs 0,8783; b=195, c=249, p=0,0118) e −0,0016 (π=0,95; b=192, c=267, p=0,0005). O p<0,05 ocorre, mas com C7 abaixo da melhor isolada, e a regra exige F1 estritamente maior.
- Nos π=0,50, 0,75 e 0,90 os resultados de C2 e C7 coincidem exatamente (a Fonte B não é mascarada por π), de modo que os 4 testes não são independentes.

Previsão registrada
- Estrato r≥1,0: |ΔF1| entre 0,0020 e 0,0029 (C1 ou C2 como melhor isolada), abaixo do limiar de 0,02. Previsão confirmada.
- Estrato r=0,5 (descritivo): ΔF1 de +0,0019 a +0,0027 nos π do critério (C7 acima da melhor isolada). Sem previsão direcional registrada.
- Pooled: sem previsão direcional registrada; critério não atendido.
- C3 isolada teve F1 pooled 0,787 (FPR 0,107) contra 0,877–0,878 de C1/C2. O "C3 forte" não ocorreu; A e B isoladas foram as fortes nas janelas ativas.

Limitações verificadas
- Duplicatas no teste: 152.524 de 202.500 linhas (~75%) com vetor de features idêntico a outra (100% das negativas e das positivas inativas em todos os π; 35–41% das ativas). Os p-valores do critério estão inflados.
- Sensibilidade por deduplicação (fora do critério): n efetivo ~14,3–14,7 mil de 40.500 por π; ΔF1 entre −0,00002 e −0,0001; p entre 0,76 e 1,00; resultado também NÃO ATENDIDO.
- Vazamento treino→teste (vetor de 26 features presente no treino): 0% em todos os grupos e π. Persiste o risco, registrado no REGISTRO PRÉVIO, de janelas do mesmo cenário em treino e teste (divisão por janela, intra-cenário).
- Sanidade: C4_legado reproduz o log do script antigo (90 estratos, 0 divergentes). O C4 antigo (21 colunas) mantém as 3 cruzadas; o C4 desta ablação (A+B, 18 colunas) não.

Descritivo (fora do critério, sem p-valores)
- Recall pooled ≈ 0,79 em quase todas as configurações; as positivas inativas são 4.302 de 20.250 positivas no teste de cada π (21,2%). Nas inativas o F1 por configuração fica entre 0,003 e 0,078. Hipótese NÃO testada: o teto de ~0,79 decorre de quase nenhuma inativa ser detectada a 0,5.
- AUROC pooled de C7 ≈ 0,955 vs ≈ 0,89 da melhor isolada, com F1 equivalente a 0,5. Observação exploratória e pós-hoc; não é o critério registrado.
- Só o M2 foi avaliado; o critério "pelo menos um dos três modelos" não foi avaliado para M1 (sem features) nem M3 (inexistente).
- Nenhum parâmetro (α, K, H, taxas de fundo, limiar, hiperparâmetros) foi ajustado em função deste resultado.

- Checagem adicional (só leitura): 0 de 21.510 linhas de positiva_inativa do teste (os 5 níveis de π somados) têm vetor de 26 features idêntico ao de alguma negativa do teste; não há conflito de rótulo por vetores idênticos entre as duas classes.

## ERRATA (19/10/2026) — RESULTADO §5.4.5 v4
Nos blocos RESULTADO e em docs/comparacao_v3_v4.md (§4), a frase "C2 e C7 coincidem em π=0,50, 0,75 e 0,90" é imprecisa. Correto: o F1 de C2 é igual em todos os π (0,878274); o F1 de C7 é igual em π=0,50, 0,75 e 0,90 (0,877156) e difere em π=0,95 (0,876631). Por isso b e c coincidem (195/249) nesses três níveis; C2 e C7 não coincidem entre si. Consequência: os 4 testes do critério não são independentes. Não altera o resultado (NÃO ATENDIDO).

## Sementes por célula — v5, Tarefa 1 (17/12/2026)
Desenho: `docs/desenho_v5.md` (§3). No v4, a semente da janela é `SeedSequence([seed, flag_classe])` e ignora recompensa e ρ. Por isso as negativas e as positivas inativas se repetem nas 9 células recompensa×ρ de cada seed.
- **Versões:** `derivar_seeds(..., versao_sementes="v4" | "v5")`, lida de `ParametrosPopulacionaisStub.versao_sementes`. O padrão é `"v4"`, que reproduz os datasets existentes; a rodada v5 passa `"v5"` explicitamente.
- **Fórmula v5:** `SeedSequence([seed, flag, idx_recompensa + 1, idx_rho + 1])`. O `+ 1` é obrigatório: `SeedSequence` completa entropia curta com zeros, então `[seed, flag, 0, 0]` é idêntico a `[seed, flag]` e a primeira célula repetiria as janelas do v4.
- **Índices:** vêm de `RECOMPENSAS_V5`/`RHOS_V5` (`config.py`), não da grade em uso. Reordenar essas tuplas muda os dados; níveis novos só no fim.
- **Fora da semente, de propósito:** π e a escala do fundo (comparações pareadas). Δt também fica fora, por isso a v5 recusa Δt ≠ 24. Incluí-lo exige mudança explícita em `derivar_seeds`.
- **`run_id` não inclui a versão de sementes:** nunca usar a pasta nem o manifesto de um dataset v4 para a v5.
- `scripts/gerar_dataset_v5.py` exige `--versao-sementes` e o grava no METADATA.json. A geração completa (`--producao`) está na seção da Tarefa 7.

## Fonte C sem o candidato-alvo — v5, Tarefa 2 (17/12/2026)
Desenho: `docs/desenho_v5.md` (§1 e ajustes 4, 6, 7, 8). A Fonte C do v4 é a fração de votos do alvo, o que supõe saber quem ele é.
- **Dados (só com sementes v5):** tabela `votos_candidato` (votos por seção e candidato) e, em `metadados_janela`, `candidato_alvo` e o vetor p (`popularidade_candidato_0..n-1`). No modo v4, tabelas e colunas não mudam.
- **Atributos novos:** com v = resultado agregado do pool (o que decide a ativação) e r = referência simulada, `fonte_c_max_desvio` = max(vᵢ − rᵢ) e `fonte_c_variacao_total` = 0,5·Σ|vᵢ − rᵢ|, com sufixo `_ref_boa` ou `_ref_ruim`. Os 5 atributos antigos saem como `fonte_c_antiga_*`, só para comparação descritiva.
- **Referência:** r ~ Dirichlet(κ·p), sorteada na extração de features (não na geração). A semente vem de `seed_modelo` com `ROTULO_REFERENCIA` no `spawn_key`, sem `.spawn()`. r é idêntica entre π e entre escalas.
- **σ vale em p = 0,2** (para o texto do registro): κ = 0,2·0,8/σ² − 1, com σ = 0,035 (κ ≈ 129,6) e σ = 0,07 (κ ≈ 31,7). Para outra popularidade, o desvio é √(p(1 − p)/(κ + 1)), menor nos extremos.
- **Pareamento das referências** (para o texto do registro): a boa e a ruim usam a mesma semente, mas os erros r − p têm correlação ≈ 0,92, não 1 (medida em 6.000 janelas com p ~ Dirichlet(1,…,1), n = 5). Quando κ·pᵢ < 1, o amostrador do NumPy consome outra quantidade de números aleatórios.
- **`candidato_alvo`, `popularidade_alvo` e p são só metadados:** nunca entram em `"features"`.
- **Ablação:** C3/C5/C6/C7 usam uma única referência (`--referencia-fonte-c`, padrão boa); `C3_antiga` é descritiva. O critério impresso ainda é o do v4. `rodar_m2_grid_completo.py` recusa features v5, porque juntaria as três Fontes C. `comparar_escalas.py` espera `fonte_c_media` e precisa ser adaptado na tarefa de avaliação.

## Leitura única do oráculo e fundo de B com escala própria — v5, Tarefas 3 e 4 (17/12/2026)
Desenho: `docs/desenho_v5.md` (§2 e §3).
- **`modo_fonte_b`** (`ParametrosPopulacionaisStub`): `"por_desembolso"` (padrão) é o comportamento até o v4. Em `"leitura_unica"`, cada contrato implantado emite um evento na Fonte B: U(0, min(1 h, primeiro pagamento)) se ativo, U(0, 1 h) se inativo. A cópula não é chamada. A classe negativa não muda.
- **Primeiro pagamento** é o real, antes da máscara π, para a Fonte B continuar idêntica entre níveis de π.
- **Modos pareados:** a semente da leitura vem de `seed_fonte_b` com `ROTULO_LEITURA` (`semente_rotulada`, sem spawn). Fonte A, Fonte C, votos, p, ativação e fundo de B são idênticos entre os modos.
- **Escala do fundo de B:** `escalar_stub(escala, escala_fundo_b)`. O oráculo esparso é A em ×1 e B em ×0,1.
- **`scripts/gerar_dataset_v5.py`:** `--modo-fonte-b` obrigatório e `--escala-fundo-b` opcional. Cada cenário tem a sua pasta (`piloto_v5_{modo}_A{escala}_B{escala_b}`), porque o nome dos `.h5` não distingue modo nem escala.
- **Limitação a declarar:** na leitura única, toda positiva tem ao menos um evento em B, então `fonte_b_vazia` só ocorre em negativas. Vem de o fundo não incluir leituras legítimas ligadas à eleição, e pesa mais no oráculo esparso, onde P(fundo vazio) = e^(−2,4) ≈ 9%.

## Avaliação confirmatória — v5, Tarefa 5 (18/12/2026)
Desenho: `docs/desenho_v5.md` (§4, §5 e ajustes 1, 2, 3 e 5). `scripts/avaliar_v5.py` (execução, uma por cenário) e `src/pipeline/avaliacao_v5.py` (funções puras). Não rodar em dados de piloto nem de produção antes do commit do registro; o script recusa pastas de piloto.

**Decisões a declarar no registro**
- **δ** é calculado com a AP ponderada da melhor isolada **na validação**. No modo `teto`, δ = min(0,10·AP_best; 0,25·(1 − AP_best)), e o segundo termo passa a valer a partir de AP_best ≈ 0,714 (onde 0,10·AP = 0,25·(1 − AP)). Exemplo: AP_best = 0,90 dá δ = 0,025, não 0,09. O 0,909 citado no desenho é outro ponto: acima dele, os 10% sozinhos passariam da margem até 1, e "superior" seria impossível sem o teto.
- **A melhor isolada é escolhida por nível de π**, entre C1, C2 e C3, na validação. `C3_antiga` nunca entra.
- **IC:** bootstrap percentil pareado, com semente fixa (`SEMENTE_BOOTSTRAP = 20261218`), B = 2.000, estratificado por classe (positiva × negativa) × semente × recompensa × ρ. As mesmas janelas são reamostradas nos 4 níveis de π.
- **Categorias:** testadas na ordem superior, inferior, equivalente, inconclusivo. São disjuntas só se L ≤ Δ ≤ U, o que o IC percentil não garante; o caso aparece em `delta_fora_do_ic`.
- **Limiar de FPR:** por nível de π, nas negativas da validação; detecção é escore > limiar. FPR = 0,1% é só descritiva.
- **Portão de duplicatas por π:** a mesma janela pode ter o mesmo vetor em dois níveis de π, quando a máscara deixa a Fonte A vazia nos dois (no v4, 808 de 7.500 linhas de teste de uma célula, e 0 dentro de cada π). Esse caso só é reportado. Abortam: vetor repetido no mesmo π ou em janelas distintas do teste, vetor do teste presente no treino e janela repetida.
- **Modelos por semente:** treino, parada e teste na própria semente, com a isolada escolhida pelo modelo principal. Só dispersão descritiva.

**Limitações a declarar**
- A validação serve à parada antecipada, à escolha da isolada, a δ e aos limiares.
- O IC é condicional ao modelo treinado: não inclui a variação do treino.
- Os 4 níveis de π usam as mesmas janelas e não são independentes.
- No modo `teto`, AP_best = 1 dá δ = 0, e aí "equivalente" fica impossível: modelos idênticos (Δ = L = U = 0) dão "inconclusivo".

## Modo de produção — v5, Tarefa 7 (21/12/2026)
`scripts/gerar_dataset_v5.py --producao` gera as 450 células de um cenário. Nenhum dado de produção foi gerado nesta tarefa.
- **Comando:** `python -m scripts.gerar_dataset_v5 --versao-sementes v5 --producao` mais as opções do cenário:

| Cenário | Opções | Disco estimado |
|---|---|---|
| Principal ×1 | `--modo-fonte-b leitura_unica --escala 1` | 7 GB |
| Principal ×10 | `--modo-fonte-b leitura_unica --escala 10` | 15 GB |
| Principal ×100 | `--modo-fonte-b leitura_unica --escala 100` | 94 GB |
| Braço comparativo | `--modo-fonte-b por_desembolso --escala 1` | 7 GB |
| Oráculo esparso | `--modo-fonte-b leitura_unica --escala 1 --escala-fundo-b 0.1` | 7 GB |

- **Recusas:** `docs/registro_v5.md` fora do HEAD ou com mudanças locais; repositório com mudanças não commitadas (inclui arquivo não rastreado) ou commit não identificado; cenário fora da tabela; sementes v4; pasta já usada, salvo `--retomar`.
- **Lotes por seed:** `orquestrar_paralelo` só escreve no manifesto no fim de cada chamada. Com 10 lotes de 45 células, uma queda perde no máximo um lote.
- **`--retomar`** exige o mesmo cenário e o mesmo commit. Não commitar nada até a geração do cenário terminar: qualquer commit, mesmo só de documentação, impede a retomada.
- **`--n-jobs`:** padrão 4, o valor da geração real do v4 (o script do v4 não tem padrão).
- **Pasta:** `output/dataset_producao_v5_{modo}_A{escala}_B{escala_b}/`, com `manifesto.db` e `mlflow.db` dentro. As features vão para `output/features_agregadas_v5_...`.
- **METADATA:** `modo = "producao"`; `status` só vira `"concluido"` com as 450 células geradas e nenhuma janela com falha. `avaliar_v5.py` exige os dois valores para o papel confirmatório; sem eles a execução sai como descritiva. Piloto continua recusado.
- **Extrair as features só depois do `"concluido"`**, porque o METADATA é copiado nessa hora.
