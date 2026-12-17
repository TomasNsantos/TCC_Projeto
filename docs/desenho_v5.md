# Desenho dos novos experimentos (rodada pós-revisão, v5)

> **Nota para implementação (Claude Code).** Este arquivo é o desenho enviado aos orientadores em 16/12 (corpo) mais a seção final "Ajustes propostos após os comentários do co-orientador", ainda pendente de acordo do orientador. **Onde um ajuste conflita com o corpo, o ajuste vale como padrão no código**, sempre como parâmetro configurável (ex.: δ com limite pela margem restante, average precision com pesos, IC de 98,75%). Nenhum dado de produção deve ser gerado antes do commit do registro.

## Resumo

A nova rodada responde às críticas principais da revisão. A leitura única do oráculo passa a ser o experimento principal. A Fonte C deixa de depender de saber quem é o candidato-alvo. As duplicatas são corrigidas na geração, com 10 sementes. As métricas passam a ser PR-AUC com prevalência baixa, FPR em ponto de operação fixo e intervalos de confiança. O critério e a regra de interpretação são novos, registrados antes de gerar qualquer dado. Gostaria da opinião de vocês sobre 8 decisões, explicadas no fim. Se não houver objeção até 18/12, sigo com as propostas deste documento.

## 1. Fonte C sem depender do candidato-alvo

Hoje a Fonte C é a fração de votos do candidato-alvo (média, mínimo, máximo e desvio entre 5 seções), o que supõe que o defensor sabe quem é o alvo. A nova Fonte C compara o resultado agregado *v* com uma referência simulada *r* (uma "pesquisa" ou a eleição anterior), sorteada por janela como r ~ Dirichlet(κ·p), em torno da popularidade *p* da janela. São dois atributos, nenhum dos quais identifica um candidato: o maior desvio positivo, max(vᵢ − rᵢ), e a distância de variação total entre *v* e *r*. A lógica é a de *election forensics*, que detecta fraude como desvio em relação a uma distribuição esperada [1].

κ é calibrado pelo erro publicado de pesquisas eleitorais: RMSE ≈ 3,5 pp [2] e erro médio ≈ 2 pp em 45 países [3]. Testamos uma referência "boa" (≈ 3,5 pp) e uma "ruim" (≈ 7 pp, por exemplo a eleição anterior). O defensor sem nenhuma referência corresponde às configurações sem Fonte C (A, B e A+B), já presentes na ablação. A Fonte C nova pode continuar forte, porque o ataque desloca o alvo em cerca de 0,2; os dois valores de κ medem quanto isso depende da qualidade da referência. A Fonte C antiga é recalculada sobre os mesmos dados, para medir quanto do seu desempenho vinha de conhecer o alvo.

Limites declarados: a referência simulada não tem viés sistemático (pesquisas reais têm); o tamanho do desvio depende de K = 2,0, fixado sem calibração; a dinâmica de lista aberta fica fora do escopo.

## 2. Leitura única do oráculo (experimento principal)

No v4, a Fonte B emitia um evento por pagamento (≈ 295 por janela), o que explicava sua dominância. Na nova rodada, cada contrato implantado, ativo ou inativo, lê o oráculo uma vez, na primeira hora após a divulgação (instante uniforme em [0, 1 h], truncado no primeiro pagamento), conforme o padrão request-response e as latências de oráculos medidas por Finkbeiner e Almashaqbeh [4]. Isso também alinha o gerador ao pseudocódigo do modelo de ameaça.

O modo antigo (um evento por pagamento) roda sobre as mesmas janelas em ×1, com Fontes A e C idênticas, e a comparação entre os dois modos é pareada: ela mede quanto do resultado do v4 vinha da escolha de modelagem. O padrão *immediate-read* (nenhum evento novo na Fonte B) equivale à configuração A+C e não precisa ser gerado.

Como a contagem passa a diferir em um único evento, o que resta à Fonte B é o instante da leitura. Um cálculo analítico feito antes da geração prevê AUROC da Fonte B sozinha de cerca de 0,6–0,7 em ×1 e próximo do acaso em ×10 e ×100. Limite declarado: o fundo não inclui leituras legítimas ligadas à eleição, o que torna esse sinal otimista para o defensor.

## 3. Escalas, sementes e duplicatas

Escalas ×1, ×10 e ×100, só com Δt = 24 h (a única janela presente nas três escalas; Δt = 0 tem uma anomalia conhecida), e 10 sementes. O treino da ablação leva segundos e a geração cerca de 2–4 h por escala; o disco estimado é de cerca de 120 GB, contra ~280 GB livres. O ×1 é gerado primeiro, para medir o tamanho real.

As duplicatas são corrigidas na geração: a semente de cada janela passa a incluir a célula (recompensa e ρ), mas não a escala. Nenhuma janela se repete entre células, a proporção entre classes continua 1:1, e a Fonte C fica idêntica entre escalas (verificado após a geração). Isso dá ≈ 13.500 negativas distintas por π no teste. Um teste registrado confere por hash, antes do treino, que não há vetores repetidos. Os quatro níveis de π continuam usando as mesmas janelas (só a máscara da Fonte A muda) e não são testes independentes.

**Cenário adicional, "oráculo esparso":** fundo da Fonte B em ×0,1 (≈ 2,4 eventos/dia), com a Fonte A mantida em ×1, cujo fundo não tem âncora empírica. A âncora vem da Tabela 9 de [4], que traz o volume de consultas arbitrárias e computação off-chain de quatro oráculos no Ethereum e no Polygon entre 1º/01 e 30/04/2025. Dividindo por 120 dias, os 8 pares oráculo-rede vão de 0,06 a 36 transações/dia, com mediana, calculada por nós, de ≈ 1 transação/dia. Isso fica abaixo da menor escala testada (×1 = 24 eventos/dia). O ×0,1 fica entre essa mediana e os pares mais ativos (12–36/dia): é uma âncora de ordem de grandeza, não um valor calibrado. O cenário cobre o tipo de oráculo mais plausível para o adversário, um regime que o artigo atual declara não coberto. Ressalva declarada: o fundo não inclui leituras legítimas ligadas à eleição, como as resoluções de mercados de previsão (o Polymarket resolve via UMA [6]), e isso torna o sinal de tempo otimista para o defensor. Custo: < 6 GB e ≈ 2 h.

## 4. Métricas

**Primária:** diferença de PR-AUC entre C7 e a melhor fonte isolada (escolhida na validação), calculada para prevalência de 1% a partir dos pares TPR/FPR do teste; reportada também em 1:1.

**Secundárias:** TPR com FPR = 1% (limiar fixado nas negativas da validação), AUROC, alarmes falsos por 1.000 eleições limpas, recall separado em ativas e inativas, e F1 com limiar 0,5 para continuidade com o v4.

**Incerteza:** IC por bootstrap pareado sobre janelas distintas (B = 2.000), mais a dispersão entre 10 modelos treinados por semente.

Justificativa: o F1 do v4 ficou perto do teto e as diferenças foram mínimas; métricas inadequadas e a falácia da taxa base estão entre as armadilhas de aprendizado de máquina em segurança listadas por Arp et al. [5]. As prevalências baixas são ilustrativas; a FPR de 0,1% é reportada como descritiva (IC largo).

## 5. Critério e regra de interpretação

**Critério (por nível de π; confirmatório: leitura única, referência boa, ×1/×10/×100):** com IC de ΔPR-AUC [L, U] corrigido por Bonferroni nos 4 níveis (98,75%) e δ = 10% da PR-AUC da melhor fonte isolada:
- *superior* se L > 0 e Δ ≥ δ;
- *inferior* se U < 0 e Δ ≤ −δ;
- *equivalente* se o IC está inteiro em (−δ, δ);
- *inconclusivo* caso contrário.

**Regra por escala:** "ajuda" com superior em ≥ 3/4; "não ajuda" com equivalente ou inferior em ≥ 3/4; "misto" caso contrário. Um rótulo por escala, sem rótulo global.

**Secundário e descritivo:** referência ruim, oráculo esparso, braço com um evento por pagamento, Fonte C antiga, split entre cenários (treino em parte das células recompensa×ρ, teste nas demais) e regressão logística como segundo detector — os dois últimos se o cronograma permitir.

**Previsões:** novas, só a partir de cálculos analíticos feitos antes da geração (ver decisão 8). As previsões P1–P7 do artigo atual ficam como foram, num apêndice.

**Registro:** o script de avaliação é commitado antes de gerar os dados; registro externo no OSF, se houver tempo. O critério anterior e seu resultado continuam reportados como foram.

Fica como limitação: atributos de coordenação, M3/CUSUM calibrado, fator Δt, adversário adaptativo e fragmentação (β).

## Decisões propostas, para validação de vocês

Para cada uma: o que é, o que muda e a minha proposta. Todas são parâmetros do código e podem ser ajustadas sem atrasar a implementação.

**1. Efeito mínimo relevante (δ).** É a diferença de PR-AUC abaixo da qual uma vantagem do C7 é considerada irrelevante, mesmo que estatisticamente significativa (no v4, ganhos de 0,003 eram "significativos"). Define a fronteira entre "superior" e "equivalente". *Proposta:* 10% da PR-AUC da melhor fonte isolada; é uma convenção. *Alternativa:* um valor absoluto, que só faria sentido se a escala da PR-AUC fosse conhecida antes de rodar.

**2. Qualidade da referência "ruim" da Fonte C.** A referência boa é calibrada pelo erro publicado de pesquisas (≈ 3,5 pp [2]). A ruim representa pesquisa fraca ou eleição anterior. Quanto pior a referência, mais fraca a Fonte C e mais a integração pode importar. *Proposta:* 2× o erro da boa (≈ 7 pp), uma convenção sem número publicado para a oscilação entre eleições.

**3. Correção para múltiplos testes.** São 4 níveis de π por escala, dependentes entre si. Sem correção, a chance de um falso "superior" aumenta. *Proposta:* ICs de 98,75% (Bonferroni) em vez de 95%. Isso muda o plano de 11/12, que deixava a correção como limitação. Custa poder estatístico, mas é barato de implementar.

**4. Prevalência da métrica primária.** A PR-AUC depende de quão rara é a classe positiva. Em 1:1 ela pouco acrescenta ao AUROC; numa prevalência baixa, pesa a região de FPR baixa, onde um detector real operaria. *Proposta:* 1%, também reportando 1:1. A prevalência real é desconhecida.

**5. Cenário de oráculo esparso.** Fundo da Fonte B em ×0,1 (2,4/dia), com a Fonte A em ×1. Cobre o regime de consultas sob demanda (mediana ≈ 1/dia, calculada a partir de [4]), que o artigo atual declara descoberto. Custa < 6 GB e ≈ 2 h. *Proposta:* incluir, como secundário.

**6. Registro externo (OSF).** O registro atual é interno ao repositório. O OSF dá carimbo de data independente. Custa ≈ meio dia. *Proposta:* sim, se couber em 18–19/12; caso contrário, o commit com o script de avaliação já fixa o critério.

**7. Δt.** A rodada nova usa só Δt = 24 h (a única janela presente nas três escalas no v4; Δt = 0 tem anomalia conhecida). Perde-se o fator Δt. *Proposta:* só 24 h. *Alternativa:* os três valores em ×1, com custo de ≈ 4 h e ≈ 12 GB.

**8. Previsões registradas.** São previsões **novas**, não as P1–P7: estas ficam como foram e vão para um apêndice. As novas saem só de cálculo analítico feito antes de gerar os dados, respondendo à crítica de que as P1–P7 foram escritas após o primeiro teste. Candidatas: (a) AUROC da Fonte B sozinha, na leitura única, entre 0,6 e 0,7 em ×1 e abaixo de 0,6 em ×10 e ×100; (b) ≥ 0,9 no oráculo esparso; (c) queda de ≥ 0,15 no AUROC da Fonte B, do modo antigo para a leitura única, nas mesmas janelas; (d) PR-AUC da Fonte C nova menor que a da antiga. *Proposta:* as quatro, cada uma com a confiança declarada. Nenhuma previsão sobre o veredito do C7, por falta de base analítica.

Se não houver objeção até 18/12, sigo com as propostas acima.

## Cronograma

- 16–18/12: implementação e testes.
- 18–19/12: registro, já com os comentários de vocês.
- 20–31/12: geração e execução.
- 01–10/01: resultados e reescrita.
- Até 15/01: entrega à banca.

## Ajustes propostos após os comentários do co-orientador (15/12) — pendentes de acordo

1. **δ com limite pela margem restante:** δ = min(0,10 · PR-AUC_best; 0,25 · (1 − PR-AUC_best)). Evita que o C7 fique impedido de ser "superior" quando PR-AUC_best > 0,909.
2. **Forma de cálculo da PR-AUC (a métrica não muda):** a PR-AUC com prevalência de 1% é calculada como *average precision* (soma em degraus sobre os limiares, sem interpolação linear, que superestima a área quando há muitos empates), com pesos w₋ = 99·N₊/N₋ nas negativas. A melhor fonte isolada também é escolhida por essa métrica, na validação.
3. **IC confirmatório:** sai do modelo treinado com as 10 sementes juntas, por bootstrap pareado sobre as janelas de teste, estratificado por classe × semente × célula (recompensa × ρ). Os modelos por semente ficam como dispersão descritiva.
4. **κ:** o desvio cai com √(κ+1), então κ_boa ≈ 130 (≈ 3,5 pp em p = 0,2) e κ_ruim ≈ 32 (≈ 7 pp), e não κ_boa/2. A referência é por candidato, a mesma convenção de [2], que mede o erro sobre a fatia de votos, e não sobre a margem.
5. **Previsões:** retirar (d), porque a Fonte C nova deve superar a antiga ao remover a variação de popularidade; a comparação fica descritiva. Alargar (a) para AUROC entre 0,65 e 0,75 em ×1, derivada do atributo implementado (instante do primeiro evento, AUC = 0,5 + 0,5·e^(−λ)). Manter (b): 0,95 analítico no oráculo esparso.
6. **Correção na Seção 1:** o deslocamento do alvo nas janelas ativas do v4 não é "cerca de 0,2". A média é 0,47 (0,13, 0,44 e 0,60 nas recompensas 0,5, 1,0 e 1,5), contra 0,19 nas inativas e 0,08 nas negativas (medido no v4, Δt = 24, semente 1).
7. **Janelas inativas:** como previsto na classe positiva inativa, essas janelas deslocam votos parcialmente. Em média, ≈ 106 dos 500 agentes aderem e votam no alvo sem receber pagamento (deslocamento de 0,19, contra 0,08 nas negativas). A classe continua no desenho, rotulada como positiva, também com a leitura única do oráculo, e o recall nela é reportado à parte.
8. **Escolha de modelagem a declarar:** nas negativas, cerca de 50 agentes não racionais aderem por ruído e votam no alvo (+0,08), embora não haja contrato. Isso torna a Fonte C nova mais difícil (conservador).

## Referências

[1] M. Zhang, R. M. Alvarez e I. Levin, "Election forensics: Using machine learning and synthetic data for possible election anomaly detection," *PLoS ONE*, 2019. doi:10.1371/journal.pone.0223950

[2] H. Shirani-Mehr, D. Rothschild, S. Goel e A. Gelman, "Disentangling bias and variance in election polls," *J. Am. Stat. Assoc.*, vol. 113, n. 522, pp. 607–614, 2018. doi:10.1080/01621459.2018.1448823

[3] W. Jennings e C. Wlezien, "Election polling errors across time and space," *Nat. Hum. Behav.*, vol. 2, n. 4, pp. 276–283, 2018. doi:10.1038/s41562-018-0315-6

[4] C. Finkbeiner e G. Almashaqbeh, "SoK: Blockchain oracles between theory and practice," Cryptology ePrint Archive, 2025/2106. https://eprint.iacr.org/2025/2106

[5] D. Arp et al., "Dos and don'ts of machine learning in computer security," in *Proc. USENIX Security Symp.*, 2022.

[6] Polymarket, "Resolution" (documentação). https://docs.polymarket.com/concepts/resolution
