# Registro prévio — sensibilidade à escala do tráfego de fundo

Escrito e commitado ANTES de qualquer geração, extração de features ou treino das escalas ×10 e ×100. Não é editado depois dos resultados; correções entram em seção de errata datada, como nos registros anteriores.

## Motivação
As taxas do tráfego de fundo (`taxa_fonte_a`, `volume_medio_fonte_a`, `taxa_fonte_b`) são placeholders não calibrados, iguais aos do v3. A escala sinal/fundo determina o quão separáveis são as classes e, por isso, condiciona λ*(π), C_min e a leitura do critério §5.4.5 (PLANO, questão aberta de 19/10/2026). O M3 não existe e fica como trabalho futuro; esta análise de sensibilidade o substitui como extensão do v4.

## Desenho
- Escalas M ∈ {1, 10, 100}. M=1 é o v4 existente; M=10 e M=100 multiplicam `taxa_fonte_a` e `taxa_fonte_b` por M, nas duas classes e na superposição de fundo da positiva.
- O volume por evento NÃO foi variado: `volume_medio_fonte_a` permanece 1,0 em todas as escalas. A escala atua sobre o número de eventos de fundo, não sobre o volume de cada evento.
- Grid: seeds 1 e 2, todos os níveis dos demais fatores do v4: π ∈ {0,00; 0,50; 0,75; 0,90; 0,95}, Δt ∈ {0; 2; 24} h, recompensa ∈ {0,5; 1,0; 1,5}, ρ ∈ {0,0; 0,5; 1,0}, g = pool, β = 1. O ×10 usa os 270 arquivos (1000 janelas por classe). O ×100 é gerado apenas com Δt = 24 h (90 arquivos: 5 π × 3 recompensas × 3 ρ × 2 seeds), como desenho primário.
- Justificativa de restringir o ×100 a Δt = 24 h, baseada só na estimativa analítica do Anexo A (sem nenhum resultado de detecção): Δt = 0 e Δt = 24 têm as mesmas contagens de fundo (janela de fundo de 24 h nos dois), e em Δt = 2 a contagem de Fonte B mantém AUC estimado de 1,000 mesmo em ×100. Nem Δt = 0 nem Δt = 2 são gerados em ×100. A igualdade entre Δt = 0 e Δt = 24 é de contagens de fundo, não de comportamento dos modelos; a anomalia do M1 em Δt = 0 está registrada e não explicada.
- O ×100 é um teste de estresse: está acima da faixa de um feed único (intervalo ΔC de 5 min a 24 h no Chainlink OCR, valor informado pelo autor e a conferir na documentação, que dá até cerca de 288 atualizações por janela de 24 h). Ver a subseção de âncoras na literatura abaixo para a leitura das escalas frente a contagens medidas em mainnets.
- O ×100 começa por um piloto de poucos arquivos, antes do grid, para medir tempo, disco e memória. Os dados brutos (.h5) do ×100 podem ser apagados depois do congelamento (features, tabelas de manipulação e saídas da ablação gravadas); ficam preservados `METADATA.json`, o manifesto, as features e as saídas.
- Inalterados: confundidores (a) e (b) ligados (α_popularidade = 1,0; superposição de fundo na positiva), τ_Kendall = 0,6, K de resultado, limiar de decisão, hiperparâmetros e split.
- Base M=1: cópia filtrada do v4 (seeds 1 e 2), sem alterar nem regenerar o original. Cada escala nova é gerada em pasta própria; v3 e v4 não são sobrescritos.
- Fora de escopo: variação de β (robustez de β), variação de g, mais de 2 seeds, variação do volume por evento, calibração das taxas, escalas acima de ×100, Δt = 0 e Δt = 2 em ×100.

### Âncoras na literatura para a escala do fundo da Fonte B
As taxas de fundo continuam placeholders; não há calibração. Como referência de ordem de grandeza, Finkbeiner & Almashaqbeh (SoK: Blockchain Oracles Between Theory and Practice, preprint) coletaram transações para os contratos de oráculos em mainnets: feeds de leitura imediata em 9–16/04/2025 (Tab. 8, p. 22; resumo na p. 13) e consultas arbitrárias em 01/01–30/04/2025 (Tab. 9, p. 22). Os números de feeds por oráculo estão na Tab. 7 (p. 21). Dividindo por feeds e por dias (cálculo do autor, assumindo 7 dias e feeds homogêneos; com 8 dias (9–16/04 inclusive) os valores caem ≈ 12%), obtêm-se médias grosseiras:
- Chainlink/Ethereum: 11.779 tx em 142 feeds, ≈ 12 por feed por dia (≈ 0,5× o fundo de B do ×1, que é ≈ 24 eventos por janela de 24 h);
- Orcfax/Cardano: 4.275 tx em 20 feeds, ≈ 30 por feed por dia (≈ 1,3×);
- Chainlink/Polygon: 695.729 tx em 164 feeds, ≈ 606 por feed por dia (≈ 25×); o paper relata feeds com heartbeat de até 30 s (p. 21);
- todos os oráculos medidos na Ethereum, somados: 16.983 tx (p. 13), ≈ 2.400 por dia (≈ 100×);
- consultas arbitrárias (tipo de oráculo mais próximo do usado pelo adversário do TCC): de ≈ 0,06 a ≈ 36 por dia por par oráculo/rede (Tab. 9, 120 dias; mínimo Witnet/Ethereum, 7 tx; máximo Tellor/Ethereum, 4.373 tx; mediana ≈ 1 por dia), ou seja, ≈ 0,002× a ≈ 1,5×; cinco das oito células ficam em ≤ ≈ 1 por dia (≈ 0,04×).

Leitura: ×10 e ×100 correspondem à faixa de feeds de alta frequência até o agregado de uma chain, e não apenas a um teste de estresse. Para oráculos de consulta sob demanda, o regime provável é ≤ ×1, onde a detecção tende a ser mais fácil; isso é declarado como limitação (um oráculo dedicado à eleição teria fundo menor que ×1).

Ressalvas: as contagens são de transações para o contrato do oráculo, não de uso por dApps; a janela de feeds é de 7 a 8 dias; o texto do A.3.2 (p. 22) cita 2.204 e 3.407 transações para Tellor/Ethereum e Witnet/Polygon, em desacordo com a Tab. 9 (4.373 e 1.465) e com a Introdução; usa-se a Tab. 9. Estes números não foram usados para escolher as escalas {1, 10, 100}, que foram fixadas pela análise de contagem do Anexo A.

## Modelos e critério
- M2 (XGBoost) com as configurações C1–C7 (C1=A, C2=B, C3=C, C4=A+B, C5=A+C, C6=B+C, C7=A+B+C+cruzadas), `scripts/ablacao_c1_c7_m2.py` sem alteração: mesmo split por `window_id` (70/15/15 dentro de cada arquivo), mesmos hiperparâmetros, early stopping, limiar 0,5.
- Critério §5.4.5 aplicado separadamente em cada escala, como no registro do v4 (no ×100, sobre Δt = 24 apenas): C7 contra a melhor isolada (C1, C2 ou C3, escolhida pelo maior F1 no teste), McNemar exato bilateral pareado por janela, pooling por π sobre Δt (quando houver mais de um), recompensa, ρ e seeds, todas as positivas (ativas e inativas) contra as negativas. Atendido na escala se C7 tem F1 estritamente maior e p < 0,05 em pelo menos 3 dos 4 níveis de π do critério (0,50; 0,75; 0,90; 0,95). π = 0,00 é referência, reportado à parte.
- A comparação entre escalas é reportada restrita a Δt = 24 h nas três escalas (×1, ×10 e ×100). Para ×1 e ×10, o critério sobre todos os Δt (como no v4) é reportado além disso, como descritivo.
- Comparações: 3 escalas × 4 níveis de π = 12 testes de McNemar na comparação entre escalas (Δt = 24), não independentes entre si (os níveis de π compartilham as mesmas janelas e, em parte, as mesmas predições, e as escalas compartilham a mesma semente de Fase 1). Os testes adicionais de ×1 e ×10 sobre todos os Δt também entram sem correção para múltiplas comparações; a regra ≥ 3/4 por escala é proteção parcial.
- Regra de interpretação, fixada antes dos resultados:
  - C7 supera a melhor isolada pelo critério em alguma escala (e não em outra): o resultado depende da escala.
  - C7 não supera em nenhuma das escalas testadas: o resultado é robusto às escalas testadas (M ∈ {1, 10, 100}), sem extrapolar para outras.
  - Resultado misto (por exemplo, atendido em um subconjunto de π dentro de uma escala, ou direção diferente entre estratos): reportado como está, sem agregar em um veredito único.
- M1 (CUSUM, k = 0,5, h = 5,0, valores não calibrados) entra como análise descritiva secundária. Não participa do critério §5.4.5. A anomalia de M1 em Δt = 0 é conhecida e não está explicada; os resultados de M1 em Δt = 0 serão lidos com essa ressalva e nenhuma conclusão depende deles.

## Métricas
- Por (configuração × π × escala): F1, precisão, recall, FPR, AUROC; ΔF1 = F1(C7) − F1(melhor isolada), pares discordantes b e c, p-valor.
- Fração de janelas do teste com vetor de features idêntico a outra; sensibilidade por deduplicação reportada ao lado do critério, sem substituí-lo, e também por escala, porque a duplicação vem de janelas replicadas entre células.
- Estratos descritivos, sem p-valores: recompensa = 0,5 e recompensa ≥ 1,0; subgrupos positiva_ativa e positiva_inativa (recall nas inativas incluído).
- Checagem de manipulação da escala: contagem média e desvio de eventos por janela em Fonte A e em Fonte B, por classe (negativa, positiva_ativa, positiva_inativa) e por escala; AUC univariada de contagem (eventos de A, de B e A+B) entre negativas e ativas, medida nos dados gerados e comparada com a estimativa analítica do Anexo A, por Δt e recompensa (no ×100, só Δt = 24).
- Checagem de invariância: invariante significa idêntico janela a janela, para o mesmo (seed, window_id, recompensa), em `fonte_c_media` e em `contrato_ativado`, comparado contra o v4 (os demais metadados do modelo, como `popularidade_alvo`, são conferidos da mesma forma, sem entrar na definição). Esperado porque a Fase 1 usa o RNG do `ElectionModel` e o fundo usa sementes distintas. As contagens de fundo de A e B são invariantes apenas em distribuição. Falha é investigada e reportada, não corrigida por ajuste de parâmetro.
- M1 (descritivo): precisão, recall, F1 e FPR por (Δt, recompensa, π) e subgrupo, base M=1 sobre as mesmas seeds.

## Limitações declaradas
- A estimativa do Anexo A assume sinal constante (a contagem do contrato em janelas ativas não muda com M) e fundo aditivo e independente, reamostrado das janelas negativas observadas do v4 na mesma célula Δt × π (o que já incorpora o mascaramento de π em Fonte A). Não é uma geração com o gerador, e o AUC medido pode divergir dela.
- Faixa acima de ×100 fica fora. Pela aproximação normal ajustada ao ponto estimado, o AUC de Fonte B só perde poder real com M ≳ 150 em recompensa = 0,5 e M ≳ 1000 em recompensa ≥ 1,0; esses valores ficam fora do escopo por custo de disco e de memória (risco de falta de memória já observado no V3 do confundidor (b) em m = 10000). Consequentemente, a conclusão "robusto às escalas testadas" não se estende a escalas maiores.
- Um oráculo dedicado à eleição teria tráfego de fundo menor que ×1; as escalas ×10 e ×100 representam fundo maior que o do v4, e nenhuma escala testada representa um fundo menor que ×1.
- As escalas ×10 e ×100 não alteram as janelas positivas inativas, que não têm sinal próprio; a escala só pode mudar a separabilidade das janelas ativas.

## Previsões (escritas pelo autor ANTES da geração, após o Anexo A)
Escritas após o Anexo A e após a leitura das tabelas do v4; P1 a P6 são informadas por
eles, e P7 pela leitura do gerador. Nenhuma é cega. Nenhuma saída de ×10 ou ×100
(inclusive do piloto) foi vista antes de escrevê-las. O rascunho foi redigido com apoio
do Claude; revisado e assumido pelo autor. Confiança = probabilidade de o valor real
cair na faixa indicada. Base ×1 para comparação: subconjunto Δt = 24 do v4 (a
calcular); valores do v4 pooled entre parênteses.

- P1 — Contagem média de fundo em B (negativas, Δt = 24): ×10 ≈ 240 (desvio ≈ 15);
  ×100 ≈ 2.400 (desvio ≈ 49), a partir de ≈ 24 por janela no ×1 e dispersão próxima de
  Poisson (17,9% das negativas do v4 com B < 20 contra 18,0% esperado). Ativas (pool de
  recompensas, sinal constante): ×10 ≈ 533; ×100 ≈ 2.690. AUC de contagem medido a
  ±0,03 do Anexo A: B ≈ 1,000 em ×10; em ×100, B ≈ 0,94 (0,93–0,95) em r = 0,5 e
  1,000 em r ≥ 1,0. Confiança: 80% (médias); 65% (AUC). Erro provável se o fundo for
  superdisperso ou não aditivo. Improvável: B < 0,90 em ×100 com r = 0,5.

- P2 — F1 pooled da melhor isolada (C2, em ≥ 3 de 4 π): ×10 ≈ 0,87–0,88 (v4: 0,878;
  teto 0,881 com FP = 0); ×100 ≈ 0,80–0,86, porque o recall das ativas de r = 0,5 cai
  com o limiar 0,5. F1 de C7: ×10 ≈ 0,87–0,88; ×100 ≈ 0,84–0,88. Confiança: 75% (×10);
  40% (×100). Improvável: F1 > 0,885 em qualquer escala; ×10 abaixo de 0,86.

- P3 — ΔF1 (C7 − melhor isolada), pooled: ×10 entre −0,003 e +0,001 (sinal provável
  negativo, como no ×1: −0,001 a −0,002); ×100 entre +0,01 e +0,05. Por estrato em
  ×100: r = 0,5 entre +0,03 e +0,15; r ≥ 1,0 entre −0,003 e 0 (B continua perfeita).
  Em ×10: r = 0,5 ≈ +0,002 a +0,003; r ≥ 1,0 ≈ −0,002 a −0,003. Confiança: 70% (×10);
  40% (×100). Improvável: ΔF1 > +0,01 em ×10; ΔF1 negativo em ×100 com r = 0,5.

- P4 — Critério §5.4.5: ×10 NÃO atendido (85%). ×100: atendido em ≥ 3 de 4 π: 50%;
  não atendido: 40%; misto: 10%. Os 4 testes compartilham B e C (idênticas entre π);
  só A varia, então tendem a passar ou falhar juntos. Risco: n pequeno em ×100
  (≈ 5.400 linhas de teste por π) e n efetivo ainda menor, porque a duplicação vem de
  janelas replicadas entre células. Se o critério for atendido em ×100, é possível que
  a sensibilidade por deduplicação não o confirme; ambos serão reportados lado a lado.
  Qualquer resultado será reportado como está.

- P5 — Base ×1 (v4 pooled sobre Δt, 5 seeds; Δt = 24 com seeds 1–2 não consultado):
  C3 é a pior isolada em 4/4 níveis de π (F1 0,787, FPR 0,107, constante em π),
  contra C1 0,869–0,878 e C2 0,878. Previsão: em ×10, C3 continua a pior em 4/4 π
  (65%); em ×100, C1 cai abaixo de C3 em π ≥ 0,90 (55%) e C2 segue a melhor isolada.
  A ordem entre C1 e C3 inverte quando o F1 de C1 cai abaixo do de C3 (A mascarada
  por π e fundo maior). C3 não depende de M, então só C1 e C2 se movem.

- P6 — Recall das inativas (C7, pooled): ≈ 1–3% em ×10 (v4: C7 = 1,7%, derivado do F1 do
subgrupo e do FPR; 1,6–1,7% por π; intervalo do M2 reportado: 0,4–2,3%); ≈ 0,5–4% em
×100. Direção possível em ×100: mais FP no fundo alto inflam o recall por acaso.
Confiança: 75% (×10); 55% (×100). Improvável: > 10% em qualquer escala.

- P7 — `contrato_ativado` e Fonte C: idênticos janela a janela entre escalas, para o
  mesmo (seed, window_id, recompensa). Confiança: 90%. Base: leitura do gerador
  (model.rng consumido por inteiro antes do fundo; fundos com seeds locais derivadas
  depois; contrato_ativado sem sorteio) e dados do v4 (idênticos entre Δt, π e ρ).
  Condição: o script de escala não embute M na derivação das seeds (conferido no diff do
  script). Isso não testa M; a verificação direta é feita no piloto e na checagem de
  invariância. Falha é investigada e reportada, não corrigida por ajuste.

## Regras
Nenhum parâmetro (α, K, H, taxas além do fator de escala declarado, limiar de decisão, hiperparâmetros) é ajustado em função do resultado. Todos os resultados são reportados, favoráveis ou não. Falha em qualquer checagem de integridade ou de invariância é investigada e reportada, não corrigida por ajuste de parâmetro. Saídas em `output/dataset_producao_v4_escala{10,100}`, `output/features_agregadas_v4_escala{10,100}` e `output/ablacao_v4_escala{10,100}`.

## Anexo A — estimativa analítica do AUC de contagem (estimativa anterior à geração, não é resultado)
Calculada em 23/10/2026 sobre `output/features_agregadas_v4`, antes de qualquer geração das escalas novas. Método: para cada célula (Δt, π), o fundo extra de escala M é a soma de M−1 sorteios com reposição de janelas negativas da mesma célula; a negativa em escala M é uma janela negativa mais M−1 sorteios, a ativa em escala M é a ativa observada mais M−1 sorteios (sinal constante); A e B vêm da mesma janela sorteada e A+B é a soma das contagens. AUC entre negativas e positivas ativas, agregado sobre os 5 níveis de π. Δt = 0 e Δt = 24 coincidem (janela de fundo de 24 h nos dois).

| Δt | Recompensa | A: M=1 / 10 / 100 | B: M=1 / 10 / 100 | A+B: M=1 / 10 / 100 |
|---|---|---|---|---|
| 0 e 24 | 0,5 | 0,842 / 0,597 / 0,556 | 1,000 / 1,000 / 0,937 | 1,000 / 0,854 / 0,611 |
| 0 e 24 | 1,0 | 0,943 / 0,694 / 0,587 | 1,000 / 1,000 / 1,000 | 1,000 / 0,999 / 0,649 |
| 0 e 24 | 1,5 | 0,968 / 0,735 / 0,593 | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 0,679 |
| 2 | 0,5 | 0,994 / 0,862 / 0,602 | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 0,882 |
| 2 | 1,0 | 1,000 / 0,957 / 0,721 | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 1,000 |
| 2 | 1,5 | 1,000 / 0,978 / 0,749 | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 1,000 |

O ×100 só é gerado em Δt = 24; as linhas de Δt = 0 e Δt = 2 servem à justificativa acima e às escalas ×1 e ×10. Observação: o agregado sobre π mistura níveis de π, e o mascaramento de Fonte A por π rebaixa o AUC de A mesmo em M = 1. Dentro de cada π (Δt = 24), o AUC estimado de Fonte B em M = 100 é 0,937–0,941 em recompensa = 0,5 e 1,000 em recompensa ≥ 1,0; o de A tem mínimo 0,644 (recompensa = 0,5, π = 0,95). O A+B agregado em ×100 (Δt = 24: 0,611 / 0,649 / 0,679 para recompensa = 0,5 / 1,0 / 1,5) é menor que o A+B por π por efeito do pooling de π, não por erro de cálculo: Fonte A é mascarada por π, então as negativas em π = 0,00 (≈4.790 eventos de A+B em ×100) superam em contagem as ativas em π = 0,95 (≈2.630), e a soma A+B misturada entre níveis de π perde poder. Por π, o A+B em ×100 (Δt = 24) é 0,984 / 0,973 / 0,959 / 0,947 / 0,942 em recompensa = 0,5 (π = 0,00; 0,50; 0,75; 0,90; 0,95) e 1,000 em recompensa ≥ 1,0; o mínimo por π é ≈ 0,94. As estimativas por reamostragem variam cerca de ±0,003 entre execuções (o mínimo por π saiu 0,944 em uma e 0,942 em outra). O AUC agregado de Fonte B isolada em ×100 é 0,937 (recompensa = 0,5; 0,937 na tabela, 0,938 em nova reamostragem) e 1,000 (recompensa ≥ 1,0).
