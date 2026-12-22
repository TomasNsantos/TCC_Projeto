# Registro prévio — rodada v5

Data: 22/12/2026. Branch `dev`. Este arquivo é commitado antes da geração de qualquer dado de produção da v5. Ele fixa o critério, a regra de interpretação, as previsões e as decisões de implementação. O desenho completo está em `docs/desenho_v5.md`; aqui ficam só o que se compromete e o que foi decidido depois dele.

Código de avaliação e de geração fixado neste registro: commit `26e7fe1` (inclui `src/pipeline/avaliacao_v5.py`, `scripts/avaliar_v5.py` e `scripts/gerar_dataset_v5.py`).

Qualquer mudança depois deste commit é reportada como desvio, com data e motivo, na seção 8. O critério e o resultado do v4 continuam reportados como foram.

## 1. Escopo

**Confirmatório:** leitura única do oráculo, referência boa da Fonte C (σ = 0,035 em p = 0,2), escalas ×1, ×10 e ×100, Δt = 24 h, π ∈ {0,50; 0,75; 0,90; 0,95}, 10 sementes, modelo M2 (XGBoost).

**Descritivo:** referência ruim (σ = 0,07), oráculo esparso (fundo da Fonte B ×0,1, Fonte A ×1), braço com um evento por pagamento (×1), Fonte C antiga, π = 0, FPR = 0,1%, modelos por semente. Se houver tempo: split entre cenários e regressão logística como segundo detector. Nada disso altera o veredito confirmatório.

## 2. Critério e regra de interpretação

- **Métrica primária:** PR-AUC com prevalência de 1%, calculada como *average precision* (soma em degraus), com peso w₋ = 99·N₊/N₋ nas negativas.
- **Comparação:** Δ = AP(C7) − AP(melhor fonte isolada), por nível de π. O C7 inclui as Fontes A, B e C e o bloco de coordenação (τ de Kendall entre A e B, lag e valor da correlação cruzada máxima), que não entra em nenhuma outra configuração de C1 a C7. A melhor isolada é escolhida entre C1 (A), C2 (B) e C3 (C) pela AP na validação.
- **Efeito mínimo:** δ = min(0,10·AP_best; 0,25·(1 − AP_best)), com AP_best da validação. O segundo termo é o menor a partir de AP_best ≈ 0,714. Exemplo: AP_best = 0,90 dá δ = 0,025.
- **Intervalo:** bootstrap percentil pareado, B = 2.000, sobre as janelas de teste, estratificado por classe × semente × célula (recompensa × ρ), nível 98,75% (Bonferroni nos 4 níveis de π), semente do bootstrap fixa.
- **Categorias:** superior se L > 0 e Δ ≥ δ; inferior se U < 0 e Δ ≤ −δ; equivalente se −δ < L e U < δ; inconclusivo nos demais casos.
- **Regra por escala:** "ajuda" com superior em ≥ 3 dos 4 níveis de π; "não ajuda" com equivalente ou inferior em ≥ 3 de 4; "misto" nos demais. Se faltar algum dos 4 níveis de π, a escala sai como "não avaliável". Um rótulo por escala, sem rótulo global e sem correção entre escalas.

**Métricas secundárias (descritivas, não entram no veredito):** AP em 1:1; TPR com FPR = 1%; AUROC; alarmes falsos por 1.000 eleições limpas; recall separado em positivas ativas e inativas; F1 com limiar 0,5, para continuidade com o v4.

## 3. Decisões de implementação tomadas depois do desenho

1. δ calculado na validação, pela mesma razão que a melhor isolada é escolhida lá: nenhum limiar do critério depende dos dados de teste.
2. Melhor fonte isolada escolhida separadamente em cada nível de π.
3. Limiar de FPR = 1% fixado nas negativas da validação, por configuração e por π.
4. Um único modelo por configuração, treinado com todos os π juntos, como no v4. Isso inclui π = 0: ele fica fora do critério, mas entra no treino e por isso influencia os modelos avaliados. Os hiperparâmetros e a parada antecipada são os do v4.
5. Portão de duplicatas antes do treino, por nível de π (seção 5).
6. κ calibrado em p = 0,2: κ = p(1 − p)/σ² − 1, o que dá κ ≈ 129,6 (boa) e κ ≈ 31,7 (ruim).
7. As referências boa e ruim usam a mesma semente; seus erros ficam correlacionados (≈ 0,92). A comparação entre elas é pareada, não independente.
8. A saída só é marcada "confirmatória" com todos os parâmetros deste registro, a grade completa e o código commitado; nos outros casos é "descritiva", com os motivos.

## 4. Previsões analíticas

Feitas antes de gerar os dados, a partir do atributo implementado, e não de resultados.

**Derivação.** Na leitura única, a Fonte B de uma janela positiva tem exatamente uma leitura do contrato, no instante U(0, min(1 h, primeiro pagamento)), mais o fundo. As features da Fonte B são calculadas em intervalos de 1 h, então o offset do primeiro evento de toda positiva é o intervalo 0. Numa negativa, o fundo é Poisson com taxa λ eventos por hora, e o intervalo 0 tem evento com probabilidade 1 − e^(−λ). Contando empates como 1/2:

AUC(offset) = e^(−λ) · 1 + (1 − e^(−λ)) · 0,5 = 0,5 + 0,5·e^(−λ).

Com λ = 1/h em ×1 (24 eventos/dia), 0,1/h no oráculo esparso e 10/h em ×10: 0,68, 0,95 e ≈ 0,50. A contagem difere em um único evento e acrescenta pouco.

**Conferência por simulação** (`scripts/conferir_previsoes_v5.py`, 24.000 janelas por classe). Uma simulação independente do gerador, só com fundo Poisson mais a leitura na primeira hora e um classificador de árvores com boosting sobre as features da Fonte B, deu AUROC de ≈ 0,69 (×1), ≈ 0,95 (×0,1) e ≈ 0,51 (×10 e ×100). A semente é fixa; a terceira casa pode mudar com a versão das bibliotecas. Nenhum dado da v5 foi usado.

**Modo por desembolso.** Só as positivas ativas têm eventos do contrato (≈ 295 por janela), e a contagem as separa quase perfeitamente das negativas. As inativas não têm nenhum evento e ficam indistinguíveis das negativas na Fonte B. Se f é a fração de ativas entre as positivas, AUC ≈ f + 0,5·(1 − f). No teste do v4 com Δt = 24, f = 0,788, o que dá ≈ 0,89. Esse f vem de dados do v4, já conhecidos. A queda esperada em (c) é de ≈ 0,89 − 0,69 = 0,20.

| Previsão | Valor esperado | Acerto se | Confiança |
| --- | --- | --- | --- |
| **(a)** AUROC de C2 (só Fonte B), leitura única | ≈ 0,69 em ×1; ≈ 0,5 em ×10 e ×100 | entre 0,65 e 0,75 em ×1, e abaixo de 0,60 em ×10 e em ×100 | 90% |
| **(b)** AUROC de C2, oráculo esparso | ≈ 0,95 | ≥ 0,90 | 95% |
| **(c)** Queda do AUROC de C2, do modo por desembolso para a leitura única, mesmas janelas, ×1 | ≈ 0,20 | ≥ 0,15 | 85% |

As confianças são julgamentos do autor, não probabilidades calculadas. Cada previsão é conferida pela estimativa pontual do AUROC no teste, com ativas e inativas juntas como positivas. A Fonte B não depende de π. Se os valores diferirem entre níveis de π, vale a média dos quatro. Essa média e a diferença em (c) são calculadas a partir de `secundarias.csv`.

A previsão (d) do desenho foi retirada (ver ajuste 5 do desenho). Não há previsão sobre o veredito do C7, por falta de base analítica.

## 5. Geração, sementes, duplicatas e splits

**Geração.** Duas camadas, como no v4: um modelo baseado em agentes (Mesa; 500 eleitores, 5 candidatos, 5 seções), com popularidade por janela p ~ Dirichlet(α = 1), e uma cópula de Clayton, que acopla os eventos da Fonte B aos pagamentos no modo por desembolso. Na leitura única, o evento do contrato na Fonte B não vem da cópula: é a leitura uniforme descrita na seção 4. O tráfego de fundo é o mesmo nas duas classes. A fundamentação com a literatura vai no texto do TCC/artigo.

**Sementes.** A semente de cada janela é derivada de (semente, classe, índice da recompensa, índice de ρ), e não da escala. Assim, nenhuma janela se repete entre células, e as mesmas janelas aparecem nas três escalas, o que deixa a comparação entre escalas pareada. No v4, a célula não entrava na semente, e janelas idênticas se repetiam entre células. A v5 usa 10 sementes. O v4 usava 5 em ×1, e só 2 na comparação entre escalas. A Fonte C deve ser idêntica entre as escalas; isso será conferido por um script próprio, escrito depois deste registro, antes da avaliação de ×10 e ×100. Ele não altera os arquivos fixados no topo.

**Portão de duplicatas.** Roda antes do treino, por nível de π, sobre um hash das features do C7. Interrompe a avaliação se houver: `window_id` repetido; vetor repetido no teste dentro do mesmo π; janelas distintas do teste com vetores iguais, em qualquer π; ou vetor do teste presente no treino. Um vetor do teste presente na validação é só reportado. A mesma janela repetida entre níveis de π é esperada (π só muda a máscara da Fonte A) e também só é reportada; por isso os níveis de π não são testes independentes.

**Splits.** 70/15/15 (treino, validação, teste) por `window_id`, dentro de cada arquivo e classe. As janelas são episódios independentes, cada uma com sua semente; o `window_id` serve só como critério determinístico e reprodutível, e não como ordem no tempo. Isso dá cerca de 13.500 negativas distintas no teste por nível de π.

## 6. Limitações declaradas antes de rodar

- O fundo da Fonte B não inclui leituras legítimas ligadas à eleição, o que torna o sinal de tempo otimista para o defensor.
- Na leitura única, a leitura do contrato cai sempre na primeira hora, então toda positiva tem o primeiro evento da Fonte B no intervalo 0. Uma janela com o primeiro evento depois disso, ou sem Fonte B, é com certeza negativa. O sinal é mais forte quanto mais esparso o fundo: em teoria, só cerca de 63% das negativas em ×1 e 9,5% no oráculo esparso têm evento na primeira hora.
- No oráculo esparso, a Fonte B fica vazia em cerca de 9% das negativas.
- A referência simulada não tem viés sistemático, ao contrário de pesquisas reais.
- O deslocamento do alvo depende de K = 2,0, fixado sem calibração.
- Nas negativas, cerca de 50 agentes não racionais votam no alvo por ruído (+0,08), o que torna a Fonte C nova mais difícil.
- As janelas positivas inativas deslocam votos sem pagamento; continuam positivas, com recall reportado à parte.
- Se AP_best = 1, δ = 0 e "equivalente" fica impossível.
- Ficam fora: atributos novos de coordenação (além do bloco já incluído no C7), M3, fator Δt, adversário adaptativo e fragmentação (β).

## 7. Ordem de execução

×1 com leitura única (medir tamanho e tempo), ×10, ×100, braço por desembolso (×1), oráculo esparso. Para cada cenário: features, depois `avaliar_v5`.

## 8. Desvios

Nenhum até este commit.
