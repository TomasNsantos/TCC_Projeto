# Registro das análises descritivas — rodada v5

Data: 27/12/2026. Branch `dev`. Complementa `docs/registro_v5.md`, que não muda. É commitado antes de implementar e rodar as duas análises abaixo.

## 1. O que já se sabia ao escrever este arquivo

- O registro de 22/12 previa as duas análises como descritivas, "se houver tempo": split entre cenários e regressão logística como segundo detector. Os detalhes não estavam definidos lá.
- **Os detalhes abaixo foram fixados depois de ver o resultado confirmatório** (23/12): "ajuda" em ×1 e ×10, "não ajuda" em ×100. Nenhuma das duas análises altera esse veredito.
- Também já tinham rodado, e sido vistas, as avaliações descritivas do XGBoost: oráculo esparso, um evento por pagamento e referência ruim (5 cenários × 2 referências). No oráculo esparso, o rótulo foi "ajuda" nas duas referências.
- Para definir o tratamento de valores ausentes, foi gerada uma amostra descartável com a semente 901, fora das sementes de produção (1 a 10), em ×1, ×10 e oráculo esparso. Nela só foram vistos ausentes e estatísticas das features por célula. Nenhuma métrica de detecção foi calculada.
- Na revisão deste arquivo, antes do commit, foram conferidos nas features de produção os ausentes, as colunas constantes e a mediana do primeiro evento da Fonte A. Nenhum resultado das duas análises existia.

## 2. Comum às duas análises

- **Cenários:** leitura única em ×1, ×10 e ×100, Δt = 24 h, referência boa da Fonte C.
- **Dados:** as features da v5 já extraídas, com as partições `train`, `val` e `test` existentes. Todos os níveis de π são treinados juntos, incluindo π = 0, como no confirmatório.
- **Configurações:** C1 a C7, mais C4_legado e C3_antiga, que são só descritivas e nunca entram na escolha da melhor isolada.
- **Métrica:** average precision (AP) com prevalência de 1%, por nível de π.
- **Intervalos:** o mesmo bootstrap pareado do confirmatório (B = 2.000, nível 98,75%, mesma semente e mesmos estratos). São condicionais aos modelos treinados.
- Todas as configurações são reportadas, qualquer que seja o resultado.
- Os arquivos fixados em `docs/registro_v5.md` não são alterados, só importados.

## 3. Split entre cenários

**Pergunta:** o detector reconhece um tipo de ataque que não viu no treino?

**Partições (6 por escala).** Cada uma exclui um nível inteiro de um eixo, isto é, 3 das 9 células:

| Eixo | Nível excluído |
| --- | --- |
| Recompensa | 0,5; 1,0; 1,5 |
| ρ | 0; 0,5; 1 |

**Modelos (XGBoost, mesmos hiperparâmetros do confirmatório):**
- **Fora:** treino e validação só nas 6 células mantidas.
- **Referência:** treino e validação nas 9 células, como no confirmatório.
- **Controle de tamanho:** as 9 células, só com as janelas em que `window_id % 3 != 0` no treino e na validação (cerca de 2/3).

Os três são testados nas mesmas janelas: as de `test` das 3 células excluídas.

**Medidas:**
1. **Queda total:** AP(referência) − AP(fora), por configuração, com IC.
2. **Queda com controle de tamanho:** AP(controle) − AP(fora), com IC. Separa "cenário novo" de "menos dados".
3. **Ganho da integração:** AP(C7) − AP(melhor isolada), nos modelos "fora", com IC. A melhor isolada é a de maior AP **no teste**, entre C1, C2 e C3. Ao lado, o ganho contra a isolada escolhida na validação.
4. TPR e FPR com limiar para FPR de 1%, fixado nas negativas da validação do próprio modelo ("fora": células mantidas; referência: 9 células; controle: 9 células com 2/3 das janelas); recall com limiar 0,5 em ativas e inativas.

**Por que a melhor isolada sai do teste.** Difere da regra confirmatória. Sem a recompensa 0,5, a validação não tem positivas inativas e pode eleger a Fonte A, que não as detecta; isso inflaria o ganho. Escolher no teste favorece a fonte isolada, não o C7.

**Sem rótulo.** Não se aplica δ nem "ajuda/não ajuda": δ depende da AP na validação, que muda com a composição de cada partição.

**Trava.** O modelo de referência, retreinado, precisa reproduzir a `ap_teste` de `secundarias.csv` do confirmatório, por configuração e por π (tolerância 1e-6). Essa comparação usa o teste completo, com as 9 células, e não só as 3 excluídas. Se não reproduzir, a análise para.

**Limites conhecidos antes de rodar:**
- A distribuição das negativas não depende da célula (as janelas são outras, porque a semente inclui a célula). O split testa a generalização para ataques novos, não para eleições legítimas novas.
- As inativas só existem na recompensa 0,5. As partições que excluem 1,0 ou 1,5 testam só ataques ativos; queda pequena nelas pode ser efeito de teto.
- A AP de cada partição é calculada em 3 células e não é comparável à AP da tabela principal.
- O instante central dos pagamentos concentrados é fixo (Δt/2) para todo ρ > 0. Nenhuma feature registra essa hora diretamente, mas o primeiro evento da Fonte A a reflete em parte quando a máscara deixa poucos eventos: em ×1, π = 0,95, nas ativas com recompensa 1,0, a mediana vai de 1 h (ρ = 0) para 10 h (ρ = 1). Como o instante é o mesmo em ρ = 0,5 e ρ = 1, este split não testa um pico em outro horário.
- São só 3 níveis por eixo. Excluir um nível do extremo (recompensa 0,5 ou 1,5; ρ 0 ou 1) é extrapolação; excluir o do meio (recompensa 1,0; ρ 0,5) é interpolação.
- O IC do ganho não inclui a escolha da melhor isolada, feita no mesmo teste. O nível de 98,75% corrige os 4 níveis de π, não as 6 partições.

## 4. Regressão logística

**Pergunta:** a conclusão por escala depende de o detector ser o XGBoost?

**Modelo:** regressão logística com penalização L2, C = 1, solver lbfgs, no máximo 5.000 iterações, tolerância padrão (1e-4), sem busca de hiperparâmetros. Treino só em `train`. A validação serve, como no confirmatório, à escolha da melhor isolada, a δ e aos limiares. Se não convergir, a execução para.

**Pré-processamento, ajustado só no treino:**
1. Valores ausentes: mediana do treino, por coluna.
2. Indicadores de ausência: intervalos entre eventos da Fonte A indefinidos; o mesmo para a Fonte B; bloco de coordenação indefinido. Cada um entra só nas configurações que usam o bloco correspondente. As flags `fonte_a_vazia` e `fonte_b_vazia` já são features.
3. Padronização (média 0, desvio 1).

**Por que indicadores.** Os ausentes não são falhas de medição: são grandezas indefinidas quando há poucos eventos, e a frequência nas positivas ativas difere da das demais janelas. Em ×1 com π = 0,95, os intervalos da Fonte A são indefinidos em 67,3% das negativas, 67,1% das inativas e 0,35% das ativas. Descartar linhas enviesaria o teste, e só imputar apagaria essa informação. O XGBoost já usa os ausentes de forma nativa. Em ×1, ×10 e ×100, o indicador da Fonte B é sempre zero e o da coordenação repete `fonte_a_vazia`; os dois só acrescentam informação no oráculo esparso. São mantidos para que o pré-processamento seja o mesmo em todos os cenários.

**Sem transformação logarítmica.** As contagens e os volumes são assimétricos, e o log foi considerado. Não foi adotado porque a regressão logística não exige preditores simétricos, a literatura diverge sobre transformar só por assimetria, e a transformação seria mais uma escolha sem critério prévio. Ela não será acrescentada depois de ver os resultados. Consequência: o modelo supõe efeito linear na escala original, e um desempenho baixo pode refletir essa suposição.

**Critério:** as mesmas configurações, δ, categorias e regra por escala do confirmatório, com o papel "descritivo".

**Leitura fixada antes de rodar:**
- Mesmo rótulo nos dois detectores, numa escala: a conclusão nessa escala não depende da escolha entre os dois.
- Rótulos diferentes: a conclusão nessa escala fica restrita ao XGBoost, e a diferença é reportada.

**Extra, se houver tempo:** oráculo esparso, só nesta análise. A decisão de rodar depende do cronograma, não dos resultados. Se rodar, é reportado.

## 5. Desvios

Nenhum até este commit.
