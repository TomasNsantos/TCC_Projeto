# Comparação v3 vs v4

Documento descritivo. Fatos separados de hipóteses; hipóteses marcadas
"não testada". Números do v3 vêm só de `CLAUDE.md` e de
`docs/consolidacao_dia8_semana9-10.md`; o que não está nessas fontes consta
como "não localizado". Números do v4 vêm de `output/logs/*.txt`, exceto onde
indicado.

## 1. O que mudou do v3 para o v4 (gerador)

| Item | v3 | v4 |
|---|---|---|
| Popularidade de candidatos | voto de base uniforme | Dirichlet por janela, α=1,0 (`alpha_popularidade`) |
| Tráfego de fundo | só na classe negativa | nas duas classes, ativas e inativas (`superpor_trafego_fundo_positiva=True`) |
| Seeds | 2 | 5 (`SEEDS_PRODUCAO_V4`) |
| π | 5 níveis incluindo 0,00 | 5 níveis; π=0,00 é referência, fora da contagem do critério §5.4.5 |
| Arquivos / janelas | 270 / 540.000 | 675 / 1.350.000 |
| Janelas por grupo | inativas: 81.405; ativas: não localizado | 675.000 negativas, 528.750 positivas ativas, 146.250 positivas inativas |

Não mudaram: K, H do CUSUM, `taxa_fonte_a`/`volume_medio_fonte_a`/`taxa_fonte_b`,
`tau_kendall`, hiperparâmetros do XGBoost, limiar de decisão (0,5).

## 2. Tabela v3 vs v4

| Medida | v3 | v4 |
|---|---|---|
| M1, ativa, recall | 1,0 | 1,0 em todos os estratos |
| M1, FPR, Δt∈{0; 24} | 0,126 a 0,239 | 0,1156 a 0,2206 |
| M1, FPR, Δt=2 | 0,0015 a 0,01 | 0,0012 a 0,0086 |
| M1, inativa, recall | vp=0 em todos os estratos | Δt=0: 0,0 a 0,0055; Δt=2: 0,0015 a 0,0111; Δt=24: 0,119 a 0,232 (r=0,5) |
| M1, Δt=0 vs Δt=24 | métricas idênticas | diferentes na inativa (ver §4) |
| M2 (C7), ativa | F1, AUROC, precisão, recall = 1,000 em todo π | F1 0,9767 a 0,9967; AUROC 1,000; recall 1,000 |
| M2 (C7), inativa | não localizado | AUROC 0,7837 a 0,7901; recall 0,0042 a 0,0230 (r=0,5) |
| SHAP agregado, 1ª feature | fonte_c_media 6,898890 | fonte_b_n_eventos_total 4,747913 |
| SHAP agregado, 2ª feature | fonte_b_n_eventos_total 0,952816 | fonte_c_media 2,463168 |
| SHAP, coordenação (τ_Kendall, correlação cruzada, lag) | 0,000000 | 0,000000 |
| Features com SHAP = 0 | 13 de 26 | 13 de 26 (log, ranking agregado) |
| C4 (A+B, sem Fonte C), SHAP | fonte_b_n_eventos_total 10,260477; fonte_a_n_eventos_total 2,003586 | fonte_b_n_eventos_total 2,988407 (C4 antigo, 21 colunas) |
| C4, ativa | precisão em Δt=2 cai de 0,933 (π=0,00) a 0,491 (π=0,95), r=0,5 | F1 0,9837 a 1,000; AUROC 1,000 |
| C4, inativa | não localizado | AUROC 0,465 a 0,498; recall 0,0 a 0,0105 |
| §5.4.5 | não avaliado (ablação C1–C7 inexistente) | NÃO ATENDIDO (ver §3) |

## 3. Achados do v4 (fatos)

**M2 (XGBoost, todas as 26 features, split intra-cenário 70/15/15).**
positiva_ativa: F1 0,9767 a 0,9967, AUROC 1,000, recall 1,000.
positiva_inativa (só existe em recompensa=0,5): AUROC ≈0,785, recall ≈0,02
(0,0042 a 0,0230). SHAP: fonte_b_n_eventos_total 4,75, fonte_c_media 2,46;
τ_Kendall, correlação cruzada máxima e lag em 0,000 no modelo completo.

**C4 do script antigo (A+B+cruzadas, 21 colunas).** Ativa: F1 0,9837 a 1,000.
Inativa: AUROC ≈0,48.

**M1 (CUSUM).** Ativa: recall 1,0. Inativa: recall ≈ FPR em Δt=2 e Δt=24 (por
exemplo π=0,00, r=0,5: Δt=24 recall 0,1188 e FPR 0,1156; Δt=2 recall 0,0015
e FPR 0,0018).

**§5.4.5 (ablação C1–C7, M2, leitura A: todas as positivas vs negativas).**
NÃO ATENDIDO em 4 de 4 níveis de π avaliados. Melhor isolada: C2 nos 4 níveis.

| π | F1 C7 | F1 C2 | ΔF1 (C7−C2) | b | c | p (exato) |
|---|---|---|---|---|---|---|
| 0,50 | 0,877156 | 0,878274 | −0,0011 | 195 | 249 | 0,0118 |
| 0,75 | 0,877156 | 0,878274 | −0,0011 | 195 | 249 | 0,0118 |
| 0,90 | 0,877156 | 0,878274 | −0,0011 | 195 | 249 | 0,0118 |
| 0,95 | 0,876631 | 0,878274 | −0,0016 | 192 | 267 | 0,0005 |

- p<0,05 ocorre com C7 abaixo da melhor isolada; a regra exige F1 estritamente maior.
- Sensibilidade por deduplicação (fora do critério): ΔF1 de −0,00002 a −0,0001, p de 0,76 a 1,00; também NÃO ATENDIDO.
- Previsão do registro prévio para r≥1,0 (|ΔF1|<0,02): observado |ΔF1| de 0,002 a 0,003. Confirmada.
- C3 isolada: F1 0,787 (FPR 0,107); não foi a melhor isolada.

**Checagens (só leitura).** Origem dos itens com asterisco: reportados pelo
autor, sem log persistido nas fontes consultadas.
- Fundo simétrico entre negativa e inativa*: média 23,9 vs 24,1 eventos em Δt=0/24; ≈2,0 em Δt=2; fração vazia na Fonte A em Δt=2: 14,2% vs 12,8%.
- Taxas de NaN em IET equivalentes entre as duas classes*.
- 0 de 21.510 inativas do teste têm vetor de 26 features idêntico ao de alguma negativa do teste.
- Vazamento treino→teste de vetores idênticos: 0% em todos os grupos e π (log da ablação).

**Escala sinal/fundo*.** Ativa ≈131 eventos/janela contra ≈24 de fundo
(Δt=0/24) e ≈110 contra ≈2 (Δt=2). A/B são quase separáveis nas janelas
ativas. Os valores de taxa são placeholders; questão aberta, não bloqueio.

## 4. Limitações e perguntas abertas

- ~75% das linhas do teste (152.524 de 202.500) têm vetor de features duplicado (100% das negativas e das inativas); os p-valores do critério estão inflados.
- Divisão intra-cenário: janelas do mesmo cenário aparecem em treino e teste.
- Os 4 níveis de π do critério não são independentes: Fonte B não é mascarada por π, e os resultados de C2 e C7 coincidem em π=0,50, 0,75 e 0,90.
- Só o M2 foi avaliado; M1 não usa features e M3 não existe.
- M1, inativa, r=0,5, π=0,00: recall 0,0003 em Δt=0 contra 0,119 em Δt=24, sem explicação. As features agregadas são idênticas entre Δt=0 e Δt=24. Hipótese não testada: diferença na etapa de binning/CUSUM.
- AUROC de C7 (≈0,955) maior que a da melhor isolada (≈0,89), com F1 equivalente em limiar 0,5: observação exploratória pós-hoc, não é o critério registrado.
- Hipótese não testada: o recall pooled ≈0,79 decorre de quase nenhuma inativa ser detectada em 0,5 (as inativas são 21,2% das positivas do teste).
- Escala sinal/fundo (placeholders) em aberto.

## 5. Regras mantidas

Nenhum parâmetro (α, K, H, taxas de fundo, limiar, hiperparâmetros) foi
ajustado em função dos resultados. Commits: registro prévio `83397ad`,
adendo `af0fbd0`, script `34114f2`, resultado `2064c95`.

## Errata (19/10/2026)
Nos blocos RESULTADO do CLAUDE.md e neste documento (§4), a frase "C2 e C7 coincidem em π=0,50, 0,75 e 0,90" é imprecisa. Correto: o F1 de C2 é igual em todos os π (0,878274); o F1 de C7 é igual em π=0,50, 0,75 e 0,90 (0,877156) e difere em π=0,95 (0,876631). Por isso b e c coincidem (195/249) nesses três níveis; C2 e C7 não coincidem entre si. Consequência: os 4 testes do critério não são independentes. Não altera o resultado (NÃO ATENDIDO).
