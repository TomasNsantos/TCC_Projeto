r"""Comparação entre escalas do tráfego de fundo (×1, ×10, ×100), conforme
``docs/registro_previo_escala_fundo.md`` (commit c730ee8). Só lê ``output/``
e grava em uma pasta nova (``output/comparacao_escalas/`` por padrão); nunca
sobrescreve e não altera nenhuma entrada.

Entradas (nomes exatos, sem glob):

- ``features_agregadas_v4_escala{1,10,100}`` -> manipulação da escala, AUC de
  contagem, dispersão e invariância (``features.parquet`` + ``metadados.parquet``).
- ``ablacao_v4_escala{1_dt24,10_dt24,100}`` -> tabela principal (Δt = 24 nas
  três escalas); ``ablacao_v4_escala{1,10}`` -> descritivo (todos os Δt);
  ``ablacao_v4`` -> referência histórica de 5 seeds, rotulada e nunca
  misturada com o ×1 de seeds 1 e 2.

Saídas: ``manipulacao_contagem`` (por π), ``dispersao_negativas``,
``fracao_b_menor_20``, ``nan_preenchidos``, ``auc_contagem`` (com o Anexo A
lido do próprio registro), ``invariancia`` e ``invariancia_popularidade_alvo``,
``criterio_por_escala``/``criterio_resumo``/``criterio_dedup`` (a dedup fica ao
lado do critério), ``desempenho_c1_c7``, ``recall_inativas``,
``integridade_ablacao``, ``estrato_recompensa_por_escala``,
``subgrupo_por_escala`` e ``resumo.txt``.

Uso (a partir da raiz do projeto):
    python -m scripts.comparar_escalas
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from src.pipeline.m2_xgboost import carregar_dataset_m2

ESCALAS: dict[str, int] = {"x1": 1, "x10": 10, "x100": 100}
FEATURES_POR_ESCALA = {e: f"features_agregadas_v4_escala{m}" for e, m in ESCALAS.items()}

ABLACAO_PRINCIPAL = {  # Δt = 24 nas três escalas
    "x1": "ablacao_v4_escala1_dt24",
    "x10": "ablacao_v4_escala10_dt24",
    "x100": "ablacao_v4_escala100",
}
ABLACAO_DESCRITIVA = {"x1": "ablacao_v4_escala1", "x10": "ablacao_v4_escala10"}  # todos os Δt
ABLACAO_REFERENCIA = {"v4_5seeds": "ablacao_v4"}  # referência histórica, 5 seeds

ESCOPO_PRINCIPAL = "principal_dt24"
ESCOPO_DESCRITIVO = "descritivo_todos_dt"
ESCOPO_REFERENCIA = "referencia_historica_5_seeds"

TOLERANCIA_AUC = 0.03
CHAVE_REGISTRO = ["seed", "classe", "window_id", "recompensa"]
CHAVE_8_COLUNAS = ["g", "pi", "delta_t", "recompensa", "rho", "seed", "classe", "window_id"]
PI_CRITERIO = (0.5, 0.75, 0.9, 0.95)
COLUNAS_METADADO_OPCIONAIS = ("popularidade_alvo",)
LIMIAR_B_BAIXO = 20
_PREFIXO_TEMPORARIA = ".tmp_comparacao_"

NOTA_MULTIPLAS_COMPARACOES = (
    "Comparações: 3 escalas x 4 níveis de pi = 12 testes de McNemar na tabela principal (Δt = 24), "
    "mais os testes de ×1 e ×10 em todos os Δt (descritivos). Os p-valores são reportados SEM correção "
    "para múltiplas comparações; os testes não são independentes entre si (mesmas janelas, mesma "
    "semente de Fase 1), como declara o registro prévio."
)


# --------------------------------------------------------------------------
# Anexo A (lido do registro)
# --------------------------------------------------------------------------
def ler_anexo_a(caminho: Path) -> pd.DataFrame:
    """Lê a tabela do Anexo A do registro prévio. Colunas: ``delta_t_linha``
    ("0 e 24" ou "2"), ``recompensa``, ``fonte`` (A, B, AB), ``escala`` (x1,
    x10, x100) e ``auc_anexo``."""
    texto = caminho.read_text(encoding="utf-8")
    linhas = []
    padrao = re.compile(r"^\|\s*(0 e 24|2)\s*\|\s*([\d,]+)\s*\|(.+)\|\s*$")
    for linha in texto.splitlines():
        m = padrao.match(linha.strip())
        if not m:
            continue
        celulas = [c.strip() for c in m.group(3).split("|")]
        if len(celulas) != 3:
            continue
        for fonte, celula in zip(("A", "B", "AB"), celulas):
            valores = [float(v.strip().replace(",", ".")) for v in celula.split("/")]
            if len(valores) != 3:
                raise ValueError(f"Anexo A: esperava 3 valores (M=1/10/100), recebi {celula!r}")
            for escala, valor in zip(("x1", "x10", "x100"), valores):
                linhas.append({"delta_t_linha": m.group(1), "recompensa": float(m.group(2).replace(",", ".")),
                               "fonte": fonte, "escala": escala, "auc_anexo": valor})
    if not linhas:
        raise ValueError(f"Nenhuma linha da tabela do Anexo A encontrada em {caminho}")
    return pd.DataFrame(linhas)


def _delta_t_linha(delta_t: float) -> str:
    return "2" if np.isclose(delta_t, 2.0) else "0 e 24"


# --------------------------------------------------------------------------
# Carga e métricas
# --------------------------------------------------------------------------
def carregar_escala(raiz: Path, escala: str) -> pd.DataFrame:
    """Une features e metadados (alinhados por posição, checados por
    ``carregar_dataset_m2``) numa tabela só, com ``A``, ``B`` e ``fonte_c_media``."""
    pasta = raiz / FEATURES_POR_ESCALA[escala]
    features, metadados = carregar_dataset_m2(pasta / "features.parquet", pasta / "metadados.parquet")
    extras = [c for c in COLUNAS_METADADO_OPCIONAIS if c in metadados.columns]
    df = metadados[CHAVE_8_COLUNAS + ["grupo", "contrato_ativado"] + extras].copy()
    bruto_a = features["fonte_a_n_eventos_total"].to_numpy(dtype=float)
    bruto_b = features["fonte_b_n_eventos_total"].to_numpy(dtype=float)
    df["A_era_nan"], df["B_era_nan"] = np.isnan(bruto_a), np.isnan(bruto_b)
    df["A"], df["B"] = np.nan_to_num(bruto_a, nan=0.0), np.nan_to_num(bruto_b, nan=0.0)
    df["AB"] = df["A"] + df["B"]
    df["fonte_c_media"] = features["fonte_c_media"].to_numpy(dtype=float)
    return df


def auc_contagem(positivos: np.ndarray, negativos: np.ndarray) -> float:
    """AUC por postos (empates com posto médio); ``positivos`` = ativas."""
    n, m = len(positivos), len(negativos)
    if n == 0 or m == 0:
        return float("nan")
    r = rankdata(np.concatenate([positivos, negativos]))
    return float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def tabela_manipulacao(dados: dict[str, pd.DataFrame]) -> pd.DataFrame:
    partes = []
    for escala, df in dados.items():
        for fonte in ("A", "B"):
            g = df.groupby(["delta_t", "pi", "recompensa", "grupo"])[fonte].agg(["size", "mean", "std"]).reset_index()
            g.insert(0, "fonte", fonte)
            g.insert(0, "escala", escala)
            partes.append(g.rename(columns={"size": "n_janelas", "mean": "media", "std": "dp"}))
    return pd.concat(partes, ignore_index=True)


def tabela_fracao_b_baixo(dados: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """P1: fração de negativas com B < ``LIMIAR_B_BAIXO`` por escala x Δt (todos os π e por π)."""
    linhas = []
    for escala, df in dados.items():
        neg = df[df["grupo"] == "negativa"]
        for delta_t, g in neg.groupby("delta_t"):
            escopos = [("todos_pi", g)] + [(f"pi={pi}", gp) for pi, gp in g.groupby("pi")]
            for escopo, sub in escopos:
                linhas.append({"escala": escala, "delta_t": delta_t, "escopo": escopo, "n_negativas": len(sub),
                               "limiar": LIMIAR_B_BAIXO, "n_b_abaixo": int((sub["B"] < LIMIAR_B_BAIXO).sum()),
                               "fracao_b_abaixo": float((sub["B"] < LIMIAR_B_BAIXO).mean())})
    return pd.DataFrame(linhas)


def tabela_nan_preenchidos(dados: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Quantos NaN de ``fonte_a/b_n_eventos_total`` foram preenchidos com 0, por escala x grupo."""
    linhas = []
    for escala, df in dados.items():
        for grupo, g in df.groupby("grupo"):
            for fonte in ("A", "B"):
                n = int(g[f"{fonte}_era_nan"].sum())
                linhas.append({"escala": escala, "grupo": grupo, "fonte": fonte, "n_janelas": len(g),
                               "n_nan_preenchidos_com_0": n, "fracao": n / len(g) if len(g) else float("nan")})
    return pd.DataFrame(linhas)


def tabela_dispersao_negativas(dados: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Variância/média das negativas (Poisson => próximo de 1). B: por Δt; A: por Δt e π."""
    linhas = []
    for escala, df in dados.items():
        neg = df[df["grupo"] == "negativa"]
        for delta_t, g in neg.groupby("delta_t"):
            for fonte, escopo, serie in (("B", "todos_pi", g["B"]),):
                linhas.append(_linha_dispersao(escala, delta_t, fonte, escopo, serie))
            for pi, gp in g.groupby("pi"):
                for fonte in ("A", "B"):
                    linhas.append(_linha_dispersao(escala, delta_t, fonte, f"pi={pi}", gp[fonte]))
    return pd.DataFrame(linhas)


def _linha_dispersao(escala: str, delta_t: float, fonte: str, escopo: str, serie: pd.Series) -> dict:
    media, var = float(serie.mean()), float(serie.var())
    return {"escala": escala, "delta_t": delta_t, "fonte": fonte, "escopo": escopo, "n_janelas": len(serie),
            "media": media, "variancia": var, "variancia_sobre_media": var / media if media > 0 else float("nan")}


def tabela_auc(dados: dict[str, pd.DataFrame], anexo: pd.DataFrame) -> pd.DataFrame:
    """AUC de contagem entre negativas e positivas ATIVAS (não inativas),
    por Δt x recompensa: agregado sobre os 5 π (como o Anexo A) e por π ao lado."""
    linhas = []
    for escala, df in dados.items():
        for delta_t, g in df.groupby("delta_t"):
            neg = g[g["grupo"] == "negativa"]
            for recompensa, ativas in g[g["grupo"] == "positiva_ativa"].groupby("recompensa"):
                escopos = [("pooled_pi", neg, ativas)] + [
                    (f"pi={pi}", neg[neg["pi"] == pi], ativas[ativas["pi"] == pi]) for pi in sorted(g["pi"].unique())
                ]
                for fonte in ("A", "B", "AB"):
                    for escopo, n_, a_ in escopos:
                        linhas.append({
                            "escala": escala, "delta_t": delta_t, "recompensa": recompensa, "fonte": fonte,
                            "escopo": escopo, "n_negativas": len(n_), "n_ativas": len(a_),
                            "auc_medido": auc_contagem(a_[fonte].to_numpy(), n_[fonte].to_numpy()),
                        })
    df_auc = pd.DataFrame(linhas)
    df_auc["delta_t_linha"] = df_auc["delta_t"].map(_delta_t_linha)
    df_auc = df_auc.merge(anexo, on=["escala", "delta_t_linha", "recompensa", "fonte"], how="left")
    pooled = df_auc["escopo"] == "pooled_pi"
    df_auc.loc[~pooled, "auc_anexo"] = np.nan  # o Anexo A só tem o agregado sobre π
    df_auc["diferenca"] = df_auc["auc_medido"] - df_auc["auc_anexo"]
    df_auc["dentro_da_tolerancia_0_03"] = (df_auc["diferenca"].abs() <= TOLERANCIA_AUC).astype(object)
    df_auc.loc[df_auc["auc_anexo"].isna(), "dentro_da_tolerancia_0_03"] = pd.NA
    return df_auc.drop(columns="delta_t_linha")


def _iguais_com_nan(a: pd.Series, b: pd.Series) -> np.ndarray:
    return ((a == b) | (a.isna() & b.isna())).to_numpy()


def tabela_invariancia(dados: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Chave do registro: (seed, classe, window_id, recompensa). ``classe`` entra
    porque ``window_id`` reinicia por classe. Confere (1) dentro de cada escala,
    se a chave determina um único valor de ``fonte_c_media`` e ``contrato_ativado``
    nas células (Δt, π, ρ); (2) entre escalas, se esses valores são idênticos.
    Como conferência extra, o pareamento pela chave de 8 colunas."""
    valores = ["fonte_c_media", "contrato_ativado"]
    por_chave = {}
    linhas = []
    for escala, df in dados.items():
        g = df.groupby(CHAVE_REGISTRO)[valores]
        n_distintos = g.nunique(dropna=False)
        por_chave[escala] = g.first()
        linhas.append({
            "comparacao": f"{escala} (intra-escala)", "chave": "+".join(CHAVE_REGISTRO),
            "n_chaves": len(n_distintos), "n_comparadas": len(n_distintos),
            "divergentes_fonte_c_media": int((n_distintos["fonte_c_media"] > 1).sum()),
            "divergentes_contrato_ativado": int((n_distintos["contrato_ativado"] > 1).sum()),
            "max_abs_diff_fonte_c_media": float("nan"),
        })
    nomes = list(dados)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            j = por_chave[a].join(por_chave[b], how="inner", lsuffix="_a", rsuffix="_b")
            d_c = ~_iguais_com_nan(j["fonte_c_media_a"], j["fonte_c_media_b"])
            d_k = ~_iguais_com_nan(j["contrato_ativado_a"], j["contrato_ativado_b"])
            linhas.append({
                "comparacao": f"{a} vs {b} (chave do registro)", "chave": "+".join(CHAVE_REGISTRO),
                "n_chaves": f"{len(por_chave[a])}/{len(por_chave[b])}", "n_comparadas": len(j),
                "divergentes_fonte_c_media": int(d_c.sum()), "divergentes_contrato_ativado": int(d_k.sum()),
                "max_abs_diff_fonte_c_media": float((j["fonte_c_media_a"] - j["fonte_c_media_b"]).abs().max()),
            })
            m8 = dados[a][CHAVE_8_COLUNAS + valores].merge(
                dados[b][CHAVE_8_COLUNAS + valores], on=CHAVE_8_COLUNAS, how="inner", suffixes=("_a", "_b"))
            linhas.append({
                "comparacao": f"{a} vs {b} (conferência, chave de 8 colunas)", "chave": "+".join(CHAVE_8_COLUNAS),
                "n_chaves": f"{len(dados[a])}/{len(dados[b])}", "n_comparadas": len(m8),
                "divergentes_fonte_c_media": int((~_iguais_com_nan(m8["fonte_c_media_a"], m8["fonte_c_media_b"])).sum()),
                "divergentes_contrato_ativado": int((~_iguais_com_nan(m8["contrato_ativado_a"], m8["contrato_ativado_b"])).sum()),
                "max_abs_diff_fonte_c_media": float((m8["fonte_c_media_a"] - m8["fonte_c_media_b"]).abs().max()),
            })
    return pd.DataFrame(linhas)


def tabela_invariancia_popularidade(dados: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """``popularidade_alvo`` conferida à parte (fora da definição de invariante).
    Mesmo esquema da invariância: intra-escala pela chave do registro e
    inter-escala. Escala sem a coluna é dita explicitamente."""
    linhas = []
    presentes = {e: df for e, df in dados.items() if "popularidade_alvo" in df.columns}
    for escala in dados:
        if escala not in presentes:
            linhas.append({"comparacao": f"{escala}", "status": "popularidade_alvo ausente em metadados.parquet",
                           "n_comparadas": 0, "divergentes": np.nan})
    por_chave = {}
    for escala, df in presentes.items():
        g = df.groupby(CHAVE_REGISTRO)["popularidade_alvo"]
        por_chave[escala] = g.first()
        n_div = int((g.nunique(dropna=False) > 1).sum())
        linhas.append({"comparacao": f"{escala} (intra-escala)", "status": "ok", "n_comparadas": int(g.ngroups),
                       "divergentes": n_div})
    nomes = list(por_chave)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            j = por_chave[a].to_frame("a").join(por_chave[b].to_frame("b"), how="inner")
            linhas.append({"comparacao": f"{a} vs {b} (chave do registro)", "status": "ok",
                           "n_comparadas": len(j), "divergentes": int((~_iguais_com_nan(j["a"], j["b"])).sum())})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------
# Ablação (CSVs)
# --------------------------------------------------------------------------
COLUNAS_CSV: dict[str, tuple[str, ...]] = {
    "metricas_c1_c7.csv": ("config", "pi", "tipo_pi", "descritivo", "precisao", "recall", "f1", "auroc", "fpr",
                           "n_positivas", "n_negativas"),
    "mcnemar_c7_vs_melhor_isolada.csv": ("f1_c7", "isolada", "f1_isolada", "delta_f1", "b", "c", "p", "pi", "tipo_pi"),
    "mcnemar_dedup.csv": ("f1_c7", "isolada", "f1_isolada", "delta_f1", "b", "c", "p", "pi", "n_total", "n_efetivo"),
    "duplicatas_teste.csv": ("pi", "grupo", "n_linhas", "n_duplicadas", "fracao_duplicada"),
    "vazamento_treino_teste.csv": ("pi", "grupo", "n_linhas", "n_no_treino", "fracao_no_treino"),
    "descritivo_estrato_recompensa.csv": ("estrato_recompensa", "pi", "tipo_pi", "n_linhas", "melhor_isolada",
                                          "delta_f1_c7_menos_melhor_isolada"),
    "descritivo_subgrupo.csv": ("subgrupo_positivo", "pi", "tipo_pi", "n_linhas", "melhor_isolada",
                                "delta_f1_c7_menos_melhor_isolada"),
}


def ler_csv_ablacao(raiz: Path, pasta: str, arquivo: str) -> pd.DataFrame:
    """Lê um CSV da ablação e falha com mensagem clara se faltar coluna esperada."""
    df = pd.read_csv(raiz / pasta / arquivo)
    faltando = [c for c in COLUNAS_CSV[arquivo] if c not in df.columns]
    if faltando:
        raise SystemExit(f"{pasta}/{arquivo}: colunas ausentes {faltando} (presentes: {list(df.columns)})")
    return df
def p_mcnemar_exato(b: int, c: int) -> float:
    """Binomial exata bilateral nos pares discordantes (mesma regra do script da ablação)."""
    if b + c == 0:
        return 1.0
    return float(min(1.0, binomtest(min(int(b), int(c)), int(b) + int(c), 0.5, alternative="two-sided").pvalue))


def tabela_criterio(raiz: Path, grupos: list[tuple[str, dict[str, str]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linhas por (escopo, escala, pi) com p recomputado de b e c, e o resumo por escala."""
    linhas, resumo = [], []
    for escopo, mapa in grupos:
        for escala, pasta in mapa.items():
            mc = ler_csv_ablacao(raiz, pasta, "mcnemar_c7_vs_melhor_isolada.csv")
            mc = mc[mc["tipo_pi"] == "criterio"].copy()
            mc["p_recomputado"] = [p_mcnemar_exato(b, c) for b, c in zip(mc["b"], mc["c"])]
            mc["p_confere"] = np.isclose(mc["p"], mc["p_recomputado"], rtol=1e-6, atol=1e-12)
            mc["atende"] = (mc["delta_f1"] > 0) & (mc["p"] < 0.05)
            mc.insert(0, "escala", escala)
            mc.insert(0, "escopo", escopo)
            mc["pasta_ablacao"] = pasta
            linhas.append(mc)
            n_atende = int(mc["atende"].sum())
            resumo.append({"escopo": escopo, "escala": escala, "pasta_ablacao": pasta, "n_pi_avaliados": len(mc),
                           "n_pi_atendidos": n_atende,
                           "veredito": ("nao_avaliavel" if len(mc) < len(PI_CRITERIO)
                                        else ("ATENDIDO" if n_atende >= 3 else "NAO_ATENDIDO"))})
    return pd.concat(linhas, ignore_index=True), pd.DataFrame(resumo)


def tabela_criterio_dedup(raiz: Path, grupos: list[tuple[str, dict[str, str]]]) -> pd.DataFrame:
    """Sensibilidade por deduplicação, AO LADO do critério (nunca o substitui): p
    recomputado de b e c, conferido com o CSV. Só os π do critério."""
    partes = []
    for escopo, mapa in grupos:
        for escala, pasta in mapa.items():
            d = ler_csv_ablacao(raiz, pasta, "mcnemar_dedup.csv")
            d = d[d["pi"].apply(lambda v: any(np.isclose(v, x) for x in PI_CRITERIO))].copy()
            d["p_recomputado"] = [p_mcnemar_exato(b, c) for b, c in zip(d["b"], d["c"])]
            d["p_confere"] = np.isclose(d["p"], d["p_recomputado"], rtol=1e-6, atol=1e-12)
            d["atende"] = (d["delta_f1"] > 0) & (d["p"] < 0.05)
            d.insert(0, "escala", escala)
            d.insert(0, "escopo", escopo)
            d["pasta_ablacao"] = pasta
            partes.append(d)
    return pd.concat(partes, ignore_index=True)


def tabela_integridade(raiz: Path, grupos: list[tuple[str, dict[str, str]]]) -> pd.DataFrame:
    """Duplicatas e vazamento treino->teste por grupo e π, rotulados por escopo/escala."""
    partes = []
    for escopo, mapa in grupos:
        for escala, pasta in mapa.items():
            dup = ler_csv_ablacao(raiz, pasta, "duplicatas_teste.csv")
            vaz = ler_csv_ablacao(raiz, pasta, "vazamento_treino_teste.csv")
            j = dup.merge(vaz[["pi", "grupo", "n_no_treino", "fracao_no_treino"]], on=["pi", "grupo"], how="outer",
                          validate="one_to_one")
            j.insert(0, "escala", escala)
            j.insert(0, "escopo", escopo)
            j["pasta_ablacao"] = pasta
            partes.append(j)
    return pd.concat(partes, ignore_index=True)


def tabela_descritiva(raiz: Path, grupos: list[tuple[str, dict[str, str]]], arquivo: str) -> pd.DataFrame:
    """Estrato de recompensa ou subgrupo: F1 por config e ΔF1 (C7 − melhor isolada), todas as escalas e escopos."""
    partes = []
    for escopo, mapa in grupos:
        for escala, pasta in mapa.items():
            d = ler_csv_ablacao(raiz, pasta, arquivo).copy()
            d.insert(0, "escala", escala)
            d.insert(0, "escopo", escopo)
            d["pasta_ablacao"] = pasta
            partes.append(d)
    return pd.concat(partes, ignore_index=True)


def tabela_desempenho(raiz: Path, grupos: list[tuple[str, dict[str, str]]]) -> pd.DataFrame:
    partes = []
    for escopo, mapa in grupos:
        for escala, pasta in mapa.items():
            m = ler_csv_ablacao(raiz, pasta, "metricas_c1_c7.csv")
            m.insert(0, "escala", escala)
            m.insert(0, "escopo", escopo)
            partes.append(m[["escopo", "escala", "config", "pi", "tipo_pi", "descritivo", "precisao", "recall", "f1",
                             "auroc", "fpr", "n_positivas", "n_negativas"]])
    return pd.concat(partes, ignore_index=True)


def tabela_recall_inativas(raiz: Path, grupos: list[tuple[str, dict[str, str]]]) -> pd.DataFrame:
    """Recall nas inativas derivado do F1 do subgrupo e do FPR: com P inativas,
    N negativas e FP = fpr·N, F1 = 2TP/(TP+P+FP) => TP = F1·(P+FP)/(2−F1).
    ``tp_inteiro`` valida a derivação (TP deve ser inteiro)."""
    linhas = []
    for escopo, mapa in grupos:
        for escala, pasta in mapa.items():
            met = ler_csv_ablacao(raiz, pasta, "metricas_c1_c7.csv").set_index(["config", "pi"])
            sub = ler_csv_ablacao(raiz, pasta, "descritivo_subgrupo.csv")
            sub = sub[sub["subgrupo_positivo"] == "positiva_inativa"]
            for _, s in sub.iterrows():
                for col in [c for c in sub.columns if c.startswith("f1_") and c != "f1_C4_legado"]:
                    config, f1 = col[3:], s[col]
                    if (config, s["pi"]) not in met.index:
                        continue
                    m = met.loc[(config, s["pi"])]
                    n_neg = float(m["n_negativas"])
                    p_in = float(s["n_linhas"]) - n_neg
                    base = {"escopo": escopo, "escala": escala, "config": config, "pi": s["pi"],
                            "tipo_pi": s["tipo_pi"], "n_inativas": int(round(p_in)), "n_negativas": int(round(n_neg)),
                            "f1_inativas": float(f1) if pd.notna(f1) else np.nan, "fpr": float(m["fpr"])}
                    motivo = "f1_nan" if pd.isna(f1) else ("sem_inativas" if p_in <= 0 else "")
                    if motivo:
                        linhas.append({**base, "tp_derivado": np.nan, "tp_inteiro": pd.NA, "recall_inativas": np.nan,
                                       "recall_indefinido": True, "motivo": motivo})
                        continue
                    fp = float(m["fpr"]) * n_neg
                    tp = float(f1) * (p_in + fp) / (2 - float(f1))
                    linhas.append({**base, "tp_derivado": tp, "tp_inteiro": bool(abs(tp - round(tp)) < 1e-6),
                                   "recall_inativas": tp / p_in, "recall_indefinido": False, "motivo": ""})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------
# Resumo e gravação
# --------------------------------------------------------------------------
def montar_resumo(tab_criterio: pd.DataFrame, resumo_criterio: pd.DataFrame, auc: pd.DataFrame,
                  invariancia: pd.DataFrame, recall: pd.DataFrame, dedup: pd.DataFrame | None = None,
                  nan_preenchidos: pd.DataFrame | None = None, inv_popularidade: pd.DataFrame | None = None,
                  estrato: pd.DataFrame | None = None) -> list[str]:
    linhas = ["RESUMO -- comparação entre escalas (registro prévio c730ee8)", "", "1. Critério §5.4.5 (C7 vs melhor isolada)"]
    for _, r in resumo_criterio.iterrows():
        linhas.append(f"  [{r['escopo']}] {r['escala']} ({r['pasta_ablacao']}): {r['n_pi_atendidos']}/{r['n_pi_avaliados']} "
                      f"níveis de pi atendidos -> {r['veredito']}")
    linhas += ["", "  " + NOTA_MULTIPLAS_COMPARACOES, "",
               "2. Integridade das ablações",
               f"  McNemar: {int((~tab_criterio['p_confere']).sum())} de {len(tab_criterio)} p-valores do CSV "
               "divergem do recomputado de b e c (binomial exata bilateral).",
               f"  Recall nas inativas: {int(recall['tp_inteiro'].eq(False).sum())} de {len(recall)} TP derivados não são "
               f"inteiros; {int(recall['recall_indefinido'].sum()) if len(recall) else 0} linhas com recall indefinido.",
               "", "3. AUC de contagem (negativas vs ativas), agregado sobre pi, tolerância ±0,03 do Anexo A"]
    ref = auc[(auc["escopo"] == "pooled_pi") & auc["auc_anexo"].notna()]
    fora = ref[ref["dentro_da_tolerancia_0_03"] == False]  # noqa: E712
    linhas.append(f"  {len(ref) - len(fora)} de {len(ref)} comparações dentro da tolerância; {len(fora)} fora.")
    for _, r in fora.iterrows():
        linhas.append(f"    fora: {r['escala']} dt={r['delta_t']:g} r={r['recompensa']} {r['fonte']}: "
                      f"medido {r['auc_medido']:.3f} vs anexo {r['auc_anexo']:.3f}")
    linhas += ["", "4. Invariância (chave do registro: seed + classe + window_id + recompensa)"]
    for _, r in invariancia.iterrows():
        linhas.append(f"  {r['comparacao']}: {r['n_comparadas']} comparadas, "
                      f"{r['divergentes_fonte_c_media']} divergentes em fonte_c_media, "
                      f"{r['divergentes_contrato_ativado']} em contrato_ativado")
    if inv_popularidade is not None:
        linhas += ["", "  popularidade_alvo (à parte, fora da definição de invariante):"]
        for _, r in inv_popularidade.iterrows():
            linhas.append(f"    {r['comparacao']}: {r['status']}; {r['n_comparadas']} comparadas, {r['divergentes']} divergentes")
    if nan_preenchidos is not None:
        total = int(nan_preenchidos["n_nan_preenchidos_com_0"].sum())
        linhas += ["", f"5. NaN preenchidos com 0 em fonte_a/b_n_eventos_total: {total} janelas-fonte no total"]
        for _, r in nan_preenchidos[nan_preenchidos["n_nan_preenchidos_com_0"] > 0].iterrows():
            linhas.append(f"    {r['escala']} {r['grupo']} fonte {r['fonte']}: {r['n_nan_preenchidos_com_0']} de {r['n_janelas']}")
    if dedup is not None:
        linhas += ["", "6. Sensibilidade por deduplicação (ao lado do critério, não o substitui)"]
        for (escopo, escala), g in dedup.groupby(["escopo", "escala"]):
            linhas.append(f"  [{escopo}] {escala}: {int(g['atende'].sum())}/{len(g)} níveis de pi com ΔF1>0 e p<0,05; "
                          f"{int((~g['p_confere']).sum())} p divergentes do recomputado")
    if estrato is not None and len(estrato):
        linhas += ["", "7. ΔF1 (C7 − melhor isolada) por estrato de recompensa, π do critério, média sobre os 4 π"]
        e = estrato[estrato["tipo_pi"] == "criterio"]
        for (escopo, escala, est), g in e.groupby(["escopo", "escala", "estrato_recompensa"]):
            linhas.append(f"  [{escopo}] {escala} {est}: {g['delta_f1_c7_menos_melhor_isolada'].mean():+.4f}")
    return linhas


def renomear_com_tentativas(origem: Path, destino: Path, tentativas: int = 5, espera_s: float = 0.5) -> None:
    """``rename`` com nova tentativa curta: no Windows pode falhar com
    PermissionError (WinError 5) e funcionar na seguinte."""
    for tentativa in range(1, tentativas + 1):
        try:
            origem.rename(destino)
            return
        except PermissionError:
            if tentativa == tentativas:
                raise
            time.sleep(espera_s)


def validar_entradas(raiz: Path, registro: Path) -> None:
    faltando = []
    for pasta in FEATURES_POR_ESCALA.values():
        for arq in ("features.parquet", "metadados.parquet"):
            if not (raiz / pasta / arq).exists():
                faltando.append(f"{pasta}/{arq}")
    for mapa in (ABLACAO_PRINCIPAL, ABLACAO_DESCRITIVA, ABLACAO_REFERENCIA):
        for pasta in mapa.values():
            for arq in COLUNAS_CSV:
                if not (raiz / pasta / arq).exists():
                    faltando.append(f"{pasta}/{arq}")
    if not registro.exists():
        faltando.append(str(registro))
    if faltando:
        raise SystemExit("Entradas ausentes: " + ", ".join(faltando))


def executar(raiz: Path, registro: Path, saida: Path) -> list[str]:
    validar_entradas(raiz, registro)
    if saida.exists():
        raise SystemExit(f"{saida} já existe -- recusando para não sobrescrever (apague a pasta manualmente para refazer).")
    anexo = ler_anexo_a(registro)
    dados = {e: carregar_escala(raiz, e) for e in ESCALAS}
    grupos = [(ESCOPO_PRINCIPAL, ABLACAO_PRINCIPAL), (ESCOPO_DESCRITIVO, ABLACAO_DESCRITIVA), (ESCOPO_REFERENCIA, ABLACAO_REFERENCIA)]
    tab_criterio, resumo_criterio = tabela_criterio(raiz, grupos)
    auc = tabela_auc(dados, anexo)
    invariancia = tabela_invariancia(dados)
    recall = tabela_recall_inativas(raiz, grupos)
    dedup = tabela_criterio_dedup(raiz, grupos)
    nan_pre = tabela_nan_preenchidos(dados)
    inv_pop = tabela_invariancia_popularidade(dados)
    estrato = tabela_descritiva(raiz, grupos, "descritivo_estrato_recompensa.csv")
    subgrupo = tabela_descritiva(raiz, grupos, "descritivo_subgrupo.csv")
    resumo = montar_resumo(tab_criterio, resumo_criterio, auc, invariancia, recall, dedup, nan_pre, inv_pop, estrato)

    temporaria = saida.parent / f"{_PREFIXO_TEMPORARIA}{saida.name}"
    try:
        if temporaria.exists():
            shutil.rmtree(temporaria)
        temporaria.mkdir(parents=True)
        tabela_manipulacao(dados).to_csv(temporaria / "manipulacao_contagem.csv", index=False)
        tabela_dispersao_negativas(dados).to_csv(temporaria / "dispersao_negativas.csv", index=False)
        auc.to_csv(temporaria / "auc_contagem.csv", index=False)
        invariancia.to_csv(temporaria / "invariancia.csv", index=False)
        tab_criterio.to_csv(temporaria / "criterio_por_escala.csv", index=False)
        resumo_criterio.to_csv(temporaria / "criterio_resumo.csv", index=False)
        tabela_desempenho(raiz, grupos).to_csv(temporaria / "desempenho_c1_c7.csv", index=False)
        recall.to_csv(temporaria / "recall_inativas.csv", index=False)
        tabela_fracao_b_baixo(dados).to_csv(temporaria / "fracao_b_menor_20.csv", index=False)
        nan_pre.to_csv(temporaria / "nan_preenchidos.csv", index=False)
        inv_pop.to_csv(temporaria / "invariancia_popularidade_alvo.csv", index=False)
        dedup.to_csv(temporaria / "criterio_dedup.csv", index=False)
        tabela_integridade(raiz, grupos).to_csv(temporaria / "integridade_ablacao.csv", index=False)
        estrato.to_csv(temporaria / "estrato_recompensa_por_escala.csv", index=False)
        subgrupo.to_csv(temporaria / "subgrupo_por_escala.csv", index=False)
        (temporaria / "resumo.txt").write_text("\n".join(resumo) + "\n", encoding="utf-8")
        renomear_com_tentativas(temporaria, saida)
    finally:
        if temporaria.exists():
            shutil.rmtree(temporaria, ignore_errors=True)
    return resumo


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raiz", type=Path, default=Path("output"), help="Pasta com as de features e de ablação.")
    parser.add_argument("--registro", type=Path, default=Path("docs/registro_previo_escala_fundo.md"),
                        help="Registro prévio (fonte do Anexo A).")
    parser.add_argument("--saida", type=Path, default=None, help="Pasta de saída nova (padrão: <raiz>/comparacao_escalas).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam Δ nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    saida = args.saida or args.raiz / "comparacao_escalas"
    resumo = executar(args.raiz, args.registro, saida)
    print("\n".join(resumo))
    print(f"\nSaídas gravadas em {saida}:")
    for arquivo in sorted(saida.iterdir()):
        print(f"  {arquivo.name}")


if __name__ == "__main__":
    main()
