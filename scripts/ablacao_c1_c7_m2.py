r"""Ablação C1-C7 do M2 (PLANO §5.4.1) com McNemar exato do critério §5.4.5.

Implementa o bloco "REGISTRO PRÉVIO — critério §5.4.5 no v4" do CLAUDE.md
e seu adendo, sem alterá-los. Configurações (um XGBoost por configuração,
mesmo split/hiperparâmetros/early stopping do M2 atual, via
`src/pipeline/m2_xgboost.py`): C1=A, C2=B, C3=C, C4=A+B, C5=A+C, C6=B+C,
C7=A+B+C+cruzadas. `C4_legado` (A+B+cruzadas, definição de
`ablacao_c4_sem_fonte_c.py`) é só descritivo: fora do critério e fora da
escolha da melhor isolada.

Critério: F1 e McNemar usam TODAS as janelas positivas (ativa + inativa)
contra as negativas (adendo ao registro prévio). Estratificações por
subgrupo/recompensa são descritivas, sem p-valores. A deduplicação
(sensibilidade) e o relatório de vazamento treino->teste são
reportados ao lado, fora do critério.

Limiar de decisão: o do M2 atual -- `XGBClassifier.predict`, corte
implícito de 0,5 sobre a probabilidade; nunca ajustado no teste.

Features da v5 (docs/desenho_v5.md, §1): C3/C5/C6/C7 usam a Fonte C nova com
uma única referência (`--referencia-fonte-c`, padrão `boa`). `C3_antiga` (os 5
atributos da fração do alvo) é só descritiva, como `C4_legado`. O critério
impresso continua sendo o do v4, não o critério novo do desenho da v5.

Uso (raiz do projeto):
    python -u -m scripts.ablacao_c1_c7_m2 --diretorio-entrada output/features_agregadas_v4
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from src.pipeline.features_agregadas import PREFIXO_FONTE_C_ANTIGA, SUFIXOS_REFERENCIA
from src.pipeline.m2_xgboost import (
    _COLUNAS_EXCLUIDAS_FEATURES,
    calcular_metricas_m2,
    carregar_dataset_m2,
    preparar_matriz_treino,
    treinar_xgboost,
)

PI_CRITERIO = (0.5, 0.75, 0.9, 0.95)
PI_REFERENCIA = 0.0
ALFA = 0.05
MINIMO_PI_ATENDIDOS = 3
ISOLADAS = ("C1", "C2", "C3")
NOME_C3_ANTIGA = "C3_antiga"
NOME_DESCRITIVAS = ("C4_legado", NOME_C3_ANTIGA)
REFERENCIAS = tuple(SUFIXOS_REFERENCIA)
_COLUNAS_CRUZADAS = ("tau_kendall_ab", "lag_correlacao_cruzada_otimo", "correlacao_cruzada_maxima")
_CHAVE_JANELA = ("g", "pi", "delta_t", "recompensa", "rho", "seed", "classe", "window_id")
_PADRAO_SUFIXO = re.compile(r"features_agregadas_(.+)$")
LIMIAR_DECISAO = 0.5
CAMINHO_LOG_C4 = Path("output/logs/ablacao_c4_v4.txt")


# ---------------------------------------------------------------------------
# Colunas e configurações
# ---------------------------------------------------------------------------


def classificar_colunas(colunas: list[str]) -> dict[str, str]:
    """Mapeia cada coluna de `features` para A/B/C/cruzada. Na v5, a Fonte C
    se divide em C_boa, C_ruim (nova, por referência) e C_antiga.

    `classe`/`window_id` (rótulo e identificador) são excluídas
    explicitamente e não aparecem no mapa. Coluna sem grupo -> SystemExit.
    """
    mapa: dict[str, str] = {}
    sem_grupo = []
    for col in colunas:
        if col in _COLUNAS_EXCLUIDAS_FEATURES:
            continue
        if col.startswith("fonte_a_"):
            mapa[col] = "A"
        elif col.startswith("fonte_b_"):
            mapa[col] = "B"
        elif col.startswith(PREFIXO_FONTE_C_ANTIGA):
            mapa[col] = "C_antiga"
        elif col.startswith("fonte_c_"):
            referencia = next((q for q, sufixo in SUFIXOS_REFERENCIA.items() if col.endswith(sufixo)), None)
            mapa[col] = f"C_{referencia}" if referencia else "C"
        elif col in _COLUNAS_CRUZADAS:
            mapa[col] = "cruzada"
        else:
            sem_grupo.append(col)
    if sem_grupo:
        raise SystemExit(f"Colunas sem grupo A/B/C/cruzada (atualize a classificação): {sem_grupo}")
    if "C" in mapa.values() and any(g.startswith("C_") for g in mapa.values()):
        raise SystemExit("Features misturam a Fonte C do v4 com a da v5.")
    return mapa


def features_sao_v5(mapa: dict[str, str]) -> bool:
    return "C_antiga" in mapa.values()


def montar_configuracoes(mapa: dict[str, str], referencia: str = "boa") -> dict[str, list[str]]:
    """Colunas por configuração. `referencia` escolhe a Fonte C nova nas
    features da v5; nas do v4 não tem efeito."""
    v5 = features_sao_v5(mapa)
    c = f"C_{referencia}" if v5 else "C"

    def cols(*grupos: str) -> list[str]:
        return [c for c, g in mapa.items() if g in grupos]

    return {
        "C1": cols("A"),
        "C2": cols("B"),
        "C3": cols(c),
        "C4": cols("A", "B"),
        "C5": cols("A", c),
        "C6": cols("B", c),
        "C7": cols("A", "B", c, "cruzada"),
        "C4_legado": cols("A", "B", "cruzada"),
        **({NOME_C3_ANTIGA: cols("C_antiga")} if v5 else {}),
    }


# ---------------------------------------------------------------------------
# Estatística
# ---------------------------------------------------------------------------


def mcnemar_exato(b: int, c: int) -> float:
    """Binomial bilateral exata nos pares discordantes; b+c=0 -> p=1."""
    if b + c == 0:
        return 1.0
    return float(min(1.0, binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue))


def metricas_binarias(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """vp/fp/vn/fn e derivadas; denominador zero ou classe única -> NaN (nunca 0)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    vp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    vn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    nan = float("nan")
    precisao = vp / (vp + fp) if vp + fp > 0 else nan
    recall = vp / (vp + fn) if vp + fn > 0 else nan
    f1 = (
        2 * precisao * recall / (precisao + recall)
        if not (np.isnan(precisao) or np.isnan(recall)) and precisao + recall > 0
        else nan
    )
    fpr = fp / (fp + vn) if fp + vn > 0 else nan
    auroc = float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) == 2 else nan
    return {
        "n_positivas": vp + fn, "n_negativas": fp + vn, "vp": vp, "fp": fp, "vn": vn, "fn": fn,
        "precisao": precisao, "recall": recall, "f1": f1, "auroc": auroc, "fpr": fpr,
    }


def melhor_isolada(f1s: dict[str, float]) -> tuple[str | None, float]:
    """Maior F1 entre C1-C3 (desempate determinístico C1<C2<C3; NaN ignorado)."""
    melhor, valor = None, float("nan")
    for nome in ISOLADAS:
        f = f1s.get(nome, float("nan"))
        if np.isnan(f):
            continue
        if melhor is None or f > valor:
            melhor, valor = nome, f
    return melhor, valor


def comparar_c7(y_true: np.ndarray, pred: dict[str, np.ndarray], proba: dict[str, np.ndarray]) -> dict:
    """C7 vs melhor isolada sobre o conjunto de linhas dado (pareado por posição)."""
    f1s = {n: metricas_binarias(y_true, pred[n], proba[n])["f1"] for n in (*ISOLADAS, "C7")}
    nome, f1_iso = melhor_isolada(f1s)
    f1_c7 = f1s["C7"]
    if nome is None or np.isnan(f1_c7):
        return {"f1_c7": f1_c7, "isolada": nome, "f1_isolada": f1_iso, "delta_f1": float("nan"),
                "b": 0, "c": 0, "p": float("nan")}
    acerto_c7 = pred["C7"] == y_true
    acerto_iso = pred[nome] == y_true
    b = int((acerto_c7 & ~acerto_iso).sum())
    c = int((~acerto_c7 & acerto_iso).sum())
    return {"f1_c7": f1_c7, "isolada": nome, "f1_isolada": f1_iso, "delta_f1": f1_c7 - f1_iso,
            "b": b, "c": c, "p": mcnemar_exato(b, c)}


def avaliar_criterio(linhas: list[dict]) -> str:
    """Sem interpretação: ATENDIDO / NÃO ATENDIDO / NÃO AVALIÁVEL (<4 níveis de π)."""
    if len(linhas) < len(PI_CRITERIO):
        return "NÃO AVALIÁVEL"
    ok = sum(1 for l in linhas if l["delta_f1"] > 0 and l["p"] < ALFA)
    return "ATENDIDO" if ok >= MINIMO_PI_ATENDIDOS else "NÃO ATENDIDO"


def resolver_pi(pis_presentes: np.ndarray, alvo: float) -> float | None:
    idx = np.where(np.isclose(pis_presentes, alvo))[0]
    return float(pis_presentes[idx[0]]) if len(idx) else None


# ---------------------------------------------------------------------------
# Duplicatas, vazamento, deduplicação
# ---------------------------------------------------------------------------


def hash_linhas(x: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(x, index=False).to_numpy()


def mascara_dedup(hashes: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """True na primeira ocorrência de cada (vetor de features, y_true)."""
    return ~pd.DataFrame({"h": hashes, "y": np.asarray(y_true).astype(int)}).duplicated().to_numpy()


def relatorio_duplicatas(hashes_teste: np.ndarray, md_teste: pd.DataFrame) -> pd.DataFrame:
    dup = pd.Series(hashes_teste).duplicated(keep=False).to_numpy()
    df = pd.DataFrame({"grupo": md_teste["grupo"].to_numpy(), "pi": md_teste["pi"].to_numpy(), "dup": dup})
    out = df.groupby(["pi", "grupo"]).agg(n_linhas=("dup", "size"), n_duplicadas=("dup", "sum")).reset_index()
    out["fracao_duplicada"] = out["n_duplicadas"] / out["n_linhas"]
    return out


def relatorio_vazamento(hashes_teste: np.ndarray, hashes_treino: np.ndarray, md_teste: pd.DataFrame) -> pd.DataFrame:
    no_treino = np.isin(hashes_teste, hashes_treino)
    df = pd.DataFrame({"grupo": md_teste["grupo"].to_numpy(), "pi": md_teste["pi"].to_numpy(), "no_treino": no_treino})
    out = df.groupby(["pi", "grupo"]).agg(n_linhas=("no_treino", "size"), n_no_treino=("no_treino", "sum")).reset_index()
    out["fracao_no_treino"] = out["n_no_treino"] / out["n_linhas"]
    return out


# ---------------------------------------------------------------------------
# Sanidade C4_legado vs log do script antigo
# ---------------------------------------------------------------------------


def ler_tabela_log_c4(caminho: Path) -> pd.DataFrame | None:
    """Tabela estratificada do log do script antigo (UTF-16); None se ausente/ilegível."""
    if not caminho.exists():
        return None
    for enc in ("utf-16", "utf-8"):
        try:
            linhas = caminho.read_text(encoding=enc).splitlines()
        except (UnicodeError, OSError):
            continue
        for i, l in enumerate(linhas):
            if l.strip().startswith("subgrupo_positivo"):
                cab = l.split()
                dados = []
                for r in linhas[i + 1:]:
                    partes = r.split()
                    if len(partes) != len(cab):
                        break
                    dados.append(partes)
                df = pd.DataFrame(dados, columns=cab)
                for col in cab[1:]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                return df
    return None


def comparar_com_log_c4(metricas_legado: pd.DataFrame, tabela_log: pd.DataFrame) -> tuple[int, int]:
    """(n_estratos_comparados, n_divergentes) em vp/fp/vn/fn."""
    chave = ["subgrupo_positivo", "delta_t", "recompensa", "pi"]
    conf = ["vp", "fp", "vn", "fn"]
    novo = metricas_legado[chave + conf].copy()
    antigo = tabela_log[chave + conf].copy()
    for df in (novo, antigo):
        for c in ("delta_t", "recompensa", "pi"):
            df[c] = df[c].round(6)
    j = novo.merge(antigo, on=chave, suffixes=("_novo", "_log"))
    div = int(sum((j[f"{c}_novo"] != j[f"{c}_log"]) for c in conf).gt(0).sum()) if len(j) else 0
    return len(j), div


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------


def _diretorio_saida_para(diretorio_entrada: Path) -> Path:
    m = _PADRAO_SUFIXO.search(diretorio_entrada.name)
    sufixo = m.group(1) if m else diretorio_entrada.name
    return Path(f"output/ablacao_{sufixo}")


def _tabela_criterio(y_true, pred, proba, md_test, pis: list[tuple[str, float]], mascara_extra=None) -> list[dict]:
    linhas = []
    for rotulo, pi in pis:
        m = np.isclose(md_test["pi"].to_numpy(), pi)
        if mascara_extra is not None:
            m = m & mascara_extra
        r = comparar_c7(y_true[m], {k: v[m] for k, v in pred.items()}, {k: v[m] for k, v in proba.items()})
        r.update({"pi": pi, "tipo_pi": rotulo, "n_linhas": int(m.sum())})
        linhas.append(r)
    return linhas


def main(diretorio_entrada: Path, sobrescrever: bool = False, referencia: str | None = None) -> None:
    """`referencia=None` usa a boa nas features da v5; um valor explícito é
    recusado nas do v4, que não têm referência."""
    diretorio_saida = _diretorio_saida_para(diretorio_entrada)
    if referencia == "ruim":  # a execução com a boa não é sobrescrita
        diretorio_saida = diretorio_saida.with_name(diretorio_saida.name + SUFIXOS_REFERENCIA["ruim"])
    caminho_metricas = diretorio_saida / "metricas_c1_c7.csv"
    if not sobrescrever and caminho_metricas.exists():
        raise SystemExit(f"{caminho_metricas} já existe -- recusando sobrescrever sem --sobrescrever.")
    caminho_f = diretorio_entrada / "features.parquet"
    caminho_m = diretorio_entrada / "metadados.parquet"
    faltando = [str(p) for p in (caminho_f, caminho_m) if not p.exists()]
    if faltando:
        raise SystemExit(f"Arquivos de features ausentes: {faltando}")

    print(f"=== Ablação C1-C7 (M2) + McNemar §5.4.5 sobre {diretorio_entrada} ===\n")
    features, metadados = carregar_dataset_m2(caminho_f, caminho_m)
    if metadados.duplicated(list(_CHAVE_JANELA)).any():
        raise SystemExit(f"Chave de janela {list(_CHAVE_JANELA)} não é única nos metadados.")
    mapa = classificar_colunas(list(features.columns))
    v5 = features_sao_v5(mapa)
    if referencia is not None and not v5:
        raise SystemExit("--referencia-fonte-c só vale para features da v5.")
    configs = montar_configuracoes(mapa, referencia or "boa")
    configuracoes = tuple(configs)
    x_total, y_total = preparar_matriz_treino(features, metadados)
    proibidas = set(metadados.columns) | set(_COLUNAS_EXCLUIDAS_FEATURES)
    if proibidas & set(x_total.columns):
        raise SystemExit(f"Vazamento de rótulo/metadados em X: {sorted(proibidas & set(x_total.columns))}")
    if set(mapa) != set(x_total.columns):
        raise SystemExit("Colunas de X e mapa de colunas divergem.")

    diretorio_saida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"coluna": list(mapa), "grupo": list(mapa.values())}).to_csv(diretorio_saida / "mapeamento_colunas.csv", index=False)
    print("1. MAPEAMENTO DE COLUNAS")
    for g in ("A", "B", *(("C_boa", "C_ruim", "C_antiga") if v5 else ("C",)), "cruzada"):
        print(f"  {g}: {[c for c, v in mapa.items() if v == g]}")
    if v5:
        print(f"  Fonte C em C3/C5/C6/C7: nova, referência {referencia or 'boa'}")
    for n in configuracoes:
        print(f"  {n}: {len(configs[n])} colunas")
    print(f"  C4 (A+B) tem {len(configs['C4'])} colunas; C4_legado (A+B+cruzadas, = ablacao_c4_sem_fonte_c) tem "
          f"{len(configs['C4_legado'])}: DIFERENTES -- o C4 antigo mantém as 3 cruzadas.")
    print()

    print("2. CONTEXTO")
    print(f"  Limiar de decisão: {LIMIAR_DECISAO} (corte implícito de XGBClassifier.predict; origem: "
          "m2_xgboost.treinar_xgboost / rodar_m2_grid_completo.py; não ajustado).")
    print("  Divisão treino/val/teste: storage.calcular_split, por JANELA (window_id 70/15/15) dentro de cada "
          "cenário/arquivo -- split intra-cenário: janelas do mesmo cenário aparecem em treino e teste (risco de "
          "otimismo; ver relatório de vazamento).")
    print(f"  Chave de pareamento: {list(_CHAVE_JANELA)} (única; pares comparados por posição no mesmo X_test).")
    print()

    sp = metadados["split"].to_numpy()
    m_train, m_val, m_test = sp == "train", sp == "val", sp == "test"
    md_test = metadados[m_test].reset_index(drop=True)
    y_test = y_total[m_test].to_numpy().astype(int)

    pred: dict[str, np.ndarray] = {}
    proba: dict[str, np.ndarray] = {}
    for nome in configuracoes:
        cols = configs[nome]
        t0 = time.perf_counter()
        modelo = treinar_xgboost(x_total.loc[m_train, cols], y_total[m_train], x_total.loc[m_val, cols], y_total[m_val], early_stopping_rounds=20)
        xt = x_total.loc[m_test, cols].reset_index(drop=True)
        pred[nome] = np.asarray(modelo.predict(xt)).astype(int)
        proba[nome] = modelo.predict_proba(xt)[:, 1]
        print(f"  {nome}: treinado em {time.perf_counter() - t0:.1f}s (melhor iteração {modelo.best_iteration})")
    print()

    pis_presentes = np.unique(md_test["pi"].to_numpy())
    pis: list[tuple[str, float]] = []
    pis_criterio: list[tuple[str, float]] = []
    for alvo in PI_CRITERIO:
        pi = resolver_pi(pis_presentes, alvo)
        if pi is None:
            print(f"AVISO: π={alvo} ausente no teste -- pulado.")
        else:
            pis_criterio.append(("criterio", pi))
    pi_ref = resolver_pi(pis_presentes, PI_REFERENCIA)
    if pi_ref is None:
        print(f"AVISO: π={PI_REFERENCIA} (referência) ausente no teste -- pulado.")
    pis = pis_criterio + ([("referencia", pi_ref)] if pi_ref is not None else [])

    # Métricas por (config, π)
    linhas = []
    for rotulo, pi in pis:
        m = np.isclose(md_test["pi"].to_numpy(), pi)
        for nome in configuracoes:
            linhas.append({"config": nome, "pi": pi, "tipo_pi": rotulo,
                           "descritivo": nome in NOME_DESCRITIVAS,
                           **metricas_binarias(y_test[m], pred[nome][m], proba[nome][m])})
    metricas = pd.DataFrame(linhas)
    metricas.to_csv(caminho_metricas, index=False)
    print("3. MÉTRICAS POR (config, π) -- todas as positivas vs negativas, teste pooled sobre Δt/recompensa/ρ/seeds")
    with pd.option_context("display.width", 220, "display.max_rows", None):
        print(metricas.to_string(index=False))
    print()

    # McNemar
    mc = pd.DataFrame(_tabela_criterio(y_test, pred, proba, md_test, pis_criterio))
    if not mc.empty:
        mc.to_csv(diretorio_saida / "mcnemar_c7_vs_melhor_isolada.csv", index=False)
    else:
        pd.DataFrame(columns=["pi"]).to_csv(diretorio_saida / "mcnemar_c7_vs_melhor_isolada.csv", index=False)
    print("4. McNEMAR EXATO -- C7 vs melhor isolada (C1-C3), por π")
    print(mc.to_string(index=False) if not mc.empty else "  (nenhum π do critério disponível)")
    print()
    print(f"5. CRITÉRIO §5.4.5: {avaliar_criterio(mc.to_dict('records'))} "
          f"({len(mc)} de {len(PI_CRITERIO)} níveis de π disponíveis)")
    if v5:
        print("  AVISO: este é o critério registrado para o v4, não o critério da v5 (docs/desenho_v5.md, §5).")
    print()

    # Duplicatas, vazamento, deduplicação
    # Só as colunas de C7: na v5, X tem atributos que nenhuma configuração junta.
    hashes_teste = hash_linhas(x_total.loc[m_test, configs["C7"]].reset_index(drop=True))
    hashes_treino = hash_linhas(x_total.loc[m_train, configs["C7"]])
    dup = relatorio_duplicatas(hashes_teste, md_test)
    dup.to_csv(diretorio_saida / "duplicatas_teste.csv", index=False)
    vaz = relatorio_vazamento(hashes_teste, hashes_treino, md_test)
    vaz.to_csv(diretorio_saida / "vazamento_treino_teste.csv", index=False)
    print("6. DUPLICATAS NO TESTE (vetor de features idêntico a outra linha do teste) -- por π e grupo")
    print(dup.to_string(index=False))
    print(f"  Total: {int(dup['n_duplicadas'].sum())} de {int(dup['n_linhas'].sum())} linhas "
          "-- o pooling do critério conta a mesma janela mais de uma vez (p-valores inflados).")
    print()
    print(f"7. VAZAMENTO TREINO->TESTE (vetor de {len(configs['C7'])} features do teste também presente no treino) -- só relatório")
    print(vaz.to_string(index=False))
    print()

    linhas_dedup = []
    for rotulo, pi in pis_criterio:
        m = np.isclose(md_test["pi"].to_numpy(), pi)
        unicos = mascara_dedup(hashes_teste[m], y_test[m])
        idx = np.where(m)[0][unicos]
        r = comparar_c7(y_test[idx], {k: v[idx] for k, v in pred.items()}, {k: v[idx] for k, v in proba.items()})
        r.update({"pi": pi, "n_total": int(m.sum()), "n_efetivo": int(unicos.sum())})
        linhas_dedup.append(r)
    dd = pd.DataFrame(linhas_dedup)
    dd.to_csv(diretorio_saida / "mcnemar_dedup.csv", index=False)
    print("8. SENSIBILIDADE POR DEDUPLICAÇÃO (uma linha por vetor único + y_true) -- NÃO é o critério")
    print(dd.to_string(index=False) if not dd.empty else "  (nenhum π do critério disponível)")
    print(f"  Resultado sobre deduplicados: {avaliar_criterio(linhas_dedup)} -- SENSIBILIDADE, não é o critério.")
    print()

    # Descritivo: estratos de recompensa
    rec = md_test["recompensa"].to_numpy()
    estratos = {"r=0.5": np.isclose(rec, 0.5), "r>=1.0": rec >= 1.0 - 1e-9}
    desc = []
    for nome_e, me in estratos.items():
        for rotulo, pi in pis:
            m = np.isclose(md_test["pi"].to_numpy(), pi) & me
            f1s = {n: metricas_binarias(y_test[m], pred[n][m], proba[n][m])["f1"] for n in configuracoes}
            iso, f_iso = melhor_isolada(f1s)
            desc.append({"estrato_recompensa": nome_e, "pi": pi, "tipo_pi": rotulo, "n_linhas": int(m.sum()),
                         **{f"f1_{n}": f for n, f in f1s.items()}, "melhor_isolada": iso,
                         "delta_f1_c7_menos_melhor_isolada": f1s["C7"] - f_iso if iso else float("nan")})
    pd.DataFrame(desc).to_csv(diretorio_saida / "descritivo_estrato_recompensa.csv", index=False)
    print("9. DESCRITIVO -- F1 por config × π × estrato de recompensa (sem p-valores)")
    with pd.option_context("display.width", 240, "display.max_columns", None):
        print(pd.DataFrame(desc).to_string(index=False))
    print()

    grupos = md_test["grupo"].to_numpy()
    sub = []
    for sg in ("positiva_ativa", "positiva_inativa"):
        for rotulo, pi in pis:
            m = np.isclose(md_test["pi"].to_numpy(), pi) & np.isin(grupos, ["negativa", sg])
            f1s = {n: metricas_binarias(y_test[m], pred[n][m], proba[n][m])["f1"] for n in configuracoes}
            iso, f_iso = melhor_isolada(f1s)
            sub.append({"subgrupo_positivo": sg, "pi": pi, "tipo_pi": rotulo, "n_linhas": int(m.sum()),
                        **{f"f1_{n}": f for n, f in f1s.items()}, "melhor_isolada": iso,
                        "delta_f1_c7_menos_melhor_isolada": f1s["C7"] - f_iso if iso else float("nan")})
    pd.DataFrame(sub).to_csv(diretorio_saida / "descritivo_subgrupo.csv", index=False)
    print("10. DESCRITIVO -- F1 por config × π × subgrupo positivo (negativas + subgrupo; sem p-valores)")
    with pd.option_context("display.width", 240, "display.max_columns", None):
        print(pd.DataFrame(sub).to_string(index=False))
    print()

    # Sanidade C4_legado vs log antigo
    print("11. SANIDADE -- C4_legado vs métricas do script antigo (log)")
    tabela_log = ler_tabela_log_c4(CAMINHO_LOG_C4)
    if tabela_log is None:
        print(f"  AVISO: log {CAMINHO_LOG_C4} ausente/ilegível -- comparação pulada.")
    else:
        previsoes = pd.DataFrame({"y_true": y_test, "y_pred": pred["C4_legado"], "y_proba": proba["C4_legado"],
                                  "grupo": md_test["grupo"].to_numpy(), "delta_t": md_test["delta_t"].to_numpy(),
                                  "recompensa": md_test["recompensa"].to_numpy(), "pi": md_test["pi"].to_numpy()})
        n, div = comparar_com_log_c4(calcular_metricas_m2(previsoes), tabela_log)
        print(f"  {n} estratos comparados (vp/fp/vn/fn); {div} divergentes."
              + ("" if div == 0 else " AVISO: divergência -- verificar (XGBoost pode variar entre execuções/ambientes)."))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diretorio-entrada", required=True,
                        help="Diretório de FEATURES já extraído (ex. output/features_agregadas_v4); sem default.")
    parser.add_argument("--sobrescrever", action="store_true",
                        help="Permite sobrescrever uma saída existente em output/ablacao_<versão>/.")
    parser.add_argument("--referencia-fonte-c", choices=REFERENCIAS, default=None,
                        help="Referência da Fonte C nova (só features da v5; padrão: boa). A saída da ruim vai para "
                        "uma pasta com sufixo _ref_ruim.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    main(Path(args.diretorio_entrada), sobrescrever=args.sobrescrever, referencia=args.referencia_fonte_c)
