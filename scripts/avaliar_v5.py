r"""Avaliação confirmatória da v5 (``docs/desenho_v5.md``, §4 e §5, com os
ajustes 1, 2, 3 e 5). Uma execução por cenário (pasta de features).

Um XGBoost por configuração, com os hiperparâmetros do M2, treinado com todas as
sementes e níveis de π juntos. A melhor fonte isolada (C1, C2 ou C3), δ e os
limiares de FPR saem da validação, por nível de π; o teste só entra em Δ, no IC
e nas métricas finais. Os modelos por semente são descritivos.

Uso (raiz do projeto):
    python -u -m scripts.avaliar_v5 --diretorio-entrada output/features_agregadas_<cenário>

Nunca sobrescreve uma saída nem avalia dados de piloto.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from scripts.ablacao_c1_c7_m2 import (
    NOME_DESCRITIVAS,
    REFERENCIAS,
    classificar_colunas,
    features_sao_v5,
    hash_linhas,
    metricas_binarias,
    montar_configuracoes,
    resolver_pi,
)
from scripts.features_agregadas_grid_completo import NOME_METADATA_DATASET
from scripts.gerar_dataset_producao_v4 import _git_commit_atual, _git_dirty
from scripts.gerar_dataset_v5 import ESCALAS_V5, montar_grade_v5
from src.pipeline.avaliacao_v5 import (
    COLUNAS_ESTRATO,
    ISOLADAS,
    MODOS_DELTA,
    PI_CRITERIO,
    PREVALENCIA_PRIMARIA,
    ap_ponderada,
    bootstrap_pareado,
    calcular_delta_minimo,
    categoria,
    escolher_melhor_isolada,
    estratos_bootstrap,
    ic_percentil,
    limiar_fpr,
    portao_duplicatas,
    precisao_na_prevalencia,
    regra_da_escala,
)
from src.pipeline.config import N_JANELAS_POR_CLASSE_PADRAO, expandir_grade
from src.pipeline.features_agregadas import SIGMA_REF_BOA, SIGMA_REF_RUIM
from src.pipeline.m2_xgboost import carregar_dataset_m2, preparar_matriz_treino, treinar_xgboost

NIVEL_IC = 0.9875
N_BOOTSTRAP = 2000
SEMENTE_BOOTSTRAP = 20261218
PI_REFERENCIA = 0.0
FPRS_ALVO = (0.01, 0.001)
PREVALENCIAS_OPERACAO = (0.01, 0.001)
LIMIAR_F1 = 0.5
EARLY_STOPPING = 20
_CHAVES_CENARIO = ("modo", "versao_sementes", "modo_fonte_b", "escala", "escala_fundo_b")
_EIXOS_CELULA = ("g", "pi", "delta_t", "recompensa", "rho", "beta", "seed")


def ler_cenario(diretorio_entrada: Path) -> dict:
    """Cenário gravado na geração, copiado para a pasta de features."""
    caminho = diretorio_entrada / NOME_METADATA_DATASET
    if not caminho.exists():
        raise SystemExit(f"{caminho} ausente: sem ele não se sabe o modo da Fonte B nem as escalas.")
    cenario = json.loads(caminho.read_text(encoding="utf-8"))
    faltando = [c for c in _CHAVES_CENARIO if c not in cenario]
    if faltando:
        raise SystemExit(f"{caminho} sem {faltando}: o dataset não é da v5.")
    if cenario["modo"] == "piloto":
        raise SystemExit("Dados de piloto não são avaliados: as previsões são registradas antes das métricas.")
    return cenario


def _grade_completa(metadados: pd.DataFrame) -> bool:
    """Todas as células da v5, com 1.000 janelas por classe."""
    contagem = metadados.groupby([*_EIXOS_CELULA, "classe"]).size()
    esperadas = {
        (*(c[e] for e in _EIXOS_CELULA), classe)
        for c in expandir_grade(montar_grade_v5())
        for classe in ("positiva", "negativa")
    }
    return set(contagem.index) == esperadas and bool((contagem == N_JANELAS_POR_CLASSE_PADRAO).all())


def motivos_descritivo(
    cenario: dict, parametros: dict, sigmas: dict | None, grade_completa: bool, git_commit: str, git_dirty: bool
) -> list[str]:
    """Por que a execução não é a confirmatória (§5); lista vazia se for."""
    checagens = [
        (cenario["modo"] == "producao", "dataset não é de produção"),
        (cenario.get("status") == "concluido", "geração do dataset não concluída"),
        (cenario["modo_fonte_b"] == "leitura_unica", "modo da Fonte B não é leitura_unica"),
        (cenario["versao_sementes"] == "v5", "sementes não são as da v5"),
        (cenario["escala"] in ESCALAS_V5 and cenario["escala"] == cenario["escala_fundo_b"],
         "fundo de A e de B fora das escalas ×1, ×10 e ×100"),
        (parametros["referencia_fonte_c"] == "boa", "referência da Fonte C não é a boa"),
        (sigmas == {"boa": SIGMA_REF_BOA, "ruim": SIGMA_REF_RUIM}, "σ das referências ausente ou fora do padrão"),
        (parametros["modo_delta"] == "teto", "modo_delta não é teto"),
        (parametros["nivel_ic"] == NIVEL_IC, "nível do IC não é 98,75%"),
        (parametros["n_bootstrap"] == N_BOOTSTRAP, "B não é 2.000"),
        (parametros["semente_bootstrap"] == SEMENTE_BOOTSTRAP, "semente do bootstrap fora do padrão"),
        (grade_completa, "grade incompleta"),
        (git_commit != "desconhecido" and not git_dirty, "código sem commit identificado ou com mudanças locais"),
    ]
    return [motivo for ok, motivo in checagens if not ok]


def _treinar(x: pd.DataFrame, y: np.ndarray, treino: np.ndarray, validacao: np.ndarray, colunas: list[str]):
    """Modelo e escores de todas as linhas de ``x``."""
    modelo = treinar_xgboost(
        x.loc[treino, colunas], y[treino], x.loc[validacao, colunas], y[validacao], early_stopping_rounds=EARLY_STOPPING
    )
    return modelo, modelo.predict_proba(x[colunas])[:, 1].astype(float)


def avaliar_nivel(
    y: np.ndarray, escores: dict[str, np.ndarray], md: pd.DataFrame, parametros: dict
) -> tuple[dict, list[dict], list[dict]]:
    """Critério, secundárias e ponto de operação de um nível de π. Recebe só as
    linhas de validação e teste desse nível."""
    val, teste = ((md["split"] == s).to_numpy() for s in ("val", "test"))
    ap_val = {n: ap_ponderada(y[val], e[val]) for n, e in escores.items()}
    melhor = escolher_melhor_isolada(ap_val)
    delta_minimo = calcular_delta_minimo(ap_val[melhor], parametros["modo_delta"])

    # ordem canônica: o sorteio não depende da ordem dos arquivos e, como a
    # semente é a mesma, reamostra as mesmas janelas em todos os níveis de π
    ordem = md[teste].sort_values([*COLUNAS_ESTRATO, "window_id"]).index.to_numpy()
    y_t = y[ordem]
    ap_c7, ap_melhor = (ap_ponderada(y_t, escores[n][ordem]) for n in ("C7", melhor))
    diferenca = ap_c7 - ap_melhor
    replicas = bootstrap_pareado(
        y_t, escores["C7"][ordem], escores[melhor][ordem], estratos_bootstrap(md.loc[ordem]),
        parametros["n_bootstrap"], parametros["semente_bootstrap"],
    )
    inferior, superior = ic_percentil(replicas, parametros["nivel_ic"])
    principal = {
        "melhor_isolada": melhor, "ap_best_validacao": ap_val[melhor], "delta_minimo": delta_minimo,
        "ap_c7_teste": ap_c7, "ap_melhor_teste": ap_melhor, "diferenca": diferenca,
        "ic_inferior": inferior, "ic_superior": superior,
        "categoria": categoria(diferenca, inferior, superior, delta_minimo),
        "delta_fora_do_ic": not inferior <= diferenca <= superior,
        "ap_c7_teste_1_1": ap_ponderada(y_t, escores["C7"][ordem], None),
        "ap_melhor_teste_1_1": ap_ponderada(y_t, escores[melhor][ordem], None),
        "n_positivas_teste": int(y_t.sum()), "n_negativas_teste": int((y_t == 0).sum()),
    }

    grupo = md["grupo"].to_numpy()
    secundarias, operacao = [], []
    for nome, e in escores.items():
        base = {"config": nome, "descritiva": nome in NOME_DESCRITIVAS}
        pred = e > LIMIAR_F1
        m = metricas_binarias(y[teste], pred[teste], e[teste])
        recall = {g: pred[teste & (grupo == g)] for g in ("positiva_ativa", "positiva_inativa")}
        secundarias.append({
            **base, "ap_validacao": ap_val[nome], "ap_teste": ap_ponderada(y[teste], e[teste]),
            "ap_teste_1_1": ap_ponderada(y[teste], e[teste], None), "auroc": m["auroc"], "f1": m["f1"],
            "fpr_limiar_05": m["fpr"], "recall": m["recall"],
            **{f"recall_{g}": float(v.mean()) if len(v) else float("nan") for g, v in recall.items()},
            **{f"n_{g}": len(v) for g, v in recall.items()},
        })
        for alvo in FPRS_ALVO:
            limiar = limiar_fpr(e[val & (y == 0)], alvo)
            tpr, fpr = (float((e[teste & (y == c)] > limiar).mean()) for c in (1, 0))
            operacao.append({
                **base, "fpr_alvo": alvo, "limiar": limiar, "tpr": tpr, "fpr_realizada": fpr,
                "alarmes_falsos_por_1000": 1000 * fpr,
                **{f"precisao_prev_{p:g}": precisao_na_prevalencia(tpr, fpr, p) for p in PREVALENCIAS_OPERACAO},
            })
    return principal, secundarias, operacao


def _dispersao(x: pd.DataFrame, y: np.ndarray, md: pd.DataFrame, configs: dict, melhores: dict[float, str]) -> pd.DataFrame:
    """Δ de modelos treinados, parados e testados em uma única semente. O
    contraste é o do modelo principal, sem nova seleção da isolada."""
    linhas = []
    for seed in sorted(md["seed"].unique()):
        da_semente = (md["seed"] == seed).to_numpy()
        treino, val, teste = (da_semente & (md["split"] == s).to_numpy() for s in ("train", "val", "test"))
        escores = {n: _treinar(x, y, treino, val, configs[n])[1] for n in (*sorted(set(melhores.values())), "C7")}
        for pi, melhor in melhores.items():
            m = teste & (md["pi"] == pi).to_numpy()
            ap_c7, ap_melhor = (ap_ponderada(y[m], escores[n][m]) for n in ("C7", melhor))
            linhas.append({"seed": int(seed), "pi": pi, "melhor_isolada": melhor, "ap_c7_teste": ap_c7,
                           "ap_melhor_teste": ap_melhor, "diferenca": ap_c7 - ap_melhor})
    return pd.DataFrame(linhas)


def diretorio_saida_padrao(entrada: Path, referencia: str, modo_delta: str, nivel_ic: float) -> Path:
    sufixo = entrada.name.removeprefix("features_agregadas_")
    return Path(f"output/avaliacao_{sufixo}_ref_{referencia}_delta_{modo_delta}_ic_{100 * nivel_ic:g}")


def avaliar(
    diretorio_entrada: Path,
    diretorio_saida: Path,
    referencia: str = "boa",
    modo_delta: str = "teto",
    nivel_ic: float = NIVEL_IC,
    n_bootstrap: int = N_BOOTSTRAP,
    semente_bootstrap: int = SEMENTE_BOOTSTRAP,
) -> dict[str, pd.DataFrame]:
    """Avalia um cenário e grava as saídas. Só imprime o portão e o andamento;
    nenhuma métrica."""
    if diretorio_saida.exists():
        raise SystemExit(f"{diretorio_saida} já existe; a avaliação nunca sobrescreve.")
    cenario = ler_cenario(diretorio_entrada)
    git_commit, git_dirty = _git_commit_atual(), _git_dirty()

    features, md = carregar_dataset_m2(diretorio_entrada / "features.parquet", diretorio_entrada / "metadados.parquet")
    mapa = classificar_colunas(list(features.columns))
    if not features_sao_v5(mapa):
        raise SystemExit("As features não são da v5 (falta a Fonte C nova).")
    configs = montar_configuracoes(mapa, referencia)
    x, y_serie = preparar_matriz_treino(features, md)
    y = y_serie.to_numpy()
    vazadas = set(x.columns) & set(md.columns)
    if vazadas:
        raise SystemExit(f"Metadados entre as features: {sorted(vazadas)}")

    portao = portao_duplicatas(hash_linhas(x[configs["C7"]]), md)
    print("Portão de duplicatas (colunas de C7):")
    print(portao.to_string(index=False))
    if portao["aborta"].any():
        raise SystemExit(f"Portão de duplicatas: abortado por {portao.loc[portao['aborta'], 'verificacao'].tolist()}.")

    split = md["split"].to_numpy()
    modelos, escores = {}, {}
    for nome, colunas in configs.items():
        modelos[nome], escores[nome] = _treinar(x, y, split == "train", split == "val", colunas)
        print(f"  {nome}: treinado ({len(colunas)} colunas)")

    parametros = {
        "referencia_fonte_c": referencia, "modo_delta": modo_delta, "nivel_ic": nivel_ic,
        "n_bootstrap": n_bootstrap, "semente_bootstrap": semente_bootstrap,
        "estratos_bootstrap": list(COLUNAS_ESTRATO), "prevalencia_primaria": PREVALENCIA_PRIMARIA,
        "prevalencias_operacao": list(PREVALENCIAS_OPERACAO), "fprs_alvo": list(FPRS_ALVO), "limiar_f1": LIMIAR_F1,
        "pi_criterio": list(PI_CRITERIO), "pi_referencia": PI_REFERENCIA, "early_stopping_rounds": EARLY_STOPPING,
    }
    identificacao = {"modo_fonte_b": cenario["modo_fonte_b"], "escala": cenario["escala"],
                     "escala_fundo_b": cenario["escala_fundo_b"], "referencia_fonte_c": referencia}

    principal, secundarias, operacao = [], [], []
    melhores: dict[float, str] = {}
    presentes = md["pi"].unique()
    for alvo in (*PI_CRITERIO, PI_REFERENCIA):
        pi = resolver_pi(presentes, alvo)
        if pi is None:
            print(f"AVISO: π={alvo} ausente.")
            continue
        m = (md["pi"] == pi).to_numpy() & (split != "train")
        nivel, sec, op = avaliar_nivel(
            y[m], {n: e[m] for n, e in escores.items()}, md[m].reset_index(drop=True), parametros
        )
        chave = {**identificacao, "pi": pi, "tipo_pi": "referencia" if alvo == PI_REFERENCIA else "criterio"}
        principal.append({**chave, **nivel})
        secundarias += [{**chave, **linha} for linha in sec]
        operacao += [{**chave, **linha} for linha in op]
        melhores[pi] = nivel["melhor_isolada"]
        print(f"  π={pi:g}: avaliado")

    tabela = pd.DataFrame(principal)
    categorias = tabela.loc[tabela["tipo_pi"] == "criterio", "categoria"].tolist()
    caminho_ref = diretorio_entrada / "parametros_referencia.json"
    parametros_ref = json.loads(caminho_ref.read_text(encoding="utf-8")) if caminho_ref.exists() else {}
    motivos = motivos_descritivo(
        cenario, parametros, parametros_ref.get("sigma"), _grade_completa(md), git_commit, git_dirty
    )
    papel = "descritivo" if motivos else "confirmatorio"
    regra = pd.DataFrame([{
        **identificacao, "regra": regra_da_escala(categorias),
        **{f"n_{c}": categorias.count(c) for c in ("superior", "equivalente", "inferior", "inconclusivo")},
        "papel": papel,
    }])
    dispersao = _dispersao(x, y, md, configs, melhores)

    saidas = {
        "principal": tabela, "regra_por_escala": regra, "secundarias": pd.DataFrame(secundarias),
        "ponto_de_operacao": pd.DataFrame(operacao),
        "dispersao_por_semente": dispersao.assign(**identificacao), "portao": portao,
    }
    registro = {
        **parametros, "papel": papel, "motivos_descritivo": motivos, "cenario": cenario,
        "parametros_referencia": parametros_ref, "configuracoes": configs,
        "hiperparametros": {k: v if isinstance(v, (str, int, bool)) else repr(v)
                            for k, v in modelos["C7"].get_params().items()},
        "melhor_iteracao": {n: int(modelo.best_iteration) for n, modelo in modelos.items()},
        "diretorio_entrada": str(diretorio_entrada), "git_commit": git_commit, "git_dirty": git_dirty,
        "versoes": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                    "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
        "data": datetime.now(timezone.utc).isoformat(),
    }
    texto = json.dumps(registro, indent=2, ensure_ascii=False)
    diretorio_saida.mkdir(parents=True)
    for nome, df in saidas.items():
        df.to_csv(diretorio_saida / f"{nome}.csv", index=False)
    (diretorio_saida / "parametros.json").write_text(texto, encoding="utf-8")
    return saidas


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diretorio-entrada", type=Path, required=True, help="Pasta de features da v5.")
    parser.add_argument("--diretorio-saida", type=Path, default=None,
                        help="Pasta nova; padrão: output/avaliacao_<cenário>_ref_..._delta_..._ic_...")
    parser.add_argument("--referencia-fonte-c", choices=REFERENCIAS, default="boa")
    parser.add_argument("--modo-delta", choices=MODOS_DELTA, default="teto")
    parser.add_argument("--nivel-ic", type=float, choices=(NIVEL_IC, 0.95), default=NIVEL_IC)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--semente-bootstrap", type=int, default=SEMENTE_BOOTSTRAP)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam π nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    saida = args.diretorio_saida or diretorio_saida_padrao(
        args.diretorio_entrada, args.referencia_fonte_c, args.modo_delta, args.nivel_ic
    )
    tabelas = avaliar(args.diretorio_entrada, saida, args.referencia_fonte_c, args.modo_delta, args.nivel_ic,
                      args.n_bootstrap, args.semente_bootstrap)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        for nome in ("principal", "regra_por_escala"):
            print(f"\n=== {nome} ===")
            print(tabelas[nome].to_string(index=False))
    print(f"\nSaídas em {saida}")


if __name__ == "__main__":
    main()
