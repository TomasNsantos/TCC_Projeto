r"""Regressão logística como segundo detector da v5 (seção 4 de
``docs/registro_analises_descritivas_v5.md``).

Análise descritiva: a conclusão por escala depende de o detector ser o XGBoost?
Mesmas configurações (referência boa), δ, categorias e regra por escala do
confirmatório, com ``avaliar_nivel`` de ``scripts/avaliar_v5.py``. O treino e o
pré-processamento usam só ``train``; a validação serve à escolha da melhor isolada, a
δ e aos limiares.

Uso (raiz do projeto):
    python -u -m scripts.regressao_logistica_v5 --diretorio-entrada output/features_agregadas_<cenário>

Aceita leitura única ×1, ×10, ×100 e o oráculo esparso (A ×1, B ×0,1). Saída nova em
``output/logistica_<cenário>/``, gravada só no fim.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.ablacao_c1_c7_m2 import (
    classificar_colunas,
    features_sao_v5,
    hash_linhas,
    montar_configuracoes,
    resolver_pi,
)
from scripts.avaliar_v5 import (
    FPRS_ALVO,
    LIMIAR_F1,
    N_BOOTSTRAP,
    NIVEL_IC,
    PI_REFERENCIA,
    PREVALENCIAS_OPERACAO,
    SEMENTE_BOOTSTRAP,
    avaliar_nivel,
    ler_cenario,
)
from scripts.gerar_dataset_producao_v4 import _git_commit_atual, _git_dirty
from scripts.gerar_dataset_v5 import ESCALAS_V5
from src.pipeline.avaliacao_v5 import (
    COLUNAS_ESTRATO,
    PI_CRITERIO,
    PREVALENCIA_PRIMARIA,
    ap_ponderada,
    portao_duplicatas,
    regra_da_escala,
)
from src.pipeline.m2_xgboost import carregar_dataset_m2, preparar_matriz_treino

DETECTOR = "logistica"
CENARIOS = (*((escala, escala) for escala in ESCALAS_V5), (1, 0.1))
"""``(escala, escala_fundo_b)`` aceitos, sempre em leitura única."""
HIPERPARAMETROS = {"C": 1.0, "l1_ratio": 0.0, "solver": "lbfgs", "max_iter": 5000, "tol": 1e-4, "class_weight": None}
"""``l1_ratio=0`` é L2 puro; no scikit-learn 1.9, ``penalty="l2"`` está depreciado."""


class Bloco(NamedTuple):
    """Indicador de ausência de um bloco e o que cobre os NaN dele."""

    indicador: str
    origem: str
    flag_vazia: str | None


BLOCOS = {
    "A": Bloco("ind_a_iet_indefinido", "fonte_a_iet_media", "fonte_a_vazia"),
    "B": Bloco("ind_b_iet_indefinido", "fonte_b_iet_media", "fonte_b_vazia"),
    "cruzada": Bloco("ind_coordenacao_indefinida", "tau_kendall_ab", None),
}


# --- Pré-processamento -----------------------------------------------------


def com_indicadores(x: pd.DataFrame) -> pd.DataFrame:
    """Flags em 0/1 e um indicador por bloco presente em ``x``, criado antes de
    imputar. Aborta se houver NaN não coberto.

    A cobertura é por bloco: um NaN da Fonte A só é explicado pelo indicador ou pela
    flag de fonte vazia da própria Fonte A, e assim por diante. Coluna sem bloco
    (Fonte C) não pode ter NaN.
    """
    ausente = x.isna()
    saida = x.astype(float)
    cobertura = {}
    for grupo, bloco in BLOCOS.items():
        if bloco.origem not in x.columns:
            continue
        coberta = ausente[bloco.origem].to_numpy()
        saida[bloco.indicador] = coberta.astype(float)
        if bloco.flag_vazia in x.columns:
            coberta = coberta | (saida[bloco.flag_vazia] == 1).to_numpy()
        cobertura[grupo] = coberta
    sem_bloco = np.zeros(len(x), dtype=bool)
    descobertas = {}
    for coluna, grupo in classificar_colunas(list(x.columns)).items():
        n = int((ausente[coluna].to_numpy() & ~cobertura.get(grupo, sem_bloco)).sum())
        if n:
            descobertas[coluna] = n
    if descobertas:
        raise SystemExit(f"NaN sem indicador nem flag do próprio bloco (coluna: linhas): {descobertas}")
    return saida


class Preprocessador(NamedTuple):
    """Medianas e padronização, ajustadas só no treino."""

    medianas: pd.Series
    escala: StandardScaler

    def aplicar(self, x: pd.DataFrame) -> np.ndarray:
        z = self.escala.transform(x.fillna(self.medianas))
        if not np.isfinite(z).all():
            raise SystemExit("O pré-processamento deixou NaN ou infinito.")
        return z


def ajustar_preprocessador(x_treino: pd.DataFrame) -> Preprocessador:
    """Coluna constante fica com escala 1 no ``StandardScaler`` e vira zero."""
    vazias = x_treino.columns[x_treino.isna().all()].tolist()
    if vazias:
        raise SystemExit(f"Colunas só com NaN no treino, sem mediana: {vazias}")
    medianas = x_treino.median()
    return Preprocessador(medianas, StandardScaler().fit(x_treino.fillna(medianas)))


# --- Modelo ----------------------------------------------------------------


def treinar_logistica(z: np.ndarray, y: np.ndarray, nome: str) -> LogisticRegression:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            return LogisticRegression(**HIPERPARAMETROS).fit(z, y)
        except ConvergenceWarning as aviso:
            raise SystemExit(f"{nome}: a regressão logística não convergiu. {aviso}") from None


# --- Relatórios ------------------------------------------------------------


def tabela_ausentes(x: pd.DataFrame, md: pd.DataFrame) -> pd.DataFrame:
    """Fração de NaN no treino por coluna original, grupo e π."""
    treino = (md["split"] == "train").to_numpy()
    chaves = [md.loc[treino, c].to_numpy() for c in ("grupo", "pi")]
    grupos = x[treino].isna().groupby(chaves)
    fracao = grupos.mean().rename_axis(index=["grupo", "pi"], columns="coluna").stack().rename("fracao_nan").reset_index()
    n = grupos.size().rename_axis(["grupo", "pi"]).rename("n_linhas").reset_index()
    return fracao.merge(n, on=["grupo", "pi"], validate="many_to_one")[["coluna", "grupo", "pi", "n_linhas", "fracao_nan"]]


def conferir_saturacao(
    y: np.ndarray, split: np.ndarray, proba: dict[str, np.ndarray], margem: dict[str, np.ndarray]
) -> list[dict]:
    """Probabilidades arredondadas para 1,0 criam empates que a
    ``decision_function`` não tem. Só para registro; a avaliação usa a probabilidade."""
    teste = split == "test"
    return [
        {"config": nome,
         **{f"n_{classe}_escore_1_{s}": int((p[(split == s) & (y == rotulo)] == 1.0).sum())
            for s in ("val", "test") for classe, rotulo in (("positivas", 1), ("negativas", 0))},
         "ap_teste_probabilidade": ap_ponderada(y[teste], p[teste]),
         "ap_teste_decision_function": ap_ponderada(y[teste], margem[nome][teste])}
        for nome, p in proba.items()
    ]


# --- Execução --------------------------------------------------------------


def validar_cenario(cenario: dict) -> None:
    if cenario["modo"] != "producao" or cenario.get("status") != "concluido" or cenario["versao_sementes"] != "v5":
        raise SystemExit("Só dados de produção da v5, com a geração concluída.")
    if cenario["modo_fonte_b"] != "leitura_unica" or (cenario["escala"], cenario["escala_fundo_b"]) not in CENARIOS:
        raise SystemExit("Só leitura única em ×1, ×10, ×100 e o oráculo esparso (A ×1, B ×0,1).")


def executar(diretorio_entrada: Path, diretorio_saida: Path) -> dict[str, pd.DataFrame]:
    """Treina e avalia um cenário e grava as saídas."""
    if diretorio_saida.exists():
        raise SystemExit(f"{diretorio_saida} já existe; o script nunca sobrescreve.")
    cenario = ler_cenario(diretorio_entrada)
    validar_cenario(cenario)
    git_commit = _git_commit_atual()
    if git_commit == "desconhecido" or _git_dirty():
        raise SystemExit("Repositório com mudanças locais ou commit desconhecido.")

    features, md = carregar_dataset_m2(diretorio_entrada / "features.parquet", diretorio_entrada / "metadados.parquet")
    mapa = classificar_colunas(list(features.columns))
    if not features_sao_v5(mapa):
        raise SystemExit("As features não são da v5 (falta a Fonte C nova).")
    configs = montar_configuracoes(mapa, "boa")
    x, y_serie = preparar_matriz_treino(features, md)
    y = y_serie.to_numpy()
    vazadas = set(x.columns) & set(md.columns)
    if vazadas:
        raise SystemExit(f"Metadados entre as features: {sorted(vazadas)}")
    niveis = {alvo: resolver_pi(md["pi"].unique(), alvo) for alvo in (*PI_CRITERIO, PI_REFERENCIA)}
    if None in niveis.values():
        raise SystemExit(f"Níveis de π ausentes: {[a for a, pi in niveis.items() if pi is None]}")

    portao = portao_duplicatas(hash_linhas(x[configs["C7"]]), md)
    print("Portão de duplicatas (colunas de C7):")
    print(portao.to_string(index=False))
    if portao["aborta"].any():
        raise SystemExit(f"Portão de duplicatas: abortado por {portao.loc[portao['aborta'], 'verificacao'].tolist()}.")

    split = md["split"].to_numpy()
    treino = split == "train"
    proba, margem, n_iter, preprocessamento = {}, {}, {}, {}
    for nome, colunas in configs.items():
        t = time.perf_counter()
        x_config = com_indicadores(x[colunas])
        pre = ajustar_preprocessador(x_config[treino])
        z = pre.aplicar(x_config)
        modelo = treinar_logistica(z[treino], y[treino], nome)
        proba[nome] = modelo.predict_proba(z)[:, 1]
        margem[nome] = modelo.decision_function(z)
        n_iter[nome] = int(modelo.n_iter_[0])
        preprocessamento[nome] = {
            coluna: {"mediana": float(mediana), "media": float(media), "escala": float(escala)}
            for coluna, mediana, media, escala in zip(x_config, pre.medianas, pre.escala.mean_, pre.escala.scale_)
        }
        print(f"  {nome}: {x_config.shape[1]} colunas, {n_iter[nome]} iterações, {time.perf_counter() - t:.0f} s", flush=True)

    parametros = {
        "referencia_fonte_c": "boa", "modo_delta": "teto", "nivel_ic": NIVEL_IC, "n_bootstrap": N_BOOTSTRAP,
        "semente_bootstrap": SEMENTE_BOOTSTRAP, "estratos_bootstrap": list(COLUNAS_ESTRATO),
        "prevalencia_primaria": PREVALENCIA_PRIMARIA, "prevalencias_operacao": list(PREVALENCIAS_OPERACAO),
        "fprs_alvo": list(FPRS_ALVO), "limiar_f1": LIMIAR_F1, "pi_criterio": list(PI_CRITERIO),
        "pi_referencia": PI_REFERENCIA,
    }
    identificacao = {"modo_fonte_b": cenario["modo_fonte_b"], "escala": cenario["escala"],
                     "escala_fundo_b": cenario["escala_fundo_b"], "referencia_fonte_c": "boa"}
    principal, secundarias, operacao, saturacao = [], [], [], []
    for alvo, pi in niveis.items():
        m = (md["pi"] == pi).to_numpy() & ~treino
        nivel, sec, op = avaliar_nivel(
            y[m], {n: e[m] for n, e in proba.items()}, md[m].reset_index(drop=True), parametros
        )
        chave = {**identificacao, "pi": pi, "tipo_pi": "referencia" if alvo == PI_REFERENCIA else "criterio"}
        principal.append({**chave, **nivel})
        secundarias += [{**chave, **linha} for linha in sec]
        operacao += [{**chave, **linha} for linha in op]
        saturacao += [{"pi": pi, **linha} for linha in conferir_saturacao(
            y[m], split[m], {n: e[m] for n, e in proba.items()}, {n: e[m] for n, e in margem.items()})]
        print(f"  π={pi:g}: avaliado", flush=True)

    tabela = pd.DataFrame(principal)
    categorias = tabela.loc[tabela["tipo_pi"] == "criterio", "categoria"].tolist()
    regra = pd.DataFrame([{
        **identificacao, "regra": regra_da_escala(categorias),
        **{f"n_{c}": categorias.count(c) for c in ("superior", "equivalente", "inferior", "inconclusivo")},
        "papel": "descritivo",
    }])
    usadas = [c for c in x.columns if any(c in colunas for colunas in configs.values())]
    saidas = {
        "principal": tabela.assign(detector=DETECTOR), "regra_por_escala": regra.assign(detector=DETECTOR),
        "secundarias": pd.DataFrame(secundarias).assign(detector=DETECTOR),
        "ponto_de_operacao": pd.DataFrame(operacao).assign(detector=DETECTOR),
        "ausentes": tabela_ausentes(x[usadas], md), "portao": portao,
    }
    registro = {
        "detector": DETECTOR, "papel": "descritivo", **parametros, "cenario": cenario, "configuracoes": configs,
        "indicadores": {b.indicador: f"{b.origem} é NaN" for b in BLOCOS.values()},
        "preprocessamento": preprocessamento, "hiperparametros": HIPERPARAMETROS, "penalizacao": "L2",
        "n_iter": n_iter, "conferencia_escores": saturacao,
        "diretorio_entrada": str(diretorio_entrada), "git_commit": git_commit,
        "versoes": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                    "sklearn": sklearn.__version__},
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam π nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    saida = Path("output") / f"logistica_{args.diretorio_entrada.name.removeprefix('features_agregadas_')}"
    tabelas = executar(args.diretorio_entrada, saida)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        for nome in ("principal", "regra_por_escala"):
            print(f"\n=== {nome} ===")
            print(tabelas[nome].to_string(index=False))
    print(f"\nSaídas em {saida}")


if __name__ == "__main__":
    main()
