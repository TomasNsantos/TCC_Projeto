r"""Split entre cenários da v5 (seção 3 de ``docs/registro_analises_descritivas_v5.md``).

Análise descritiva: o detector reconhece um tipo de ataque que não viu no treino?
Cada uma das 6 partições exclui um nível inteiro de recompensa ou de ρ (3 das 9
células). Três modelos por configuração, testados nas mesmas janelas, as de ``test``
das células excluídas:

- ``referencia``: treino e validação nas 9 células, como no confirmatório;
- ``controle``: 9 células, só com ``window_id % 3 != 0`` no treino e na validação;
- ``fora``: treino e validação só nas 6 células mantidas.

As quedas são sempre AP(referência) − AP(fora) e AP(controle) − AP(fora): **valor
positivo significa que o detector piorou no cenário não visto**. A melhor fonte
isolada é escolhida por partição e por nível de π. Não há δ, categoria nem rótulo.

A referência precisa reproduzir a ``ap_teste`` do confirmatório; se não reproduzir, a
execução para antes de qualquer outro treino.

Uso (raiz do projeto):
    python -u -m scripts.split_entre_cenarios_v5 --diretorio-entrada output/features_agregadas_<cenário>

Saída nova em ``output/split_cenarios_<cenário>/``, gravada só no fim. O console mostra
andamento, tempos, portão e trava; nenhuma outra métrica.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed

from scripts.ablacao_c1_c7_m2 import (
    NOME_DESCRITIVAS,
    classificar_colunas,
    features_sao_v5,
    hash_linhas,
    montar_configuracoes,
    resolver_pi,
)
from scripts.avaliar_v5 import (
    LIMIAR_F1,
    N_BOOTSTRAP,
    NIVEL_IC,
    PI_REFERENCIA,
    SEMENTE_BOOTSTRAP,
    _treinar,
    diretorio_saida_padrao,
    ler_cenario,
)
from scripts.gerar_dataset_producao_v4 import _git_commit_atual, _git_dirty
from scripts.gerar_dataset_v5 import ESCALAS_V5
from src.pipeline.avaliacao_v5 import (
    COLUNAS_ESTRATO,
    ISOLADAS,
    PI_CRITERIO,
    PREVALENCIA_PRIMARIA,
    ap_ponderada,
    bootstrap_pareado,
    escolher_melhor_isolada,
    estratos_bootstrap,
    ic_percentil,
    limiar_fpr,
    portao_duplicatas,
)
from src.pipeline.config import RECOMPENSAS_V5, RHOS_V5
from src.pipeline.m2_xgboost import carregar_dataset_m2, preparar_matriz_treino

PARTICOES: tuple[tuple[str, float], ...] = (
    *(("recompensa", r) for r in RECOMPENSAS_V5),
    *(("rho", r) for r in RHOS_V5),
)
"""``(eixo, nível excluído)``."""
MODELOS = ("referencia", "controle", "fora")
GRUPOS = ("positiva_ativa", "positiva_inativa", "negativa")
FPR_ALVO = 0.01
TOLERANCIA_TRAVA = 1e-6
N_JOBS_PADRAO = 4


class Mascaras(NamedTuple):
    """Linhas de treino, validação e teste."""

    treino: np.ndarray
    validacao: np.ndarray
    teste: np.ndarray


class Contraste(NamedTuple):
    """AP(a) − AP(b) nas mesmas janelas, à espera do IC."""

    y: np.ndarray
    escore_a: np.ndarray
    escore_b: np.ndarray
    estratos: np.ndarray


# --- Partições -------------------------------------------------------------


def mascaras_referencia(md: pd.DataFrame) -> Mascaras:
    split = md["split"].to_numpy()
    return Mascaras(split == "train", split == "val", split == "test")


def mascaras_controle(md: pd.DataFrame) -> Mascaras:
    """As 9 células com cerca de 2/3 das janelas no treino e na validação."""
    base = mascaras_referencia(md)
    mantidas = (md["window_id"] % 3 != 0).to_numpy()
    return Mascaras(base.treino & mantidas, base.validacao & mantidas, base.teste)


def mascaras_fora(md: pd.DataFrame, eixo: str, nivel: float) -> Mascaras:
    """Treino e validação nas 6 células mantidas; teste nas 3 excluídas."""
    base = mascaras_referencia(md)
    excluida = np.isclose(md[eixo], nivel)
    n_celulas = len(md[["recompensa", "rho"]].drop_duplicates())
    n_excluidas = len(md.loc[excluida, ["recompensa", "rho"]].drop_duplicates())
    if (n_celulas, n_excluidas) != (9, 3):
        raise SystemExit(f"{eixo}={nivel:g} exclui {n_excluidas} de {n_celulas} células; o esperado é 3 de 9.")
    return Mascaras(base.treino & ~excluida, base.validacao & ~excluida, base.teste & excluida)


# --- Trava -----------------------------------------------------------------


def conferir_trava(ap_referencia: pd.DataFrame, secundarias: pd.DataFrame) -> pd.DataFrame:
    """Compara ``ap_teste`` (teste completo) com a do confirmatório.

    ``ok`` exige exatamente uma linha correspondente por configuração e π, com
    diferença absoluta de até ``TOLERANCIA_TRAVA``; NaN não passa.
    """
    linhas = []
    for r in ap_referencia.itertuples():
        iguais = secundarias[(secundarias["config"] == r.config) & np.isclose(secundarias["pi"], r.pi)]
        confirmatorio = float(iguais["ap_teste"].iloc[0]) if len(iguais) == 1 else float("nan")
        diferenca = abs(r.ap_teste - confirmatorio)
        linhas.append({"config": r.config, "pi": r.pi, "ap_teste_referencia": r.ap_teste,
                       "ap_teste_confirmatorio": confirmatorio, "linhas_no_confirmatorio": len(iguais),
                       "diferenca_absoluta": diferenca, "ok": bool(diferenca <= TOLERANCIA_TRAVA)})
    return pd.DataFrame(linhas)


# --- Medidas ---------------------------------------------------------------


def medir_nivel(
    y: np.ndarray, escores: dict[str, dict[str, np.ndarray]], md: pd.DataFrame, mascaras: dict[str, Mascaras]
) -> tuple[list[dict], list[dict], list[tuple[dict, Contraste]], list[tuple[dict, Contraste]]]:
    """Medidas de uma partição em um nível de π, ainda sem os ICs.

    Recebe só as linhas desse nível. ``escores[modelo][config]`` e
    ``mascaras[modelo]`` cobrem ``MODELOS``; o teste é o de ``fora`` para os três,
    e cada modelo usa a sua própria validação. A melhor isolada, no teste e na
    validação, é a deste nível de π nesta partição.

    Returns
    -------
    tuple
        Linhas de AP, linhas do ponto de operação e os contrastes das quedas e do
        ganho. Queda = AP(referência ou controle) − AP(fora): positiva quando o
        detector piorou no cenário não visto.
    """
    # ordem canônica de avaliar_nivel: com a mesma semente, as mesmas janelas são
    # reamostradas em todos os contrastes e níveis de π
    teste = mascaras["fora"].teste
    ordem = md[teste].sort_values([*COLUNAS_ESTRATO, "window_id"]).index.to_numpy()
    y_t, estratos = y[ordem], estratos_bootstrap(md.loc[ordem])
    grupo_t = md["grupo"].to_numpy()[ordem]
    contagens = {f"n_{g}": int((grupo_t == g).sum()) for g in GRUPOS}

    aps, operacao = [], []
    ap_teste: dict[tuple[str, str], float] = {}
    ap_val_fora: dict[str, float] = {}
    for modelo in MODELOS:
        val = mascaras[modelo].validacao
        for config, e in escores[modelo].items():
            base = {"modelo": modelo, "config": config, "descritiva": config in NOME_DESCRITIVAS}
            e_t = e[ordem]
            ap_val = ap_ponderada(y[val], e[val])
            ap_teste[modelo, config] = ap_ponderada(y_t, e_t)
            if modelo == "fora":
                ap_val_fora[config] = ap_val
            aps.append({**base, "ap_teste": ap_teste[modelo, config], "ap_validacao": ap_val, **contagens})
            limiar = limiar_fpr(e[val & (y == 0)], FPR_ALVO)
            recall = {g: e_t[grupo_t == g] > LIMIAR_F1 for g in GRUPOS[:2]}
            operacao.append({
                **base, "fpr_alvo": FPR_ALVO, "limiar": limiar,
                "tpr": float((e_t[y_t == 1] > limiar).mean()), "fpr_realizada": float((e_t[y_t == 0] > limiar).mean()),
                **{f"recall_{g}": float(v.mean()) if len(v) else float("nan") for g, v in recall.items()}, **contagens,
            })

    fora = escores["fora"]
    quedas = [
        ({"comparacao": f"{modelo}_menos_fora", "config": config, "descritiva": config in NOME_DESCRITIVAS,
          "ap_modelo": ap_teste[modelo, config], "ap_fora": ap_teste["fora", config],
          "queda": ap_teste[modelo, config] - ap_teste["fora", config]},
         Contraste(y_t, escores[modelo][config][ordem], fora[config][ordem], estratos))
        for modelo in ("referencia", "controle") for config in fora
    ]
    ganhos = []
    for onde, ap in (("teste", {c: ap_teste["fora", c] for c in ISOLADAS}), ("validacao", ap_val_fora)):
        melhor = escolher_melhor_isolada(ap)
        ganhos.append((
            {"isolada_escolhida_em": onde, "melhor_isolada": melhor, "ap_c7": ap_teste["fora", "C7"],
             "ap_melhor_isolada": ap_teste["fora", melhor], "ganho": ap_teste["fora", "C7"] - ap_teste["fora", melhor]},
            Contraste(y_t, fora["C7"][ordem], fora[melhor][ordem], estratos)))
    return aps, operacao, quedas, ganhos


def _com_ic(itens: list[tuple[dict, Contraste]], n_bootstrap: int, n_jobs: int) -> list[dict]:
    """Acrescenta o IC; o resultado não depende de ``n_jobs``, porque cada
    bootstrap parte da mesma semente."""
    replicas = Parallel(n_jobs=n_jobs)(
        delayed(bootstrap_pareado)(c.y, c.escore_a, c.escore_b, c.estratos, n_bootstrap, SEMENTE_BOOTSTRAP)
        for _, c in itens
    )
    saida = []
    for (linha, _), r in zip(itens, replicas):
        inferior, superior = ic_percentil(r, NIVEL_IC)
        saida.append({**linha, "ic_inferior": inferior, "ic_superior": superior})
    return saida


# --- Execução --------------------------------------------------------------


def validar_cenario(cenario: dict) -> None:
    if cenario["modo"] != "producao" or cenario.get("status") != "concluido" or cenario["versao_sementes"] != "v5":
        raise SystemExit("Só dados de produção da v5, com a geração concluída.")
    if (cenario["modo_fonte_b"] != "leitura_unica" or cenario["escala"] not in ESCALAS_V5
            or cenario["escala"] != cenario["escala_fundo_b"]):
        raise SystemExit("Só leitura única em ×1, ×10 e ×100 (seção 2 do registro das análises descritivas).")


def executar(
    diretorio_entrada: Path,
    diretorio_avaliacao: Path,
    diretorio_saida: Path,
    n_jobs: int = N_JOBS_PADRAO,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, pd.DataFrame]:
    """Roda a análise de uma escala e grava as saídas.

    Em ``quedas``, valor positivo significa que o detector piorou no cenário não
    visto. ``ap_por_config`` traz os três modelos nas mesmas janelas de teste.
    """
    if diretorio_saida.exists():
        raise SystemExit(f"{diretorio_saida} já existe; o script nunca sobrescreve.")
    cenario = ler_cenario(diretorio_entrada)
    validar_cenario(cenario)
    git_commit = _git_commit_atual()
    if git_commit == "desconhecido" or _git_dirty():
        raise SystemExit("Repositório com mudanças locais ou commit desconhecido.")
    caminho_secundarias = diretorio_avaliacao / "secundarias.csv"
    if not caminho_secundarias.exists():
        raise SystemExit(f"{caminho_secundarias} ausente: a trava depende da avaliação confirmatória.")
    secundarias = pd.read_csv(caminho_secundarias)

    inicio = time.perf_counter()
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
    fora_por_particao = [mascaras_fora(md, *p) for p in PARTICOES]
    niveis = {alvo: resolver_pi(md["pi"].unique(), alvo) for alvo in (*PI_CRITERIO, PI_REFERENCIA)}
    if None in niveis.values():
        raise SystemExit(f"Níveis de π ausentes: {[a for a, pi in niveis.items() if pi is None]}")

    portao = portao_duplicatas(hash_linhas(x[configs["C7"]]), md)
    print("Portão de duplicatas (colunas de C7):")
    print(portao.to_string(index=False))
    if portao["aborta"].any():
        raise SystemExit(f"Portão de duplicatas: abortado por {portao.loc[portao['aborta'], 'verificacao'].tolist()}.")

    duracoes: dict[str, float] = {}
    iteracoes: dict[str, dict[str, int]] = {}
    hiperparametros: dict = {}

    def treinar(rotulo: str, m: Mascaras) -> dict[str, np.ndarray]:
        t = time.perf_counter()
        escores, iteracoes[rotulo] = {}, {}
        for nome, colunas in configs.items():
            modelo, escores[nome] = _treinar(x, y, m.treino, m.validacao, colunas)
            iteracoes[rotulo][nome] = int(modelo.best_iteration)
            hiperparametros.update(modelo.get_params())
        duracoes[f"treino_{rotulo}"] = time.perf_counter() - t
        print(f"  treino {rotulo}: {len(configs)} modelos em {duracoes[f'treino_{rotulo}']:.0f} s", flush=True)
        return escores

    mascaras = {"referencia": mascaras_referencia(md), "controle": mascaras_controle(md)}
    escores = {"referencia": treinar("referencia", mascaras["referencia"])}

    linhas_ref = []
    for pi in niveis.values():
        m = mascaras["referencia"].teste & (md["pi"] == pi).to_numpy()
        linhas_ref += [{"config": c, "pi": pi, "ap_teste": ap_ponderada(y[m], e[m])}
                       for c, e in escores["referencia"].items()]
    trava = conferir_trava(pd.DataFrame(linhas_ref), secundarias)
    print("Trava (ap_teste da referência contra o confirmatório):")
    print(trava.to_string(index=False))
    if not trava["ok"].all():
        raise SystemExit(f"Trava: {int((~trava['ok']).sum())} de {len(trava)} linhas não reproduzem o confirmatório.")

    escores["controle"] = treinar("controle", mascaras["controle"])

    tabelas: dict[str, list[dict]] = {"quedas": [], "ganho_integracao": [], "ap_por_config": [], "ponto_de_operacao": []}
    for i, ((eixo, nivel), m_fora) in enumerate(zip(PARTICOES, fora_por_particao), start=1):
        rotulo = f"{eixo}={nivel:g}"
        escores["fora"] = treinar(f"fora_{rotulo}", m_fora)
        mascaras["fora"] = m_fora

        t = time.perf_counter()
        quedas, ganhos = [], []
        for alvo, pi in niveis.items():
            linhas = (md["pi"] == pi).to_numpy()
            chave = {"escala": cenario["escala"], "eixo": eixo, "nivel_excluido": nivel, "pi": pi,
                     "tipo_pi": "referencia" if alvo == PI_REFERENCIA else "criterio"}
            aps, operacao, q, g = medir_nivel(
                y[linhas], {mod: {c: e[linhas] for c, e in es.items()} for mod, es in escores.items()},
                md[linhas].reset_index(drop=True),
                {mod: Mascaras(*(a[linhas] for a in mk)) for mod, mk in mascaras.items()},
            )
            tabelas["ap_por_config"] += [{**chave, **linha} for linha in aps]
            tabelas["ponto_de_operacao"] += [{**chave, **linha} for linha in operacao]
            quedas += [({**chave, **linha}, c) for linha, c in q]
            ganhos += [({**chave, **linha}, c) for linha, c in g]
        com_ic = _com_ic([*quedas, *ganhos], n_bootstrap, n_jobs)
        tabelas["quedas"] += com_ic[: len(quedas)]
        tabelas["ganho_integracao"] += com_ic[len(quedas):]
        duracoes[f"medidas_{rotulo}"] = time.perf_counter() - t
        print(f"  medidas {rotulo}: {duracoes[f'medidas_{rotulo}']:.0f} s ({i}/{len(PARTICOES)} partições)", flush=True)
        if i == 1:
            particao = duracoes[f"treino_fora_{rotulo}"] + duracoes[f"medidas_{rotulo}"]
            total = time.perf_counter() - inicio + (len(PARTICOES) - 1) * particao
            print(f"  projeção do tempo total desta escala: {total / 60:.0f} min", flush=True)
    duracoes["total"] = time.perf_counter() - inicio

    saidas = {**{nome: pd.DataFrame(linhas) for nome, linhas in tabelas.items()}, "trava": trava, "portao": portao}
    registro = {
        "papel": "descritivo", "cenario": cenario, "referencia_fonte_c": "boa",
        "particoes": [{"eixo": e, "nivel_excluido": n} for e, n in PARTICOES], "configuracoes": configs,
        "sinal_das_quedas": "referencia - fora e controle - fora; positivo = pior no cenário não visto",
        "melhor_iteracao": iteracoes,
        "hiperparametros": {k: v if isinstance(v, (str, int, bool)) else repr(v) for k, v in hiperparametros.items()},
        "nivel_ic": NIVEL_IC, "n_bootstrap": n_bootstrap, "semente_bootstrap": SEMENTE_BOOTSTRAP,
        "estratos_bootstrap": list(COLUNAS_ESTRATO), "prevalencia_primaria": PREVALENCIA_PRIMARIA,
        "fpr_alvo": FPR_ALVO, "limiar_recall": LIMIAR_F1, "tolerancia_trava": TOLERANCIA_TRAVA, "n_jobs": n_jobs,
        "diretorio_entrada": str(diretorio_entrada), "diretorio_avaliacao": str(diretorio_avaliacao),
        "git_commit": git_commit, "duracoes_s": {k: round(v, 1) for k, v in duracoes.items()},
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
    parser.add_argument("--diretorio-avaliacao", type=Path, default=None,
                        help="Pasta da avaliação confirmatória; padrão: a do mesmo cenário.")
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_PADRAO,
                        help="Processos do bootstrap; não muda os resultados (padrão: %(default)s).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam π nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    avaliacao = args.diretorio_avaliacao or diretorio_saida_padrao(args.diretorio_entrada, "boa", "teto", NIVEL_IC)
    saida = Path("output") / f"split_cenarios_{args.diretorio_entrada.name.removeprefix('features_agregadas_')}"
    executar(args.diretorio_entrada, avaliacao, saida, args.n_jobs)
    print(f"\nSaídas em {saida}")


if __name__ == "__main__":
    main()
