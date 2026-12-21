r"""Gera o dataset da análise de sensibilidade à escala do tráfego de fundo
(×10 e ×100), seguindo o desenho de ``docs/registro_previo_escala_fundo.md``
(commit c730ee8). Reutiliza o pipeline do v4 por import; a única diferença
de geração em relação ao v4 é o fator ``M`` aplicado a ``taxa_fonte_a`` e
``taxa_fonte_b``. ``volume_medio_fonte_a`` e todo o resto permanecem
idênticos ao v4.

``M`` entra só no ``ParametrosStubGeracao`` passado ao gerador. As seeds
(``seed_modelo``, ``seed_fonte_b`` e as filhas do fundo) são derivadas em
``src/pipeline/geracao.py`` a partir de ``derivar_seeds`` e ``spawn`` antes
de o stub ser lido, então não dependem de ``M``.

Uso (a partir da raiz do projeto):
    python -m scripts.gerar_dataset_escala --escala 10 --dry-run
    python -m scripts.gerar_dataset_escala --escala 100 --piloto 4 --n-jobs 3
    python -m scripts.gerar_dataset_escala --escala 10 --n-jobs 3

Saídas: ``output/dataset_producao_v4_escala{M}/`` (geração completa) e
``output/piloto_escala{M}/`` (piloto, fora da análise).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.gerar_dataset_producao_v4 import (
    TAU_KENDALL,
    TAXA_FONTE_A_PLACEHOLDER,
    TAXA_FONTE_B_PLACEHOLDER,
    VOLUME_MEDIO_FONTE_A_PLACEHOLDER,
    _git_commit_atual,
    _git_dirty,
    _manter_sistema_acordado,
    _RastreadorRSS,
    _restaurar_sistema,
    avisar_ram_livre,
    montar_populacionais,
    verificar_espaco_disco,
)
from src.pipeline.config import (
    N_JANELAS_POR_CLASSE_PADRAO,
    SEEDS_PRODUCAO_V4,
    GradeFatorial,
    ParametrosStubGeracao,
    expandir_grade,
    run_id,
)
from src.pipeline.geracao import criar_gerador_real
from src.pipeline.manifest import Manifesto
from src.pipeline.runner import orquestrar_paralelo
from src.pipeline.tracking import configurar_mlflow

REGISTRO_PREVIO = "c730ee8"
ESCALAS = (10, 100)
SEEDS_ESCALA: list[int] = list(SEEDS_PRODUCAO_V4[:2])
DELTA_T_TODOS: list[float] = [0.0, 2.0, 24.0]
DELTA_T_ESCALA_100: list[float] = [24.0]
DIRETORIO_V4_REFERENCIA = Path("output/dataset_producao_v4")

_ESPACO_LIVRE_MINIMO_GB = {10: 12.0, 100: 40.0}
_ESPACO_LIVRE_MINIMO_PILOTO_GB = 5.0

_TABELAS_FONTE_C = ("fonte_c_secao", "fonte_c_municipio", "fonte_c_estado")
_STATUS_EM_ANDAMENTO = "em_andamento"
_STATUS_CONCLUIDO = "concluido"

_CAMPOS_METADATA_COMPARAVEIS = (
    "escala",
    "taxas_efetivas",
    "grid",
    "seeds",
    "alpha_popularidade",
    "superpor_trafego_fundo_positiva",
    "git_commit",
    "modo",
)


def escalar_stub(escala: float, escala_fundo_b: float | None = None) -> ParametrosStubGeracao:
    """Stub do v4 com ``taxa_fonte_a`` e ``taxa_fonte_b`` multiplicadas por
    ``escala``. Volume por evento e ``tau_kendall`` permanecem os do v4;
    ``escalar_stub(1)`` reproduz ``montar_stub_geracao()`` do v4.
    ``escala_fundo_b`` dá à Fonte B uma escala própria (v5, "oráculo
    esparso"); ``None`` usa ``escala`` nas duas."""
    return ParametrosStubGeracao(
        tau_kendall=TAU_KENDALL,
        taxa_fonte_a=TAXA_FONTE_A_PLACEHOLDER * escala,
        volume_medio_fonte_a=VOLUME_MEDIO_FONTE_A_PLACEHOLDER,
        taxa_fonte_b=TAXA_FONTE_B_PLACEHOLDER * (escala if escala_fundo_b is None else escala_fundo_b),
    )


def resolver_delta_t(escala: int, delta_t: list[float] | None) -> list[float]:
    """Padrão: todos os Δt para ×10, só Δt = 24 para ×100. ×100 recusa Δt ≠ 24."""
    if escala == 100:
        if delta_t is not None and any(not math.isclose(d, 24.0) for d in delta_t):
            raise SystemExit(
                "Escala ×100 só é gerada com Δt = 24 h (registro prévio c730ee8); "
                f"recebido --delta-t {delta_t}."
            )
        return list(DELTA_T_ESCALA_100)
    if delta_t is None:
        return list(DELTA_T_TODOS)
    invalidos = [d for d in delta_t if not any(math.isclose(d, v) for v in DELTA_T_TODOS)]
    if invalidos:
        raise SystemExit(f"Δt fora do grid do v4 {DELTA_T_TODOS}: {invalidos}")
    return [float(d) for d in delta_t]


def montar_grade(delta_t: list[float]) -> GradeFatorial:
    """Grid do v4 restrito a seeds 1–2 e aos Δt dados (g=pool, β=1)."""
    return GradeFatorial(
        g=["pool"],
        pi=[0.0, 0.5, 0.75, 0.9, 0.95],
        delta_t=list(delta_t),
        recompensa=[0.5, 1.0, 1.5],
        rho=[0.0, 0.5, 1.0],
        beta=[1],
        seeds=list(SEEDS_ESCALA),
    )


def run_id_da_combinacao(combinacao: dict) -> str:
    """Mesmo ``run_id`` que o runner e o gerador usam para a combinação."""
    params = {k: v for k, v in combinacao.items() if k != "seed"}
    return run_id(params, combinacao["seed"])


def montar_metadata(escala: int, grade: GradeFatorial, modo: str, n_janelas_por_classe: int) -> dict:
    stub = escalar_stub(escala)
    populacionais = montar_populacionais()
    return {
        "modo": modo,
        "escala": escala,
        "taxas_efetivas": {
            "taxa_fonte_a": stub.taxa_fonte_a,
            "volume_medio_fonte_a": stub.volume_medio_fonte_a,
            "taxa_fonte_b": stub.taxa_fonte_b,
        },
        "tau_kendall": stub.tau_kendall,
        "alpha_popularidade": populacionais.alpha_popularidade,
        "superpor_trafego_fundo_positiva": populacionais.superpor_trafego_fundo_positiva,
        "seeds": grade.seeds,
        "n_janelas_por_classe": n_janelas_por_classe,
        "grid": {
            "g": grade.g,
            "pi": grade.pi,
            "delta_t": grade.delta_t,
            "recompensa": grade.recompensa,
            "rho": grade.rho,
            "beta": grade.beta,
            "seeds": grade.seeds,
        },
        "git_commit": _git_commit_atual(),
        "git_dirty": _git_dirty(),
        "registro_previo": REGISTRO_PREVIO,
        "inicio": datetime.now(timezone.utc).isoformat(),
        "fim": None,
        "tempo_total_s": None,
        "status": _STATUS_EM_ANDAMENTO,
    }


def verificar_compatibilidade_retomada(
    caminho_metadata: Path, metadata_nova: dict, campos: tuple[str, ...] = _CAMPOS_METADATA_COMPARAVEIS
) -> dict | None:
    """Devolve o METADATA existente (ou ``None`` se não houver) depois de
    recusar a retomada se qualquer um dos ``campos`` divergir."""
    if not caminho_metadata.exists():
        return None
    existente = json.loads(caminho_metadata.read_text(encoding="utf-8"))
    divergentes = [c for c in campos if existente.get(c) != metadata_nova.get(c)]
    if divergentes:
        raise SystemExit(
            f"--retomar recusado: {caminho_metadata} diverge desta execução nos campos {divergentes} "
            f"(existente={[existente.get(c) for c in divergentes]!r}, nova={[metadata_nova.get(c) for c in divergentes]!r}). "
            "Use uma pasta nova se a intenção é mudar parâmetros ou o commit."
        )
    return existente


def verificar_pasta_livre(diretorio: Path, caminho_manifesto: Path, retomar: bool) -> None:
    """Sem ``--retomar``, recusa se a pasta tiver qualquer arquivo ou se o
    manifesto já existir (um manifesto antigo faria o runner pular as
    combinações sem gerar nada)."""
    if retomar:
        return
    arquivos = [p for p in diretorio.rglob("*") if p.is_file()] if diretorio.exists() else []
    if arquivos or caminho_manifesto.exists():
        raise SystemExit(
            f"{diretorio} já contém arquivos ou {caminho_manifesto} já existe -- recusando para não sobrescrever. "
            f"Para recomeçar do zero: apague a pasta {diretorio} e o arquivo {caminho_manifesto} manualmente. "
            "Para continuar uma execução interrompida: --retomar."
        )


def selecionar_celulas_piloto(combinacoes: list[dict], n: int) -> list[dict]:
    """``n`` células com passo uniforme sobre a grade (determinístico; a
    primeira é sempre a primeira célula, seed 1)."""
    if not 1 <= n <= len(combinacoes):
        raise SystemExit(f"--piloto N deve estar entre 1 e {len(combinacoes)}; recebido {n}.")
    indices = sorted({round(i * len(combinacoes) / n) for i in range(n)})
    return [combinacoes[i] for i in indices]


def _grade_de_uma_celula(c: dict) -> GradeFatorial:
    return GradeFatorial(
        g=[c["g"]], pi=[c["pi"]], delta_t=[c["delta_t"]], recompensa=[c["recompensa"]],
        rho=[c["rho"]], beta=[c["beta"]], seeds=[c["seed"]],
    )


def _iguais_com_nan(a: pd.Series, b: pd.Series) -> np.ndarray:
    return ((a == b) | (a.isna() & b.isna())).to_numpy()


def checar_invariancia(caminho_novo: Path, caminho_v4: Path) -> tuple[int, int]:
    """Compara com o arquivo do v4 de mesmo nome: ``contrato_ativado`` e
    ``popularidade_alvo`` (``metadados_janela``) e as três tabelas de Fonte C.
    Abre as tabelas por nome; NÃO lê ``fonte_a`` nem ``fonte_b``.

    Returns
    -------
    tuple[int, int]
        ``(n_janelas_comparadas, n_janelas_divergentes)``, por (classe, window_id).
    """
    chave = ["classe", "window_id"]
    md_novo = pd.read_hdf(caminho_novo, "metadados_janela")[chave + ["contrato_ativado", "popularidade_alvo"]]
    md_v4 = pd.read_hdf(caminho_v4, "metadados_janela")[chave + ["contrato_ativado", "popularidade_alvo"]]
    janelas = md_novo.merge(md_v4, on=chave, how="outer", suffixes=("_n", "_v4"), indicator=True)
    divergentes = set()
    sem_par = janelas[janelas["_merge"] != "both"]
    divergentes.update(zip(sem_par["classe"], sem_par["window_id"]))
    ambas = janelas[janelas["_merge"] == "both"]
    for col in ("contrato_ativado", "popularidade_alvo"):
        ruim = ambas[~_iguais_com_nan(ambas[f"{col}_n"], ambas[f"{col}_v4"])]
        divergentes.update(zip(ruim["classe"], ruim["window_id"]))

    for tabela in _TABELAS_FONTE_C:
        fc_n = pd.read_hdf(caminho_novo, tabela)
        fc_v4 = pd.read_hdf(caminho_v4, tabela)
        chaves = chave + ["unidade"]
        j = fc_n.merge(fc_v4, on=chaves, how="outer", suffixes=("_n", "_v4"), indicator=True)
        sem_par = j[j["_merge"] != "both"]
        divergentes.update(zip(sem_par["classe"], sem_par["window_id"]))
        ambas_c = j[j["_merge"] == "both"]
        ruim = ambas_c[~_iguais_com_nan(ambas_c["fracao_candidato_alvo_n"], ambas_c["fracao_candidato_alvo_v4"])]
        divergentes.update(zip(ruim["classe"], ruim["window_id"]))
    return len(md_novo), len(divergentes)


def estimar_grade_completa(
    t_arquivo_s: float, bytes_por_arquivo: float, n_grade: int, n_jobs: int, wall_total_s: float, n_piloto: int
) -> dict:
    """Estimativa do grid completo a partir do piloto.

    O piloto roda cada célula em série, então ``t_arquivo_s`` é o tempo de um
    arquivo por worker; o grid completo roda ``ceil(n_grade / n_jobs)`` rodadas
    de ``n_jobs`` workers. A cota superior ``wall/N × n_grade`` ignora o
    paralelismo. Dividir ``wall/N`` por ``n_jobs`` de novo contaria o
    paralelismo duas vezes (erro já corrigido no v4)."""
    return {
        "tempo_estimado_s": t_arquivo_s * math.ceil(n_grade / n_jobs),
        "tempo_cota_superior_s": wall_total_s / n_piloto * n_grade,
        "disco_estimado_bytes": bytes_por_arquivo * n_grade,
    }


def rodar_piloto(escala: int, combinacoes: list[dict], n: int, n_jobs: int, n_janelas: int, grade_completa: GradeFatorial) -> None:
    diretorio = Path(f"output/piloto_escala{escala}")
    caminho_manifesto = Path(f"manifesto_piloto_escala{escala}.db")
    verificar_pasta_livre(diretorio, caminho_manifesto, retomar=False)
    verificar_espaco_disco(diretorio, _ESPACO_LIVRE_MINIMO_PILOTO_GB)
    ram_livre_gb = avisar_ram_livre()

    celulas = selecionar_celulas_piloto(combinacoes, n)
    stub = escalar_stub(escala)
    populacionais = montar_populacionais()
    diretorio.mkdir(parents=True, exist_ok=True)
    metadata = montar_metadata(escala, grade_completa, "piloto", n_janelas)
    (diretorio / "METADATA.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    configurar_mlflow(diretorio / f"mlflow_piloto_escala{escala}.db")
    manifesto = Manifesto(str(caminho_manifesto))
    gerador = criar_gerador_real(populacionais, stub, diretorio)
    rastreador = _RastreadorRSS()
    rastreador.iniciar()
    _manter_sistema_acordado()
    tempos: list[float] = []
    t_total0 = time.perf_counter()
    try:
        for c in celulas:
            t0 = time.perf_counter()
            orquestrar_paralelo(
                _grade_de_uma_celula(c), stub, populacionais, n_janelas_por_classe=n_janelas,
                manifesto=manifesto, gerar_par_de_classes=gerador, n_jobs=1,
            )
            tempos.append(time.perf_counter() - t0)
    finally:
        _restaurar_sistema()
        rastreador.parar()
        manifesto.close()
    wall_total = time.perf_counter() - t_total0

    tamanhos = []
    for c in celulas:
        caminho = diretorio / f"{run_id_da_combinacao(c)}.h5"
        tamanhos.append(caminho.stat().st_size if caminho.exists() else 0)
    n_ok = sum(1 for t in tamanhos if t > 0)

    print(f"\n=== PILOTO ×{escala} ({len(celulas)} arquivos, execução em série) ===")
    print(f"Arquivos gerados: {n_ok} de {len(celulas)}")
    for c, t, b in zip(celulas, tempos, tamanhos):
        print(f"  {run_id_da_combinacao(c)}: {t:.1f} s, {b / 1e6:.1f} MB")
    t_arquivo = float(np.mean(tempos))
    bytes_arquivo = float(np.mean(tamanhos))
    print(f"Média por arquivo: {t_arquivo:.1f} s, {bytes_arquivo / 1e6:.1f} MB")
    pico_gb = rastreador.pico_rss_bytes / 1e9
    print(f"Pico de memória (RSS, processo único): {pico_gb:.2f} GB; com {n_jobs} workers simultâneos: ≈ {pico_gb * n_jobs:.2f} GB "
          f"(RAM livre no início: {ram_livre_gb:.2f} GB)")
    est = estimar_grade_completa(t_arquivo, bytes_arquivo, len(combinacoes), n_jobs, wall_total, len(celulas))
    print(f"Estimativa do grid completo ({len(combinacoes)} arquivos, n_jobs={n_jobs}): "
          f"{est['tempo_estimado_s'] / 3600:.2f} h (cota superior sem paralelismo: {est['tempo_cota_superior_s'] / 3600:.2f} h); "
          f"disco ≈ {est['disco_estimado_bytes'] / 1e9:.1f} GB")
    print("Ressalva: estimativa baseada em poucos arquivos, não cobre todos os eixos do grid; o disco depende de Δt e π.")

    print("\nInvariância contra o v4 (contrato_ativado, popularidade_alvo e Fonte C, janela a janela):")
    total_comp = total_div = 0
    for c in celulas:
        nome = f"{run_id_da_combinacao(c)}.h5"
        ref = DIRETORIO_V4_REFERENCIA / nome
        novo = diretorio / nome
        if not ref.exists() or not novo.exists():
            print(f"  {nome}: sem par de referência/saída -- não comparado")
            continue
        comp, div = checar_invariancia(novo, ref)
        total_comp += comp
        total_div += div
        print(f"  {nome}: {comp} janelas comparadas, {div} divergentes")
    print(f"Total: {total_comp} janelas comparadas, {total_div} divergentes.")


def rodar_geracao_completa(
    escala: int, grade: GradeFatorial, combinacoes: list[dict], n_jobs: int, n_janelas: int, retomar: bool
) -> None:
    if _git_dirty():
        raise SystemExit(
            "Árvore de trabalho com alterações (git_dirty): a geração completa só roda a partir de um commit limpo, "
            "para que o hash gravado no METADATA.json identifique o código que gerou o dataset."
        )
    diretorio = Path(f"output/dataset_producao_v4_escala{escala}")
    caminho_manifesto = Path(f"manifesto_producao_v4_escala{escala}.db")
    caminho_metadata = diretorio / "METADATA.json"
    metadata = montar_metadata(escala, grade, "producao", n_janelas)

    verificar_pasta_livre(diretorio, caminho_manifesto, retomar)
    anterior = verificar_compatibilidade_retomada(caminho_metadata, metadata) if retomar else None
    verificar_espaco_disco(diretorio, _ESPACO_LIVRE_MINIMO_GB[escala])
    avisar_ram_livre()

    tempo_anterior = 0.0
    if anterior is not None:
        metadata["inicio"] = anterior["inicio"]
        tempo_anterior = anterior.get("tempo_total_s") or 0.0
    diretorio.mkdir(parents=True, exist_ok=True)
    caminho_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\n=== Geração ×{escala}: {len(combinacoes)} arquivos, n_jobs={n_jobs}, {n_janelas} janelas/classe ===")
    print(f"Saída: {diretorio}; manifesto: {caminho_manifesto}")
    stub = escalar_stub(escala)
    populacionais = montar_populacionais()
    configurar_mlflow(diretorio / f"mlflow_producao_v4_escala{escala}.db")
    manifesto = Manifesto(str(caminho_manifesto))
    gerador = criar_gerador_real(populacionais, stub, diretorio)
    _manter_sistema_acordado()
    t0 = time.perf_counter()
    try:
        orquestrar_paralelo(
            grade, stub, populacionais, n_janelas_por_classe=n_janelas,
            manifesto=manifesto, gerar_par_de_classes=gerador, n_jobs=n_jobs,
        )
    finally:
        _restaurar_sistema()
        duracao = time.perf_counter() - t0
        pendentes = manifesto.pendentes()
        manifesto.close()
        metadata["fim"] = datetime.now(timezone.utc).isoformat()
        metadata["tempo_total_s"] = tempo_anterior + duracao
        metadata["status"] = _STATUS_CONCLUIDO if not pendentes else _STATUS_EM_ANDAMENTO
        caminho_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nStatus: {metadata['status']} ({len(pendentes)} pendentes); tempo desta execução: {duracao / 3600:.2f} h.")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--escala", type=int, choices=ESCALAS, required=True, help="Fator M aplicado a taxa_fonte_a e taxa_fonte_b.")
    parser.add_argument("--delta-t", type=float, nargs="+", default=None,
                        help="Δt em horas (padrão: 0 2 24 para ×10; só 24 para ×100, que recusa outros valores).")
    parser.add_argument("--n-jobs", type=int, default=None, help="Processos paralelos; obrigatório fora do --dry-run.")
    parser.add_argument("--piloto", type=int, default=None, metavar="N", help="Gera N arquivos em output/piloto_escala{M}/ (fora da análise).")
    parser.add_argument("--dry-run", action="store_true", help="Lista as células e o total; não cria nada.")
    parser.add_argument("--retomar", action="store_true", help="Continua uma execução completa interrompida (checa o METADATA.json).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam Δ nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    delta_t = resolver_delta_t(args.escala, args.delta_t)
    grade = montar_grade(delta_t)
    combinacoes = expandir_grade(grade)

    if args.dry_run:
        stub = escalar_stub(args.escala)
        print(f"=== DRY-RUN ×{args.escala}: Δt={delta_t}, seeds={SEEDS_ESCALA} ===")
        print(f"taxa_fonte_a={stub.taxa_fonte_a}, volume_medio_fonte_a={stub.volume_medio_fonte_a}, taxa_fonte_b={stub.taxa_fonte_b}")
        for c in combinacoes:
            print(run_id_da_combinacao(c))
        print(f"Total: {len(combinacoes)} células")
        return

    if args.n_jobs is None or args.n_jobs < 1:
        raise SystemExit("--n-jobs (inteiro ≥ 1) é obrigatório fora do --dry-run.")
    if args.piloto is not None:
        rodar_piloto(args.escala, combinacoes, args.piloto, args.n_jobs, N_JANELAS_POR_CLASSE_PADRAO, grade)
    else:
        rodar_geracao_completa(args.escala, grade, combinacoes, args.n_jobs, N_JANELAS_POR_CLASSE_PADRAO, args.retomar)


if __name__ == "__main__":
    main()
