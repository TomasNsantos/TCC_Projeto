r"""Grade, piloto e produção da rodada v5 (``docs/desenho_v5.md``): Δt = 24 h, 10 seeds e
semente por célula (recompensa × ρ).

``--producao`` gera as 450 células de um dos 5 cenários abaixo. Só roda com
``docs/registro_v5.md`` commitado e o repositório sem mudanças locais. Roda um lote
por seed, porque o runner só atualiza o manifesto no fim de cada lote: uma queda
perde no máximo o lote em andamento, e ``--retomar`` refaz só o que falta.

``--versao-sementes`` e ``--modo-fonte-b`` são obrigatórios e ficam gravados no
``METADATA.json``, com as duas escalas do fundo.

Uso (a partir da raiz do projeto), por cenário do desenho:
    principal:         --modo-fonte-b leitura_unica --escala {1,10,100}
    braço comparativo: --modo-fonte-b por_desembolso --escala 1
    oráculo esparso:   --modo-fonte-b leitura_unica --escala 1 --escala-fundo-b 0.1

    python -m scripts.gerar_dataset_v5 --versao-sementes v5 --modo-fonte-b leitura_unica --escala 1 --dry-run
    python -m scripts.gerar_dataset_v5 --versao-sementes v5 --modo-fonte-b leitura_unica --escala 1 --producao

Saídas: ``output/dataset_producao_v5_{modo}_A{escala}_B{escala do fundo de B}/`` (com o
manifesto e o MLflow dentro) e ``output/piloto_v5_.../`` (piloto, fora da análise).
O nome dos ``.h5`` não distingue modo nem escala; só a pasta e o METADATA.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.gerar_dataset_escala import (
    escalar_stub,
    run_id_da_combinacao,
    selecionar_celulas_piloto,
    verificar_compatibilidade_retomada,
    verificar_pasta_livre,
)
from scripts.gerar_dataset_producao_v4 import (
    _git_commit_atual,
    _git_dirty,
    _manter_sistema_acordado,
    _restaurar_sistema,
    avisar_ram_livre,
    montar_populacionais,
    verificar_espaco_disco,
)
from src.generator.adversarial_mode import MODOS_FONTE_B
from src.pipeline.config import (
    DELTA_T_V5,
    N_JANELAS_POR_CLASSE_PADRAO,
    RECOMPENSAS_V5,
    RHOS_V5,
    SEEDS_PRODUCAO_V5,
    VERSOES_SEMENTES,
    GradeFatorial,
    ParametrosPopulacionaisStub,
    expandir_grade,
    validar_delta_t_v5,
)
from src.pipeline.geracao import criar_gerador_real
from src.pipeline.manifest import Manifesto
from src.pipeline.runner import orquestrar_paralelo
from src.pipeline.tracking import configurar_mlflow

ESCALAS_V5 = (1, 10, 100)
ESCALAS_FUNDO_B_V5 = (0.1, 1.0, 10.0, 100.0)
PI_V5: tuple[float, ...] = (0.0, 0.5, 0.75, 0.9, 0.95)

CAMINHO_REGISTRO = Path("docs/registro_v5.md")
N_JOBS_PADRAO = 4  # o mesmo da geração do v4

ESPACO_LIVRE_MINIMO_GB: dict[tuple[str, float, float], float] = {
    ("leitura_unica", 1, 1): 10.0,
    ("leitura_unica", 10, 10): 20.0,
    ("leitura_unica", 100, 100): 125.0,
    ("por_desembolso", 1, 1): 10.0,
    ("leitura_unica", 1, 0.1): 10.0,
}
"""Os 5 cenários do desenho, ``(modo, escala, escala do fundo de B)``, com o disco
livre exigido: 450 vezes o tamanho médio dos arquivos do v4 com Δt = 24, e folga."""

_ESPACO_LIVRE_MINIMO_PILOTO_GB = 5.0
_CAMPOS_RETOMADA = (
    "modo", "versao_sementes", "modo_fonte_b", "escala", "escala_fundo_b", "parametros_geracao", "alpha_popularidade",
    "superpor_trafego_fundo_positiva", "n_janelas_por_classe", "grid", "combinacoes", "git_commit",
)


def montar_grade_v5() -> GradeFatorial:
    """5(π) × 3(recompensa) × 3(ρ) × 10(seeds) = 450 combinações, Δt = 24."""
    return GradeFatorial(
        g=["pool"],
        pi=list(PI_V5),
        delta_t=[DELTA_T_V5],
        recompensa=list(RECOMPENSAS_V5),
        rho=list(RHOS_V5),
        beta=[1],
        seeds=list(SEEDS_PRODUCAO_V5),
    )


def montar_populacionais_v5(versao_sementes: str, modo_fonte_b: str = "por_desembolso") -> ParametrosPopulacionaisStub:
    """Parâmetros do v4 com a versão de sementes e o modo da Fonte B pedidos."""
    return dataclasses.replace(montar_populacionais(), versao_sementes=versao_sementes, modo_fonte_b=modo_fonte_b)


def nome_da_pasta(modo_fonte_b: str, escala: float, escala_fundo_b: float, prefixo: str = "piloto") -> str:
    """Uma pasta por cenário, para que nunca se misturem."""
    return f"{prefixo}_v5_{modo_fonte_b}_A{escala:g}_B{escala_fundo_b:g}"


def montar_metadata(
    escala: int, escala_fundo_b: float, versao_sementes: str, modo_fonte_b: str, celulas: list[dict], n_janelas: int
) -> dict:
    stub = escalar_stub(escala, escala_fundo_b)
    populacionais = montar_populacionais_v5(versao_sementes, modo_fonte_b)
    return {
        "modo": "piloto",
        "versao_sementes": populacionais.versao_sementes,
        "modo_fonte_b": populacionais.modo_fonte_b,
        "escala": escala,
        "escala_fundo_b": escala_fundo_b,
        "parametros_geracao": vars(stub),
        "alpha_popularidade": populacionais.alpha_popularidade,
        "superpor_trafego_fundo_positiva": populacionais.superpor_trafego_fundo_positiva,
        "n_janelas_por_classe": n_janelas,
        "combinacoes": [run_id_da_combinacao(c) for c in celulas],
        "git_commit": _git_commit_atual(),
        "git_dirty": _git_dirty(),
        "inicio": datetime.now(timezone.utc).isoformat(),
    }


def rodar_piloto(
    escala: int,
    versao_sementes: str,
    modo_fonte_b: str,
    n: int,
    escala_fundo_b: float | None = None,
    n_janelas: int = N_JANELAS_POR_CLASSE_PADRAO,
    raiz: Path = Path("output"),
) -> Path:
    """Gera ``n`` arquivos em série, sem manifesto nem MLflow, e devolve a
    pasta. ``escala_fundo_b=None`` usa ``escala`` também no fundo da Fonte B."""
    escala_b = escala if escala_fundo_b is None else escala_fundo_b
    celulas = selecionar_celulas_piloto(expandir_grade(montar_grade_v5()), n)
    diretorio = raiz / nome_da_pasta(modo_fonte_b, escala, escala_b)
    caminho_metadata = diretorio / "METADATA.json"
    verificar_pasta_livre(diretorio, caminho_metadata, retomar=False)
    verificar_espaco_disco(raiz, _ESPACO_LIVRE_MINIMO_PILOTO_GB)
    diretorio.mkdir(parents=True, exist_ok=True)
    metadata = montar_metadata(escala, escala_b, versao_sementes, modo_fonte_b, celulas, n_janelas)
    caminho_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    gerador = criar_gerador_real(
        montar_populacionais_v5(versao_sementes, modo_fonte_b), escalar_stub(escala, escala_b), diretorio
    )
    for c in celulas:
        t0 = time.perf_counter()
        resultado = gerador({k: v for k, v in c.items() if k != "seed"}, c["seed"], n_janelas)
        tamanho_mb = Path(resultado["caminho_output"]).stat().st_size / 1e6
        print(f"  {run_id_da_combinacao(c)}: {time.perf_counter() - t0:.1f} s, {tamanho_mb:.1f} MB, "
              f"{resultado['n_janelas_falha']} janelas com falha")
    return diretorio


def verificar_registro_commitado(caminho: Path = CAMINHO_REGISTRO) -> None:
    """Recusa se o registro não estiver no HEAD ou tiver mudanças locais. O
    ``status`` também pega o arquivo só adicionado ao índice, que o ``ls-files``
    já lista."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args, "--", str(caminho)], capture_output=True, text=True, timeout=10)

    rastreado = git("ls-files", "--error-unmatch")
    if rastreado.returncode != 0:
        raise SystemExit(f"{caminho} não está commitado: a produção da v5 só roda depois do registro.")
    estado = git("status", "--porcelain")
    if estado.returncode != 0 or estado.stdout.strip():
        raise SystemExit(f"{caminho} tem mudanças não commitadas: a produção da v5 só roda com o registro no HEAD.")


def verificar_repositorio_limpo() -> None:
    if _git_commit_atual() == "desconhecido":  # nesse caso _git_dirty também falha e devolve False
        raise SystemExit("Commit do Git não identificado: a produção só roda a partir de um commit conhecido.")
    if _git_dirty():
        raise SystemExit("Repositório com mudanças não commitadas: a produção só roda a partir de um commit limpo.")


def _situacao(manifesto: Manifesto, combinacoes: list[dict]) -> tuple[int, int]:
    """``(células sem sucesso, janelas com falha)`` da grade inteira. Consulta cada
    célula porque ``pendentes()`` só conhece os lotes já iniciados."""
    linhas = [manifesto.obter(run_id_da_combinacao(c)) for c in combinacoes]
    ok = [linha for linha in linhas if linha is not None and linha["status"] == "success"]
    return len(linhas) - len(ok), sum(linha["n_janelas_falha"] or 0 for linha in ok)


def rodar_producao(
    escala: int,
    versao_sementes: str,
    modo_fonte_b: str,
    escala_fundo_b: float | None = None,
    n_jobs: int = N_JOBS_PADRAO,
    retomar: bool = False,
    n_janelas: int = N_JANELAS_POR_CLASSE_PADRAO,
    raiz: Path = Path("output"),
) -> Path:
    """Gera a grade completa de um cenário e devolve a pasta. Sai com erro se
    alguma célula ou janela falhar; o METADATA só fica ``"concluido"`` sem falhas."""
    escala_b = escala if escala_fundo_b is None else escala_fundo_b
    cenario = (modo_fonte_b, escala, escala_b)
    if cenario not in ESPACO_LIVRE_MINIMO_GB:
        raise SystemExit(f"Cenário {cenario} fora do desenho da v5; os aceitos são {list(ESPACO_LIVRE_MINIMO_GB)}.")
    if versao_sementes != "v5":
        raise SystemExit("A produção da v5 só aceita --versao-sementes v5.")
    verificar_registro_commitado()
    verificar_repositorio_limpo()

    diretorio = (raiz / nome_da_pasta(*cenario, prefixo="dataset_producao")).resolve()
    caminho_metadata = diretorio / "METADATA.json"
    caminho_manifesto = diretorio / "manifesto.db"
    grade = montar_grade_v5()
    combinacoes = expandir_grade(grade)
    metadata = {
        **montar_metadata(escala, escala_b, versao_sementes, modo_fonte_b, combinacoes, n_janelas),
        "modo": "producao", "grid": vars(grade), "n_jobs": n_jobs, "fim": None, "tempo_total_s": 0.0,
        "n_celulas_pendentes": len(combinacoes), "n_janelas_falha": 0, "status": "em_andamento",
    }

    verificar_pasta_livre(diretorio, caminho_manifesto, retomar)
    if retomar:
        anterior = verificar_compatibilidade_retomada(caminho_metadata, metadata, _CAMPOS_RETOMADA)
        if anterior is None:
            raise SystemExit(f"--retomar recusado: {caminho_metadata} não existe; não há o que retomar.")
        if anterior["status"] == "concluido":
            print("Cenário já concluído; nada a fazer.")
            return diretorio
        metadata |= {c: anterior[c] for c in ("inicio", "tempo_total_s", "n_celulas_pendentes", "n_janelas_falha")}
    falta = metadata["n_celulas_pendentes"] / len(combinacoes)
    verificar_espaco_disco(diretorio, ESPACO_LIVRE_MINIMO_GB[cenario] * falta)
    avisar_ram_livre()

    def gravar_metadata() -> None:
        caminho_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    diretorio.mkdir(parents=True, exist_ok=True)
    gravar_metadata()
    stub = escalar_stub(escala, escala_b)
    populacionais = montar_populacionais_v5(versao_sementes, modo_fonte_b)
    gerador = criar_gerador_real(populacionais, stub, diretorio)
    configurar_mlflow(diretorio / "mlflow.db")
    manifesto = Manifesto(str(caminho_manifesto))
    tempo_anterior, t0 = metadata["tempo_total_s"], time.perf_counter()

    def atualizar_metadata() -> None:
        pendentes, falhas = _situacao(manifesto, combinacoes)
        metadata.update(n_celulas_pendentes=pendentes, n_janelas_falha=falhas,
                        tempo_total_s=tempo_anterior + time.perf_counter() - t0)
        gravar_metadata()

    _manter_sistema_acordado()
    try:
        for seed in grade.seeds:
            orquestrar_paralelo(
                dataclasses.replace(grade, seeds=[seed]), stub, populacionais, n_janelas_por_classe=n_janelas,
                manifesto=manifesto, gerar_par_de_classes=gerador, n_jobs=n_jobs,
            )
            atualizar_metadata()
            print(f"Seed {seed}: faltam {metadata['n_celulas_pendentes']} de {len(combinacoes)} células")
        if metadata["n_celulas_pendentes"] == metadata["n_janelas_falha"] == 0:
            metadata["status"] = "concluido"
    finally:
        _restaurar_sistema()
        metadata["fim"] = datetime.now(timezone.utc).isoformat()
        atualizar_metadata()
        manifesto.close()

    if metadata["status"] != "concluido":
        raise SystemExit(
            f"Geração NÃO concluída: {metadata['n_celulas_pendentes']} células sem sucesso (--retomar as refaz) e "
            f"{metadata['n_janelas_falha']} janelas com falha (--retomar não as refaz). Erros em {caminho_manifesto}."
        )
    return diretorio


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--versao-sementes", choices=VERSOES_SEMENTES, required=True,
                        help="Derivação de sementes; sem padrão, para a escolha ser sempre explícita.")
    parser.add_argument("--modo-fonte-b", choices=MODOS_FONTE_B, required=True,
                        help="Eventos do contrato na Fonte B; sem padrão, pelo mesmo motivo.")
    parser.add_argument("--escala", type=int, choices=ESCALAS_V5, required=True,
                        help="Fator M do tráfego de fundo (taxa_fonte_a e, sem --escala-fundo-b, taxa_fonte_b).")
    parser.add_argument("--escala-fundo-b", type=float, choices=ESCALAS_FUNDO_B_V5, default=None,
                        help="Fator do fundo da Fonte B, se diferente de --escala (oráculo esparso: 0.1).")
    parser.add_argument("--delta-t", type=float, default=DELTA_T_V5, help="Δt em horas; a v5 só aceita 24.")
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--dry-run", action="store_true", help="Lista as células e o total; não cria nada.")
    modo.add_argument("--piloto", type=int, metavar="N", help="Gera N arquivos na pasta do cenário, em output/.")
    modo.add_argument("--producao", action="store_true", help="Gera as 450 células do cenário; exige o registro commitado.")
    parser.add_argument("--n-jobs", type=int, default=None,
                        help=f"Processos paralelos, só com --producao (padrão: {N_JOBS_PADRAO}, como no v4).")
    parser.add_argument("--retomar", action="store_true",
                        help="Com --producao, continua o mesmo cenário, no mesmo commit.")
    args = parser.parse_args(argv)
    if not args.producao and (args.retomar or args.n_jobs is not None):
        parser.error("--retomar e --n-jobs só valem com --producao")
    if args.n_jobs is None:
        args.n_jobs = N_JOBS_PADRAO
    elif args.n_jobs < 1:
        parser.error("--n-jobs deve ser pelo menos 1")
    return args


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam Δ nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    try:
        validar_delta_t_v5(args.delta_t)
    except ValueError as erro:
        raise SystemExit(str(erro)) from erro

    if args.dry_run:
        combinacoes = expandir_grade(montar_grade_v5())
        escala_b = args.escala if args.escala_fundo_b is None else args.escala_fundo_b
        print(f"=== DRY-RUN v5: Fonte B {args.modo_fonte_b}, fundo A ×{args.escala:g} e B ×{escala_b:g}, "
              f"Δt={DELTA_T_V5:g}, sementes={args.versao_sementes}, seeds={SEEDS_PRODUCAO_V5} ===")
        cenario = (args.modo_fonte_b, args.escala, escala_b)
        print(f"Pasta do piloto: output/{nome_da_pasta(*cenario)}")
        if cenario in ESPACO_LIVRE_MINIMO_GB and args.versao_sementes == "v5":
            print(f"Pasta de produção: output/{nome_da_pasta(*cenario, prefixo='dataset_producao')}")
        else:
            print("Fora do desenho da v5: --producao recusa este cenário")
        for c in combinacoes:
            print(run_id_da_combinacao(c))
        print(f"Total: {len(combinacoes)} células")
        return
    if args.producao:
        diretorio = rodar_producao(args.escala, args.versao_sementes, args.modo_fonte_b, args.escala_fundo_b,
                                   args.n_jobs, args.retomar, N_JANELAS_POR_CLASSE_PADRAO)
        print(f"Produção concluída em {diretorio}")
        return
    diretorio = rodar_piloto(args.escala, args.versao_sementes, args.modo_fonte_b, args.piloto, args.escala_fundo_b)
    print(f"Piloto gravado em {diretorio}")


if __name__ == "__main__":
    main()
