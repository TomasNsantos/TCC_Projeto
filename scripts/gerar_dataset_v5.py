r"""Grade e piloto da rodada v5 (``docs/desenho_v5.md``): Δt = 24 h, 10 seeds e
semente por célula (recompensa × ρ).

NÃO há modo de geração completa: o desenho proíbe gerar dados de produção antes
do registro.

``--versao-sementes`` e ``--modo-fonte-b`` são obrigatórios e ficam gravados no
``METADATA.json``, com as duas escalas do fundo.

Uso (a partir da raiz do projeto), por cenário do desenho:
    principal:         --modo-fonte-b leitura_unica --escala {1,10,100}
    braço comparativo: --modo-fonte-b por_desembolso --escala 1
    oráculo esparso:   --modo-fonte-b leitura_unica --escala 1 --escala-fundo-b 0.1

    python -m scripts.gerar_dataset_v5 --versao-sementes v5 --modo-fonte-b leitura_unica --escala 1 --dry-run

Saída do piloto (fora da análise): ``output/piloto_v5_{modo}_A{escala}_B{escala do fundo de B}/``.
O nome dos ``.h5`` não distingue modo nem escala; só a pasta e o METADATA.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.gerar_dataset_escala import (
    escalar_stub,
    run_id_da_combinacao,
    selecionar_celulas_piloto,
    verificar_pasta_livre,
)
from scripts.gerar_dataset_producao_v4 import _git_commit_atual, _git_dirty, montar_populacionais, verificar_espaco_disco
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

ESCALAS_V5 = (1, 10, 100)
ESCALAS_FUNDO_B_V5 = (0.1, 1.0, 10.0, 100.0)
PI_V5: tuple[float, ...] = (0.0, 0.5, 0.75, 0.9, 0.95)

_ESPACO_LIVRE_MINIMO_PILOTO_GB = 5.0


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


def nome_da_pasta(modo_fonte_b: str, escala: float, escala_fundo_b: float) -> str:
    """Uma pasta por cenário, para que nunca se misturem."""
    return f"piloto_v5_{modo_fonte_b}_A{escala:g}_B{escala_fundo_b:g}"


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
    return parser.parse_args(argv)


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
        print(f"Pasta do piloto: output/{nome_da_pasta(args.modo_fonte_b, args.escala, escala_b)}")
        for c in combinacoes:
            print(run_id_da_combinacao(c))
        print(f"Total: {len(combinacoes)} células")
        return
    diretorio = rodar_piloto(args.escala, args.versao_sementes, args.modo_fonte_b, args.piloto, args.escala_fundo_b)
    print(f"Piloto gravado em {diretorio}")


if __name__ == "__main__":
    main()
