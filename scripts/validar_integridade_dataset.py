r"""Validação de integridade, SÓ LEITURA, de um diretório de dataset de
produção gerado por `gerar_dataset_producao_v4.py` (ou qualquer grid
compatível com `GradeFatorial`/`run_id`).

Não altera nenhum arquivo do dataset, do manifesto, ou do MLflow -- só
lê. Destinado a rodar ANTES de qualquer processamento pesado
(features/M1/M2/ablação) sobre um dataset recém-gerado, para confirmar
que a geração completou sem falhas antes de investir tempo em etapas
posteriores.

Verificações (ver CLAUDE.md para a decisão de design completa):
1. Contagem de arquivos `.h5` no diretório == `len(expandir_grade(grade))`
   (grid teórico esperado, não um número hard-coded).
2. Cada combinação `(g, pi, delta_t, recompensa, rho, seed)` do grid
   teórico aparece exatamente uma vez entre os arquivos presentes --
   nenhuma duplicata, nenhuma faltante.
3. Para cada arquivo: as 6 tabelas abrem (`loader.carregar_arquivo`);
   `metadados_janela` tem exatamente `2 * n_janelas_por_classe` linhas.
4. Manifesto (SQLite, lido diretamente -- `Manifesto` não expõe um dump
   completo de linhas, só `pendentes()`/`obter(run_id)` unitário):
   contagem por `status` bate com `success == len(grid)`,
   `failed == pending == running == 0`.
5. Fração de janelas `positiva_inativa` com Fonte A/B NÃO vazias, POR
   CÉLULA do grid (`fracao_positiva_inativa_nao_vazia_por_celula`,
   `gerar_dataset_producao_v4.py` -- reusada, não duplicada) -- célula =
   combinação de `(pi, delta_t, recompensa, rho)`, seeds pooladas dentro
   da célula (mesmo padrão de `binning.calcular_referencia_negativa_treino`).

Uso (a partir da raiz do projeto, para `import src....` resolver):
    python -m scripts.validar_integridade_dataset --diretorio output/dataset_producao_v4 --manifesto manifesto_producao_v4.db
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from scripts.gerar_dataset_producao_v4 import (
    fracao_positiva_inativa_nao_vazia_por_celula,
    montar_grade_producao,
)
from src.pipeline.config import N_JANELAS_POR_CLASSE_PADRAO, expandir_grade
from src.pipeline.loader import carregar_arquivo, extrair_parametros_cenario

_TABELAS_ESPERADAS = ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela")

_EIXOS_COMBINACAO = ("g", "pi", "delta_t", "recompensa", "rho", "seed")
"""Eixos usados para formar a chave de combinação única -- não inclui
`beta` (constante `[1]` no grid principal, ver `config.py::expandir_grade`
e seu docstring de módulo) nem nenhum eixo de robustez, por decisão do
pedido ("cada combinação (π, Δt, recompensa, ρ, seed) uma vez")."""

DIRETORIO_SAIDA = Path("output/validacao_integridade_v4")


def _chave_combinacao(d: dict) -> tuple:
    return tuple(d[eixo] for eixo in _EIXOS_COMBINACAO)


def verificar_contagem_e_duplicatas(diretorio: Path, grade=None) -> dict:
    """Verificações 1-2: contagem de arquivos e unicidade de combinação.

    Returns
    -------
    dict
        `{"arquivos": [...], "n_esperado": int, "n_encontrado": int,
        "faltantes": [...], "duplicadas": [...]}`.
    """
    grade = grade if grade is not None else montar_grade_producao()
    combinacoes_esperadas = {_chave_combinacao(c) for c in expandir_grade(grade)}

    arquivos = sorted(diretorio.glob("*.h5"))
    combinacoes_por_arquivo: dict[tuple, list[Path]] = {}
    for caminho in arquivos:
        params = extrair_parametros_cenario(caminho)
        chave = (params.g, params.pi, params.delta_t, params.recompensa, params.rho, params.seed)
        combinacoes_por_arquivo.setdefault(chave, []).append(caminho)

    combinacoes_encontradas = set(combinacoes_por_arquivo)
    faltantes = sorted(combinacoes_esperadas - combinacoes_encontradas)
    duplicadas = sorted(chave for chave, caminhos in combinacoes_por_arquivo.items() if len(caminhos) > 1)
    extras = sorted(combinacoes_encontradas - combinacoes_esperadas)

    return {
        "arquivos": arquivos,
        "n_esperado": len(combinacoes_esperadas),
        "n_encontrado": len(arquivos),
        "faltantes": faltantes,
        "duplicadas": duplicadas,
        "extras": extras,
    }


def verificar_schema_arquivos(arquivos: list[Path], n_janelas_por_classe: int) -> list[str]:
    """Verificação 3: as 6 tabelas abrem e `metadados_janela` tem a
    contagem de linhas esperada. Retorna lista de mensagens de erro
    (vazia se tudo OK) -- não levanta no meio, para reportar TODOS os
    arquivos problemáticos de uma vez, não só o primeiro."""
    erros = []
    esperado = 2 * n_janelas_por_classe
    for caminho in arquivos:
        try:
            carregado = carregar_arquivo(caminho)
        except Exception as erro:  # noqa: BLE001 -- relatar, não abortar a validação inteira
            erros.append(f"{caminho.name}: falhou ao carregar ({erro})")
            continue
        for tabela in _TABELAS_ESPERADAS:
            if tabela not in carregado:
                erros.append(f"{caminho.name}: tabela '{tabela}' ausente")
        n_linhas = len(carregado["metadados_janela"])
        if n_linhas != esperado:
            erros.append(f"{caminho.name}: metadados_janela tem {n_linhas} linhas, esperado {esperado}")
    return erros


def verificar_manifesto(caminho_manifesto: str, n_esperado: int) -> dict:
    """Verificação 4: contagem por status no manifesto SQLite, lido
    diretamente (sem usar `Manifesto` -- não expõe um dump completo)."""
    conexao = sqlite3.connect(caminho_manifesto)
    try:
        cursor = conexao.execute("SELECT status, COUNT(*) FROM run_id GROUP BY status")
        contagem = dict(cursor.fetchall())
    finally:
        conexao.close()

    return {
        "contagem": contagem,
        "success": contagem.get("success", 0),
        "failed": contagem.get("failed", 0),
        "pending": contagem.get("pending", 0),
        "running": contagem.get("running", 0),
        "ok": contagem.get("success", 0) == n_esperado
        and contagem.get("failed", 0) == 0
        and contagem.get("pending", 0) == 0
        and contagem.get("running", 0) == 0,
    }


def calcular_resumo_por_celula(arquivos: list[Path]) -> pd.DataFrame:
    """Verificação 5: fração de `positiva_inativa` não-vazia, por célula
    (pi, delta_t, recompensa, rho) -- seeds pooladas."""
    linhas = []
    for caminho in arquivos:
        params = extrair_parametros_cenario(caminho)
        resultado = fracao_positiva_inativa_nao_vazia_por_celula(caminho)
        if resultado is None:
            continue
        linhas.append(
            {
                "pi": params.pi,
                "delta_t": params.delta_t,
                "recompensa": params.recompensa,
                "rho": params.rho,
                "seed": params.seed,
                "n_inativas": resultado["n_inativas"],
                "fracao_nao_vazia": resultado["fracao_nao_vazia"],
            }
        )

    if not linhas:
        return pd.DataFrame(columns=["pi", "delta_t", "recompensa", "rho", "n_inativas", "fracao_nao_vazia"])

    detalhado = pd.DataFrame(linhas)
    agregado = (
        detalhado.groupby(["pi", "delta_t", "recompensa", "rho"])
        .apply(
            lambda g: pd.Series(
                {
                    "n_inativas_total": g["n_inativas"].sum(),
                    "fracao_nao_vazia_media": (g["fracao_nao_vazia"] * g["n_inativas"]).sum() / g["n_inativas"].sum(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return agregado


def validar(diretorio: Path, caminho_manifesto: str, n_janelas_por_classe: int = N_JANELAS_POR_CLASSE_PADRAO) -> dict:
    """Função de topo, chamável isoladamente (testes) -- roda as 5
    verificações e devolve um dict com todos os resultados, sem
    imprimir nada (impressão fica em `main`)."""
    grade = montar_grade_producao()
    contagem_e_duplicatas = verificar_contagem_e_duplicatas(diretorio, grade)
    erros_schema = verificar_schema_arquivos(contagem_e_duplicatas["arquivos"], n_janelas_por_classe)
    manifesto_info = verificar_manifesto(caminho_manifesto, contagem_e_duplicatas["n_esperado"])
    resumo_por_celula = calcular_resumo_por_celula(contagem_e_duplicatas["arquivos"])

    return {
        "contagem_e_duplicatas": contagem_e_duplicatas,
        "erros_schema": erros_schema,
        "manifesto_info": manifesto_info,
        "resumo_por_celula": resumo_por_celula,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diretorio", required=True, help="Diretório com os arquivos .h5 a validar (sem default).")
    parser.add_argument(
        "--manifesto", required=True, help="Caminho do manifesto SQLite correspondente (sem default)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    diretorio = Path(args.diretorio)

    print(f"=== Validação de integridade -- {diretorio} ===\n")

    resultado = validar(diretorio, args.manifesto)

    cd = resultado["contagem_e_duplicatas"]
    print(f"Arquivos encontrados: {cd['n_encontrado']} (esperado: {cd['n_esperado']})")
    if cd["faltantes"]:
        print(f"  FALTANTES ({len(cd['faltantes'])}): {cd['faltantes'][:10]}{' ...' if len(cd['faltantes']) > 10 else ''}")
    if cd["duplicadas"]:
        print(f"  DUPLICADAS ({len(cd['duplicadas'])}): {cd['duplicadas'][:10]}{' ...' if len(cd['duplicadas']) > 10 else ''}")
    if cd["extras"]:
        print(f"  EXTRAS/fora do grid teórico ({len(cd['extras'])}): {cd['extras'][:10]}")
    if not cd["faltantes"] and not cd["duplicadas"] and not cd["extras"] and cd["n_encontrado"] == cd["n_esperado"]:
        print("  OK -- contagem e unicidade de combinação confirmadas.")
    print()

    erros_schema = resultado["erros_schema"]
    print(f"Schema dos arquivos: {'OK' if not erros_schema else f'{len(erros_schema)} ERRO(S)'}")
    for erro in erros_schema[:20]:
        print(f"  {erro}")
    print()

    mi = resultado["manifesto_info"]
    print(f"Manifesto ({args.manifesto}): {mi['contagem']}")
    print(f"  {'OK' if mi['ok'] else 'FALHA'} -- success={mi['success']}, failed={mi['failed']}, pending={mi['pending']}, running={mi['running']}")
    print()

    resumo = resultado["resumo_por_celula"]
    print(f"Resumo de positiva_inativa não-vazia por célula ({len(resumo)} células com inativas):")
    if not resumo.empty:
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print(resumo.sort_values(["pi", "delta_t", "recompensa", "rho"]).to_string(index=False))
    else:
        print("  nenhuma célula com janelas positiva_inativa encontrada.")
    print()

    DIRETORIO_SAIDA.mkdir(parents=True, exist_ok=True)
    caminho_csv = DIRETORIO_SAIDA / "resumo_por_celula.csv"
    resumo.to_csv(caminho_csv, index=False)
    print(f"CSV salvo em {caminho_csv}")

    falhou = bool(cd["faltantes"] or cd["duplicadas"] or erros_schema or not mi["ok"])
    if falhou:
        raise SystemExit("Validação de integridade FALHOU -- ver detalhes acima.")
    print("\n=== Validação de integridade: TUDO OK ===")


if __name__ == "__main__":
    main()
