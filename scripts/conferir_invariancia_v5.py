r"""Conferência de invariância da v5 (compromisso da seção 5 de ``docs/registro_v5.md``).

Confere, só com leitura dos ``.h5`` de produção, que os cenários pareados têm as
mesmas janelas. Tudo é comparado com ``leitura_unica`` ×1, pelo nome do arquivo:

- ×10 e ×100: Fonte C, votos e metadados por janela;
- por desembolso ×1 e oráculo esparso: o mesmo e também a Fonte A.

A igualdade é exata, então a igualdade entre os demais cenários segue por
transitividade. A Fonte B nunca é lida, nem a Fonte A de ×10 e ×100. Nenhuma métrica
de detecção é calculada.

Uso (a partir da raiz do projeto):
    python -m scripts.conferir_invariancia_v5

Saída: ``output/conferencia_invariancia_v5/resumo.csv``. O código de saída é 1 se
houver divergência ou se alguma pasta não estiver completa e concluída.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from scripts.gerar_dataset_escala import run_id_da_combinacao
from scripts.gerar_dataset_v5 import montar_grade_v5, nome_da_pasta
from src.pipeline.config import expandir_grade

PASTA_SAIDA = "conferencia_invariancia_v5"

Cenario = tuple[str, float, float]
REFERENCIA: Cenario = ("leitura_unica", 1, 1)

_JANELA = ["classe", "window_id"]
_CHAVES: dict[str, list[str]] = {
    "fonte_c_secao": [*_JANELA, "unidade"],
    "fonte_c_municipio": [*_JANELA, "unidade"],
    "fonte_c_estado": [*_JANELA, "unidade"],
    "votos_candidato": [*_JANELA, "unidade", "candidato"],
    "metadados_janela": _JANELA,
    "fonte_a": [*_JANELA, "timestep"],
}
_SEM_FONTE_A = tuple(t for t in _CHAVES if t != "fonte_a")

COMPARACOES: dict[str, tuple[Cenario, tuple[str, ...]]] = {
    "leitura_unica_x1 vs leitura_unica_x10": (("leitura_unica", 10, 10), _SEM_FONTE_A),
    "leitura_unica_x1 vs leitura_unica_x100": (("leitura_unica", 100, 100), _SEM_FONTE_A),
    "leitura_unica_x1 vs por_desembolso_x1": (("por_desembolso", 1, 1), tuple(_CHAVES)),
    "leitura_unica_x1 vs oraculo_esparso": (("leitura_unica", 1, 0.1), tuple(_CHAVES)),
}


class Resultado(NamedTuple):
    """Comparação de uma tabela de um arquivo."""

    linhas: int
    divergencias: int
    chave_unica: bool


def pasta_do_cenario(raiz: Path, cenario: Cenario) -> Path:
    return raiz / nome_da_pasta(*cenario, prefixo="dataset_producao")


def problemas_da_pasta(pasta: Path, cenario: Cenario, esperados: set[str]) -> list[str]:
    """Problemas que impedem a conferência; não abre nenhum ``.h5``."""
    caminho = pasta / "METADATA.json"
    if not caminho.exists():
        return [f"{pasta}: sem METADATA.json"]
    metadata = json.loads(caminho.read_text(encoding="utf-8"))
    modo, escala, escala_b = cenario
    exigido = {"modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": modo,
               "escala": escala, "escala_fundo_b": escala_b}
    problemas = [
        f"{pasta}: {campo} = {metadata.get(campo)!r}, esperado {valor!r}"
        for campo, valor in exigido.items()
        if metadata.get(campo) != valor
    ]
    presentes = {p.name for p in pasta.glob("*.h5")}
    for rotulo, nomes in (("faltando", esperados - presentes), ("fora da grade", presentes - esperados)):
        if nomes:
            problemas.append(f"{pasta}: {len(nomes)} arquivo(s) {rotulo}, ex.: {sorted(nomes)[:3]}")
    return problemas


def ler_tabela(caminho: Path, tabela: str) -> pd.DataFrame | None:
    """Lê uma única tabela; ``None`` se ela não existir no arquivo."""
    with pd.HDFStore(str(caminho), mode="r") as store:
        return store[tabela] if f"/{tabela}" in store.keys() else None


def comparar_tabela(base: pd.DataFrame | None, outra: pd.DataFrame | None, chave: list[str]) -> Resultado:
    """Compara valor a valor, sem tolerância (NaN é igual a NaN).

    As linhas são pareadas por ``chave``. Se ela se repetir em algum dos lados, a
    junção cruzaria as repetidas; o pareamento passa então a ser pela ordem da
    linha dentro da janela, e a chave é comparada como valor. Divergência é linha
    com algum valor diferente ou sem par. Tabela ausente, ou com colunas ou tipos
    diferentes, diverge por inteiro.
    """
    if base is None or outra is None:
        return Resultado(0, max(1, *(len(t) for t in (base, outra) if t is not None), 0), True)
    if not base.dtypes.equals(outra.dtypes):
        return Resultado(0, max(1, len(base), len(outra)), True)

    chave_unica = not (base.duplicated(chave).any() or outra.duplicated(chave).any())
    if not chave_unica:
        chave = [*_JANELA, "_ordem"]
        base, outra = (t.assign(_ordem=t.groupby(_JANELA).cumcount()) for t in (base, outra))

    pares = base.merge(outra, on=chave, suffixes=("_base", "_outra"), validate="one_to_one")
    diferente = pd.Series(False, index=pares.index)
    for coluna in base.columns.difference(chave):
        a, b = pares[f"{coluna}_base"], pares[f"{coluna}_outra"]
        diferente |= (a != b) & ~(a.isna() & b.isna())
    sem_par = len(base) + len(outra) - 2 * len(pares)
    return Resultado(len(pares), int(diferente.sum()) + sem_par, chave_unica)


def conferir(raiz: Path = Path("output")) -> pd.DataFrame:
    """Confere os 5 cenários em ``raiz``, grava ``resumo.csv`` e o devolve.

    Raises
    ------
    SystemExit
        Antes de abrir qualquer ``.h5``, se a saída já existir ou se alguma pasta
        não estiver completa e concluída.
    """
    saida = raiz / PASTA_SAIDA
    if saida.exists():
        raise SystemExit(f"{saida} já existe; a conferência nunca sobrescreve.")
    nomes = sorted(f"{run_id_da_combinacao(c)}.h5" for c in expandir_grade(montar_grade_v5()))
    problemas = [
        p
        for cenario in (REFERENCIA, *(c for c, _ in COMPARACOES.values()))
        for p in problemas_da_pasta(pasta_do_cenario(raiz, cenario), cenario, set(nomes))
    ]
    if problemas:
        raise SystemExit("Conferência não iniciada:\n" + "\n".join(f"- {p}" for p in problemas))

    totais = {
        (comparacao, tabela): {"arquivos": 0, "linhas_comparadas": 0, "divergencias": 0}
        for comparacao, (_, tabelas) in COMPARACOES.items()
        for tabela in tabelas
    }
    divergentes: list[str] = []
    chaves_repetidas: list[str] = []
    for i, nome in enumerate(nomes, start=1):
        caminho_base = pasta_do_cenario(raiz, REFERENCIA) / nome
        base = {tabela: ler_tabela(caminho_base, tabela) for tabela in _CHAVES}
        for comparacao, (cenario, tabelas) in COMPARACOES.items():
            for tabela in tabelas:
                outra = ler_tabela(pasta_do_cenario(raiz, cenario) / nome, tabela)
                r = comparar_tabela(base[tabela], outra, _CHAVES[tabela])
                total = totais[comparacao, tabela]
                total["arquivos"] += 1
                total["linhas_comparadas"] += r.linhas
                total["divergencias"] += r.divergencias
                if r.divergencias:
                    divergentes.append(f"{comparacao} | {tabela} | {nome}: {r.divergencias}")
                if not r.chave_unica:
                    chaves_repetidas.append(f"{comparacao} | {tabela} | {nome}")
        if i % 25 == 0 or i == len(nomes):
            print(f"{i}/{len(nomes)} arquivos conferidos, {len(divergentes)} comparações divergentes", flush=True)

    resumo = pd.DataFrame([{"comparacao": c, "tabela": t, **total} for (c, t), total in totais.items()])
    saida.mkdir(parents=True)
    resumo.to_csv(saida / "resumo.csv", index=False)

    print(resumo.to_string(index=False))
    _listar("Divergências", divergentes)
    _listar("Tabelas com chave repetida, pareadas pela ordem na janela", chaves_repetidas)
    return resumo


def _listar(titulo: str, itens: list[str], limite: int = 20) -> None:
    print(f"{titulo}: {len(itens)}")
    for item in itens[:limite]:
        print(f"- {item}")


def resumo_aprovado(resumo: pd.DataFrame) -> bool:
    """Sem divergência e com alguma linha comparada em todas as tabelas."""
    return bool((resumo["divergencias"] == 0).all() and (resumo["linhas_comparadas"] > 0).all())


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    if not resumo_aprovado(conferir()):
        raise SystemExit("REPROVADO: há divergência ou tabela sem nenhuma linha comparada.")
    print("APROVADO: nenhuma divergência.")


if __name__ == "__main__":
    main()
