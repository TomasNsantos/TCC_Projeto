r"""Deslocamento do candidato-alvo na v5, por grupo e recompensa.

Análise descritiva, posterior aos resultados. Só lê os ``.h5`` de produção de
``leitura_unica`` ×1; votos e metadados são idênticos nas demais escalas
(``output/conferencia_invariancia_v5/resumo.csv``).

    deslocamento = votos do alvo / votos da janela (todas as seções) − popularidade_alvo

A mesma janela existe nos 5 níveis de π. O script confere que ela é idêntica em
todos e resume só π = 0,50.

Uso (raiz do projeto, com o código já commitado):
    python -u -m scripts.deslocamento_alvo_v5

Saída nova em ``output/deslocamento_alvo_v5/``; nunca sobrescreve.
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
import tables

from scripts.conferir_invariancia_v5 import REFERENCIA, ler_tabela, pasta_do_cenario, problemas_da_pasta
from scripts.gerar_dataset_escala import run_id_da_combinacao
from scripts.gerar_dataset_producao_v4 import _git_commit_atual, _git_dirty
from scripts.gerar_dataset_v5 import montar_grade_v5
from src.pipeline.config import N_JANELAS_POR_CLASSE_PADRAO, RECOMPENSAS_V5, expandir_grade
from src.pipeline.loader import _derivar_grupo, extrair_parametros_cenario
from src.pipeline.storage import PREFIXO_POPULARIDADE_CANDIDATO, calcular_split

PASTA_SAIDA = "deslocamento_alvo_v5"
DEFINICAO = "votos do alvo / total de votos da janela, somando todas as seções - popularidade_alvo da janela"
PI_USADO = 0.5
GRUPOS = ("negativa", "positiva_ativa", "positiva_inativa")
TOTAL = "total"
PERCENTIS = {"p05": 0.05, "p25": 0.25, "mediana": 0.5, "p75": 0.75, "p95": 0.95}
_JANELA = ["classe", "window_id"]
_CHAVE = ["recompensa", "rho", "seed", *_JANELA]
_INVARIANTES = ["grupo", "votos_alvo", "votos_total", "popularidade_alvo", "deslocamento"]

CONTAGENS_ESPERADAS = {
    ("todas", TOTAL): {"negativa": 90_000, "positivas": 90_000},
    ("teste", TOTAL): {"negativa": 13_500, "positiva_ativa": 10_531, "positiva_inativa": 2_969},
    ("teste", 0.5): {"positiva_ativa": 1_531, "positiva_inativa": 2_969},
}
ORIGEM_ANOTADOS = "v4, semente 1"
ANOTADOS: tuple[tuple[str, float | str, float], ...] = (
    ("positiva_ativa", TOTAL, 0.465),
    ("positiva_ativa", 0.5, 0.134),
    ("positiva_ativa", 1.0, 0.439),
    ("positiva_ativa", 1.5, 0.603),
    ("positiva_inativa", TOTAL, 0.189),
    ("negativa", TOTAL, 0.080),
)
"""Médias medidas no v4 (Δt = 24, semente 1, todas as janelas), citadas em
``docs/desenho_v5.md``. Comparação entre versões, não validação."""


def nomes_esperados() -> list[str]:
    return sorted(f"{run_id_da_combinacao(c)}.h5" for c in expandir_grade(montar_grade_v5()))


def deslocamento_por_janela(metadados: pd.DataFrame, votos: pd.DataFrame, origem: str = "") -> pd.DataFrame:
    """Uma linha por janela, com grupo, votos, popularidade e deslocamento.

    Aborta se a janela não tiver votos do alvo, se ``popularidade_alvo`` não for a do
    ``candidato_alvo`` ou se ``split`` não for o de ``calcular_split``. As comparações
    são exatas.
    """
    if metadados.duplicated(_JANELA).any() or votos.duplicated([*_JANELA, "unidade", "candidato"]).any():
        raise SystemExit(f"{origem}: janela ou contagem de votos repetida.")
    colunas_p = [f"{PREFIXO_POPULARIDADE_CANDIDATO}{i}" for i in range(votos["candidato"].nunique())]
    p_alvo = metadados[colunas_p].to_numpy()[np.arange(len(metadados)), metadados["candidato_alvo"].to_numpy()]
    diferenca = np.abs(p_alvo - metadados["popularidade_alvo"].to_numpy())
    if not (diferenca == 0).all():
        raise SystemExit(f"{origem}: popularidade_alvo difere da popularidade do candidato_alvo em "
                         f"{int((diferenca != 0).sum())} janelas; diferença máxima {np.nanmax(diferenca):.3e}.")
    split = metadados["window_id"].map(lambda w: calcular_split(w, N_JANELAS_POR_CLASSE_PADRAO))
    if not (split == metadados["split"]).all():
        raise SystemExit(f"{origem}: split gravado difere de calcular_split.")

    total = votos.groupby(_JANELA)["votos"].sum().rename("votos_total").reset_index()
    alvo = votos.rename(columns={"candidato": "candidato_alvo"}).groupby([*_JANELA, "candidato_alvo"])["votos"].sum()
    saida = metadados[[*_JANELA, "split", "candidato_alvo", "popularidade_alvo"]].assign(
        grupo=_derivar_grupo(metadados["classe"], metadados["contrato_ativado"])
    )
    saida = saida.merge(total, on=_JANELA, how="left", validate="one_to_one")
    saida = saida.merge(alvo.rename("votos_alvo").reset_index(), on=[*_JANELA, "candidato_alvo"], how="left",
                        validate="one_to_one")
    if saida[["grupo", "votos_alvo", "votos_total"]].isna().any(axis=None) or (saida["votos_total"] == 0).any():
        raise SystemExit(f"{origem}: janela sem grupo ou sem votos.")
    saida["fracao_alvo"] = saida["votos_alvo"] / saida["votos_total"]
    saida["deslocamento"] = saida["fracao_alvo"] - saida["popularidade_alvo"]
    return saida


def conferir_niveis_de_pi(janelas: pd.DataFrame) -> pd.DataFrame:
    """Devolve só as janelas de ``PI_USADO``, depois de conferir que são idênticas,
    sem tolerância, às dos outros níveis de π."""
    por_pi = {pi: df.set_index(_CHAVE).sort_index() for pi, df in janelas.groupby("pi")}
    if PI_USADO not in por_pi:
        raise SystemExit(f"π = {PI_USADO} ausente.")
    base = por_pi[PI_USADO]
    for pi, outro in por_pi.items():
        if not (base.index.is_unique and base.index.equals(outro.index)):
            raise SystemExit(f"π = {pi}: as janelas não são as mesmas de π = {PI_USADO}.")
        for coluna in _INVARIANTES:
            diferentes = (base[coluna] != outro[coluna]).to_numpy()
            if diferentes.any():
                maxima = "" if coluna == "grupo" else f"; diferença máxima {(base[coluna] - outro[coluna]).abs().max():.3e}"
                raise SystemExit(f"π = {pi}: {coluna} difere de π = {PI_USADO} em {int(diferentes.sum())} janelas{maxima}.")
    return base.reset_index()


def resumir(janelas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por recorte, grupo e recompensa (mais o total do grupo).
    Desvio-padrão amostral; grupo vazio tem ``n_janelas`` = 0 e o resto NaN."""
    linhas = []
    for recorte in ("todas", "teste"):
        do_recorte = janelas if recorte == "todas" else janelas[janelas["split"] == "test"]
        for grupo in GRUPOS:
            do_grupo = do_recorte[do_recorte["grupo"] == grupo]
            for recompensa in (*RECOMPENSAS_V5, TOTAL):
                j = do_grupo if recompensa == TOTAL else do_grupo[do_grupo["recompensa"] == recompensa]
                d = j["deslocamento"]
                linhas.append({
                    "recorte": recorte, "grupo": grupo, "recompensa": recompensa, "n_janelas": len(j),
                    "media": d.mean(), "desvio_padrao": d.std(ddof=1),
                    **{nome: d.quantile(q) for nome, q in PERCENTIS.items()},
                    "media_fracao_alvo": j["fracao_alvo"].mean(),
                    "media_popularidade_alvo": j["popularidade_alvo"].mean(),
                })
    return pd.DataFrame(linhas)


def _celula(resumo: pd.DataFrame, recorte: str, grupo: str, recompensa: float | str) -> pd.Series:
    linha = resumo[(resumo["recorte"] == recorte) & (resumo["grupo"] == grupo) & (resumo["recompensa"] == recompensa)]
    return linha.iloc[0]


def conferir_contagens(resumo: pd.DataFrame) -> list[dict]:
    """Contagens esperadas; só informa, não aborta."""
    linhas = []
    for (recorte, recompensa), esperadas in CONTAGENS_ESPERADAS.items():
        for grupo, esperado in esperadas.items():
            grupos = GRUPOS[1:] if grupo == "positivas" else (grupo,)
            obtido = sum(int(_celula(resumo, recorte, g, recompensa)["n_janelas"]) for g in grupos)
            linhas.append({"recorte": recorte, "grupo": grupo, "recompensa": recompensa, "esperado": esperado,
                           "obtido": obtido, "ok": obtido == esperado})
    return linhas


def comparar_com_anotados(resumo: pd.DataFrame) -> list[dict]:
    """Médias da v5 ao lado das do v4. A diferença sai só no recorte ``todas``, o
    mesmo da medição do v4."""
    linhas = []
    for grupo, recompensa, anotado in ANOTADOS:
        todas, teste = (float(_celula(resumo, r, grupo, recompensa)["media"]) for r in ("todas", "teste"))
        linhas.append({"grupo": grupo, "recompensa": recompensa, "origem_anotado": ORIGEM_ANOTADOS,
                       "media_anotada": anotado, "media_v5_todas": todas, "diferenca_todas": todas - anotado,
                       "media_v5_teste": teste})
    return linhas


def executar(raiz: Path = Path("output")) -> tuple[pd.DataFrame, dict]:
    """Calcula, confere e grava. Devolve a tabela do CSV e o conteúdo do JSON."""
    saida = raiz / PASTA_SAIDA
    if saida.exists():
        raise SystemExit(f"{saida} já existe; o script nunca sobrescreve.")
    pasta = pasta_do_cenario(raiz, REFERENCIA)
    nomes = nomes_esperados()
    faltando = [n for n in nomes if not (pasta / n).exists()]
    if faltando:
        raise SystemExit(f"{len(faltando)} arquivo(s) faltando em {pasta}:\n" + "\n".join(faltando))
    problemas = problemas_da_pasta(pasta, REFERENCIA, set(nomes))
    if problemas:
        raise SystemExit("\n".join(problemas))
    git_commit, git_dirty = _git_commit_atual(), _git_dirty()

    partes = []
    for i, nome in enumerate(nomes, start=1):
        metadados, votos = (ler_tabela(pasta / nome, t) for t in ("metadados_janela", "votos_candidato"))
        if metadados is None or votos is None:
            raise SystemExit(f"{nome}: sem metadados_janela ou votos_candidato.")
        cenario = extrair_parametros_cenario(pasta / nome)
        partes.append(deslocamento_por_janela(metadados, votos, nome).assign(
            recompensa=cenario.recompensa, rho=cenario.rho, seed=cenario.seed, pi=cenario.pi))
        if i % 50 == 0 or i == len(nomes):
            print(f"{i}/{len(nomes)} arquivos lidos", flush=True)

    resumo = resumir(conferir_niveis_de_pi(pd.concat(partes, ignore_index=True)))
    inativas = {str(r): int(_celula(resumo, "todas", "positiva_inativa", r)["n_janelas"]) for r in RECOMPENSAS_V5 if r >= 1.0}
    registro = {
        "papel": "descritivo, posterior aos resultados", "pasta_entrada": str(pasta), "n_arquivos": len(nomes),
        "definicao": DEFINICAO, "pi_usado": PI_USADO,
        "niveis_de_pi": "janelas idênticas nos 5 níveis de π, em comparação exata",
        "desvio_padrao": "amostral (n - 1)", "percentis": "interpolação linear",
        "conferencia_contagens": conferir_contagens(resumo),
        "n_inativas_por_recompensa_todas": inativas,
        "comparacao_com_v4": {
            "origem_dos_valores_anotados": ORIGEM_ANOTADOS,
            "natureza": "comparação entre versões, não validação", "linhas": comparar_com_anotados(resumo),
        },
        "git_commit": git_commit, "git_dirty": git_dirty, "data": datetime.now(timezone.utc).isoformat(),
        "versoes": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                    "tables": tables.__version__},
    }
    texto = json.dumps(registro, indent=2, ensure_ascii=False)
    saida.mkdir(parents=True)
    resumo.to_csv(saida / "deslocamento_alvo.csv", index=False)
    (saida / "parametros.json").write_text(texto, encoding="utf-8")
    return resumo, registro


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam π nem ×
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    resumo, registro = executar()
    with pd.option_context("display.width", 240, "display.max_columns", None):
        print(f"\n=== deslocamento_alvo.csv ===\n{resumo.round(4).to_string(index=False)}")
        print(f"\n=== Contagens ===\n{pd.DataFrame(registro['conferencia_contagens']).to_string(index=False)}")
        print(f"\n=== Médias anotadas ({ORIGEM_ANOTADOS}): comparação entre versões, não validação ===")
        print(pd.DataFrame(registro["comparacao_com_v4"]["linhas"]).round(4).to_string(index=False))
    inativas = registro["n_inativas_por_recompensa_todas"]
    print(f"\nInativas no recorte 'todas', por recompensa: {inativas}"
          + (" ATENÇÃO: há inativas acima da recompensa 0,5." if any(inativas.values()) else ""))
    print(f"git_commit {registro['git_commit']}, git_dirty {registro['git_dirty']}")


if __name__ == "__main__":
    main()
