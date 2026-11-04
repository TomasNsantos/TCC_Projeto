r"""Gera o ``METADATA.json`` do congelamento da análise de sensibilidade à escala
do tráfego de fundo: data, commits de referência, versões de ambiente,
escalas e seeds, contagem de ``.h5`` por pasta de dataset e SHA-256 dos
artefatos que sustentam os resultados.

Só lê ``output/``, ``docs/`` e o git; escreve apenas o arquivo de saída
(``METADATA.json`` na raiz por padrão) e recusa se ele já existir. Nada do que
é lido é alterado. Não registra nomes nem e-mails.

Uso (a partir da raiz do projeto):
    python -m scripts.gerar_metadata_congelamento
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from src.pipeline.config import SEEDS_PRODUCAO_V4

COMMITS_REFERENCIA: dict[str, str] = {
    "registro_previo": "c730ee8",
    "gerar_dataset_escala": "9e4a1e7",
    "filtrar_features_escala": "e8909e8",
    "comparar_escalas": "3a511a7",
}
PACOTES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")
ESCALAS = [1, 10, 100]
SEEDS_COMPARACAO: list[int] = list(SEEDS_PRODUCAO_V4[:2])

PASTAS_FILTRADAS = (
    "features_agregadas_v4_escala1",
    "features_agregadas_v4_escala1_dt24",
    "features_agregadas_v4_escala10_dt24",
)
ARQUIVOS_DOCS = (
    "docs/registro_previo_escala_fundo.md",
    "docs/resultados_escalas_x1_x10_x100_ULTIMAVERSAOFINAL_FONTEDEVERDADE.xlsx",
)
PADROES_DATASET = ("dataset_*", "piloto_*", "_m1_entrada_*")

NOTAS_FIXAS: dict[str, str] = {
    "a": "O M1 de ×1 usou hard links dos seeds 1–2 de dataset_producao_v4 (output/_m1_entrada_escala1), "
         "sem copiar os .h5.",
    "b": "A comparação principal entre escalas é em Δt=24; os demais Δt (0 e 2) são descritivos.",
    "c": "output/, manifesto*.db e mlflow.db não estão no git.",
}
NOTAS_IGNORADOS: dict[str, str] = {
    "ablacao_escala10.txt1=1": "execução duplicada da ablação ×10 (todos os Δt) em 28/10; mesmas iterações e "
                               "resultados, diferem só os tempos de treino",
}
_NOTA_IGNORADO_PADRAO = "fora do padrão *.txt; não entra em sha256_arquivos"


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _rel(caminho: Path, raiz: Path) -> str:
    return caminho.relative_to(raiz).as_posix()


def hash_de_arquivos(arquivos: list[Path], raiz: Path) -> dict[str, str | None]:
    """SHA-256 por caminho relativo (ordenado); arquivo ausente vira ``None``."""
    return {_rel(a, raiz): (sha256_arquivo(a) if a.is_file() else None) for a in sorted(arquivos)}


def coletar_hashes(raiz: Path) -> tuple[dict[str, str | None], dict[str, dict]]:
    """Retorna (sha256_arquivos, ignorados). Padrões resolvidos por glob; os
    arquivos de nome fixo ausentes aparecem com ``None`` em vez de sumirem."""
    saida = raiz / "output"
    alvos: list[Path] = []
    alvos += sorted((saida / "comparacao_escalas").glob("*.csv")) + [saida / "comparacao_escalas" / "resumo.txt"]
    for pasta in sorted(saida.glob("ablacao_v4*")):
        alvos += sorted(pasta.glob("*.csv"))
    alvos += sorted((saida / "logs").glob("*.txt"))
    alvos += [saida / nome / "FILTRO.json" for nome in PASTAS_FILTRADAS]
    alvos += [raiz / doc for doc in ARQUIVOS_DOCS]

    ignorados: dict[str, dict] = {}
    for f in sorted((saida / "logs").glob("*.txt*")):
        if f.suffix != ".txt" and f.is_file():
            ignorados[_rel(f, raiz)] = {"sha256": sha256_arquivo(f),
                                        "nota": NOTAS_IGNORADOS.get(f.name, _NOTA_IGNORADO_PADRAO)}
    return hash_de_arquivos(alvos, raiz), ignorados


def contar_h5(raiz: Path) -> dict[str, int]:
    saida = raiz / "output"
    pastas = sorted({p for padrao in PADROES_DATASET for p in saida.glob(padrao) if p.is_dir()})
    return {_rel(p, raiz): len(list(p.glob("*.h5"))) for p in pastas}


def _git(raiz: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=raiz, capture_output=True, text=True, encoding="utf-8", check=True)
    return r.stdout.strip()


def coletar_git(raiz: Path, commits: dict[str, str]) -> dict:
    """HEAD, os commits de referência (hash completo + assunto) e o estado do
    working tree (``git status --porcelain``, ignorando ``.claude/``). Não lê
    autor nem e-mail."""
    porcelain = [linha for linha in _git(raiz, "status", "--porcelain").splitlines()
                 if linha.strip() and not linha[3:].startswith(".claude")]
    referencia = {}
    for rotulo, curto in commits.items():
        completo = _git(raiz, "rev-parse", "--verify", f"{curto}^{{commit}}")
        referencia[rotulo] = {"hash": completo, "hash_curto": curto, "assunto": _git(raiz, "log", "-1", "--format=%s", completo)}
    return {"head": _git(raiz, "rev-parse", "HEAD"), "head_curto": _git(raiz, "rev-parse", "--short", "HEAD"),
            "git_dirty": bool(porcelain), "git_status_porcelain": porcelain, "commits_referencia": referencia}


def coletar_ambiente() -> dict:
    return {"python": platform.python_version(), "pacotes": {p: metadata.version(p) for p in PACOTES}}


def montar_metadata(raiz: Path, commits: dict[str, str] | None = None) -> dict:
    agora = datetime.now(timezone.utc)
    sha, ignorados = coletar_hashes(raiz)
    return {
        "descricao": "Congelamento da análise de sensibilidade à escala do tráfego de fundo (registro prévio c730ee8).",
        "data_utc": agora.isoformat(timespec="seconds"),
        "data_local": agora.astimezone().isoformat(timespec="seconds"),
        "git": coletar_git(raiz, commits or COMMITS_REFERENCIA),
        "ambiente": coletar_ambiente(),
        "escalas": ESCALAS,
        "seeds": {"comparacao_entre_escalas": SEEDS_COMPARACAO, "dataset_producao_v4": list(SEEDS_PRODUCAO_V4)},
        "contagem_h5": contar_h5(raiz),
        "sha256_arquivos": sha,
        "ignorados": ignorados,
        "notas": NOTAS_FIXAS,
    }


def gravar(metadata_: dict, destino: Path) -> None:
    if destino.exists():
        raise SystemExit(f"{destino} já existe -- recusando para não sobrescrever (apague manualmente para refazer).")
    temporaria = destino.parent / f".tmp_{destino.name}"
    try:
        temporaria.write_text(json.dumps(metadata_, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporaria.rename(destino)
    finally:
        if temporaria.exists():
            temporaria.unlink()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raiz", type=Path, default=Path("."), help="Raiz do projeto (padrão: .).")
    parser.add_argument("--saida", type=Path, default=None, help="Arquivo de saída (padrão: <raiz>/METADATA.json).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    destino = args.saida or args.raiz / "METADATA.json"
    if destino.exists():  # falha antes de qualquer leitura pesada
        raise SystemExit(f"{destino} já existe -- recusando para não sobrescrever (apague manualmente para refazer).")
    meta = montar_metadata(args.raiz)
    gravar(meta, destino)
    print(f"Gravado: {destino} ({len(meta['sha256_arquivos'])} hashes, {len(meta['ignorados'])} ignorados)")


if __name__ == "__main__":
    main()
