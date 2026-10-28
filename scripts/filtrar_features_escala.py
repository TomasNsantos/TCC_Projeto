r"""Cria cópias filtradas das pastas de features para a comparação entre
escalas (``docs/registro_previo_escala_fundo.md``): mesmas colunas, mesmos
arquivos (``features.parquet`` e ``metadados.parquet``), só menos linhas. A
coluna ``split`` do original é preservada (nenhum re-sorteio) e a pasta de
origem não é alterada.

Alvos (``--alvo``):

- ``escala1``        <- ``features_agregadas_v4``, seeds 1 e 2, todos os Δt
- ``escala1_dt24``   <- ``features_agregadas_v4``, seeds 1 e 2, Δt = 24
- ``escala10_dt24``  <- ``features_agregadas_v4_escala10``, Δt = 24

O ×100 já é gerado só com Δt = 24 e não precisa de cópia. Cada destino é
``features_agregadas_v4_<alvo>``, então a ablação deriva a saída como
``output/ablacao_v4_<alvo>``. Nunca sobrescreve: recusa se o destino existir.

Uso (a partir da raiz do projeto):
    python -m scripts.filtrar_features_escala --alvo escala1 escala1_dt24
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.config import SEEDS_PRODUCAO_V4
from src.pipeline.m2_xgboost import carregar_dataset_m2

SEEDS_ESCALA: list[int] = list(SEEDS_PRODUCAO_V4[:2])
_PREFIXO_TEMPORARIA = ".tmp_filtro_"
"""Não casa com ``features_agregadas_(.+)$`` (regex da ablação), então uma
temporária remanescente nunca é lida como pasta de features."""


@dataclass(frozen=True)
class Alvo:
    nome: str
    origem: str  # nome da pasta de features de origem, dentro de ``raiz``
    delta_t: float | None  # None = todos os Δt

    @property
    def destino(self) -> str:
        return f"features_agregadas_v4_{self.nome}"


ALVOS: dict[str, Alvo] = {
    "escala1": Alvo("escala1", "features_agregadas_v4", None),
    "escala1_dt24": Alvo("escala1_dt24", "features_agregadas_v4", 24.0),
    "escala10_dt24": Alvo("escala10_dt24", "features_agregadas_v4_escala10", 24.0),
}


def filtrar(
    features: pd.DataFrame, metadados: pd.DataFrame, seeds: list[int], delta_t: float | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filtra as duas tabelas (alinhadas por posição) pela mesma máscara,
    calculada sobre ``metadados``. Preserva colunas, ordem e dtypes."""
    mascara = metadados["seed"].isin(seeds).to_numpy()
    if delta_t is not None:
        mascara &= np.isclose(metadados["delta_t"].to_numpy(dtype=float), delta_t)
    if not mascara.any():
        raise SystemExit(f"O filtro (seeds={seeds}, delta_t={delta_t}) não deixou nenhuma linha.")
    return features[mascara].reset_index(drop=True), metadados[mascara].reset_index(drop=True)


def validar_alvo(alvo: Alvo, raiz: Path) -> tuple[Path, Path]:
    origem, destino = raiz / alvo.origem, raiz / alvo.destino
    faltando = [p.name for p in (origem / "features.parquet", origem / "metadados.parquet") if not p.exists()]
    if faltando:
        raise SystemExit(f"[{alvo.nome}] origem {origem} sem {faltando}.")
    if destino.exists():
        raise SystemExit(
            f"[{alvo.nome}] destino {destino} já existe -- recusando para não sobrescrever "
            "(apague a pasta manualmente se quiser refazer)."
        )
    return origem, destino


def gerar_copia(alvo: Alvo, raiz: Path) -> dict:
    origem, destino = validar_alvo(alvo, raiz)
    features, metadados = carregar_dataset_m2(origem / "features.parquet", origem / "metadados.parquet")
    f_novo, m_novo = filtrar(features, metadados, SEEDS_ESCALA, alvo.delta_t)

    temporaria = raiz / f"{_PREFIXO_TEMPORARIA}{alvo.nome}"
    try:
        if temporaria.exists():  # resto de uma execução interrompida, prefixo próprio
            shutil.rmtree(temporaria)
        temporaria.mkdir(parents=True)
        f_novo.to_parquet(temporaria / "features.parquet", index=False)
        m_novo.to_parquet(temporaria / "metadados.parquet", index=False)
        resumo = {
            "alvo": alvo.nome,
            "origem": str(origem).replace("\\", "/"),
            "filtro": {"seeds": SEEDS_ESCALA, "delta_t": alvo.delta_t},
            "linhas_origem": len(features),
            "linhas_destino": len(f_novo),
        }
        (temporaria / "FILTRO.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
        temporaria.rename(destino)
    finally:
        if temporaria.exists():
            shutil.rmtree(temporaria, ignore_errors=True)
    return resumo


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alvo", nargs="+", choices=sorted(ALVOS), required=True, help="Cópias a criar.")
    parser.add_argument("--raiz", type=Path, default=Path("output"), help="Pasta que contém as de features (padrão: output).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for fluxo in (sys.stdout, sys.stderr):  # consoles cp1252 do Windows não codificam Δ
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    alvos = [ALVOS[nome] for nome in dict.fromkeys(args.alvo)]
    for alvo in alvos:  # valida todos antes de gravar qualquer um
        validar_alvo(alvo, args.raiz)

    gerados = []
    for alvo in alvos:
        resumo = gerar_copia(alvo, args.raiz)
        print(f"{alvo.nome}: {resumo['linhas_origem']} -> {resumo['linhas_destino']} linhas "
              "(features e metadados)")
        gerados.append(args.raiz / alvo.destino)
    print("Arquivos gerados:")
    for pasta in gerados:
        for arquivo in sorted(pasta.iterdir()):
            print(f"  {arquivo}")


if __name__ == "__main__":
    main()
