r"""Gera o dataset de PRODUÇÃO v4 -- grid completo, 5 seeds, com os dois
confundidores LIGADOS (popularidade Dirichlet (a) e tráfego de fundo na
positiva (b)). NÃO roda a geração completa por importação -- `main()` só
executa via `python -m scripts.gerar_dataset_producao_v4`.

Uso (a partir da raiz do projeto, para `import src....` resolver):
``python -m scripts.gerar_dataset_producao_v4 --n-jobs 3``

Diferenças em relação a ``gerar_dataset_producao_v3.py`` (que gerou o
v3, usado como base de comparação em todo este módulo):
1. Grid completo com os 3 níveis de `delta_t` (v3 tinha só a correção de
   delta_t=0.0; o grid completo já existe espalhado entre v2+v3) e 5
   seeds (`config.SEEDS_PRODUCAO_V4`), não 2.
2. ``alpha_popularidade=config.ALPHA_POPULARIDADE_V4`` (confundidor (a)
   LIGADO) e ``superpor_trafego_fundo_positiva=True`` (confundidor (b)
   LIGADO) -- as duas mudanças de CONTEÚDO gerado em relação ao v3; ver
   CLAUDE.md para o mecanismo de cada confundidor. Placeholders de
   Fonte A/B e `tau_kendall` permanecem IDÊNTICOS ao v3 -- não ajustados
   para obter nenhum resultado específico.
3. Output/manifesto/MLflow em diretório e nomes NOVOS
   (`output/dataset_producao_v4/`), nunca sobrescrevendo o v3.
4. CLI via `argparse` (primeira vez no projeto) -- `--n-jobs` obrigatório
   (sem default escondido), `--retomar` (permite rodar sobre um
   diretório já existente, com checagem de compatibilidade via
   `METADATA.json`), `--piloto` (grid reduzido de validação, ver
   `montar_grade_piloto`).
5. Pré-checagens de espaço em disco/RAM, `METADATA.json` com
   `git_commit`/`git_dirty`, e `SetThreadExecutionState` (Windows) para
   impedir suspensão durante a geração completa -- nenhum desses existia
   em v1/v2/v3.

PLACEHOLDERS -- estado de calibração dos parâmetros usados aqui
------------------------------------------------------------------
Copiados literalmente de ``gerar_dataset_producao_v3.py``, sem nenhum
ajuste -- mesma pendência de calibração (CLAUDE.md, Item 5), não
resolvida por esta tarefa.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil

from src.pipeline.config import (
    ALPHA_POPULARIDADE_V4,
    N_JANELAS_POR_CLASSE_PADRAO,
    SEEDS_PRODUCAO_V4,
    GradeFatorial,
    ParametrosPopulacionaisStub,
    ParametrosStubGeracao,
    expandir_grade,
)
from src.pipeline.geracao import criar_gerador_real
from src.pipeline.loader import carregar_arquivo
from src.pipeline.manifest import Manifesto
from src.pipeline.runner import orquestrar_paralelo
from src.pipeline.tracking import configurar_mlflow

# Idênticos ao v3 -- mesma pendência de calibração (CLAUDE.md, Item 5).
# NÃO ajustar nenhum destes valores para obter um resultado desejado.
TAXA_FONTE_A_PLACEHOLDER: float = 1.0
VOLUME_MEDIO_FONTE_A_PLACEHOLDER: float = 1.0
TAXA_FONTE_B_PLACEHOLDER: float = 1.0
TAU_KENDALL: float = 0.6

DIRETORIO_OUTPUT_PRODUCAO = Path("output/dataset_producao_v4")
CAMINHO_MANIFESTO_PRODUCAO = "manifesto_producao_v4.db"
CAMINHO_MLFLOW_PRODUCAO = DIRETORIO_OUTPUT_PRODUCAO / "mlflow_producao_v4.db"

DIRETORIO_OUTPUT_PILOTO = Path("output/dataset_producao_v4_piloto")
CAMINHO_MANIFESTO_PILOTO = "manifesto_producao_v4_piloto.db"
CAMINHO_MLFLOW_PILOTO = DIRETORIO_OUTPUT_PILOTO / "mlflow_producao_v4_piloto.db"

_ESPACO_LIVRE_MINIMO_PRODUCAO_GB: float = 12.0
_ESPACO_LIVRE_MINIMO_PILOTO_GB: float = 1.0
_RAM_LIVRE_AVISO_GB: float = 2.0

# SetThreadExecutionState -- só Windows, impede suspensão/hibernação
# durante a geração (produção completa pode levar ~7,8-8,9h). Ver
# CLAUDE.md para a justificativa completa.
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def montar_grade_producao() -> GradeFatorial:
    """Grid completo do v4: 5(pi) x 3(delta_t) x 3(recompensa) x 3(rho) x
    5(seeds) = 675 combinações. `g`/`beta` fixos (ver `GradeFatorial`)."""
    return GradeFatorial(
        g=["pool"],
        pi=[0.0, 0.5, 0.75, 0.9, 0.95],
        delta_t=[0.0, 2.0, 24.0],
        recompensa=[0.5, 1.0, 1.5],
        rho=[0.0, 0.5, 1.0],
        beta=[1],
        seeds=SEEDS_PRODUCAO_V4,
    )


def montar_grade_piloto() -> GradeFatorial:
    """Grid reduzido de validação: 2(pi) x 2(delta_t) x 2(recompensa) x
    1(rho) x 1(seed) = 8 combinações. `pi=0.0` incluído explicitamente;
    `recompensa=0.5` garante `positiva_inativa` presente;
    `recompensa=1.5`/`delta_t=24.0` é a célula mais pesada do grid
    completo (maior janela de tráfego de fundo, maior recompensa)."""
    return GradeFatorial(
        g=["pool"],
        pi=[0.0, 0.5],
        delta_t=[0.0, 24.0],
        recompensa=[0.5, 1.5],
        rho=[0.5],
        beta=[1],
        seeds=[1],
    )


def montar_stub_geracao() -> ParametrosStubGeracao:
    return ParametrosStubGeracao(
        tau_kendall=TAU_KENDALL,
        taxa_fonte_a=TAXA_FONTE_A_PLACEHOLDER,
        volume_medio_fonte_a=VOLUME_MEDIO_FONTE_A_PLACEHOLDER,
        taxa_fonte_b=TAXA_FONTE_B_PLACEHOLDER,
    )


def montar_populacionais() -> ParametrosPopulacionaisStub:
    """As duas mudanças de CONTEÚDO do v4 em relação ao v3: confundidor
    (a) e (b) LIGADOS. `candidato_alvo=None` idêntico ao v3."""
    return ParametrosPopulacionaisStub(
        candidato_alvo=None,
        alpha_popularidade=ALPHA_POPULARIDADE_V4,
        superpor_trafego_fundo_positiva=True,
    )


def _git_commit_atual() -> str:
    try:
        resultado = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return resultado.stdout.strip()
    except Exception:
        return "desconhecido"


def _git_dirty() -> bool:
    try:
        resultado = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True, timeout=10
        )
        return bool(resultado.stdout.strip())
    except Exception:
        return False


def _resumo_grade(grade: GradeFatorial) -> dict:
    return {
        "g": grade.g,
        "pi": grade.pi,
        "delta_t": grade.delta_t,
        "recompensa": grade.recompensa,
        "rho": grade.rho,
        "beta": grade.beta,
        "seeds": grade.seeds,
    }


_CAMPOS_METADATA_COMPARAVEIS = ("git_commit", "alpha_popularidade", "superpor_trafego_fundo_positiva", "seeds", "grid")
"""Campos de METADATA.json que precisam ser IDÊNTICOS entre uma execução
com --retomar e o conteúdo já gerado no diretório -- divergência aqui
recusa a execução (ver `verificar_compatibilidade_retomada`). `git_dirty`
e `data_inicio` ficam de fora de propósito: são informativos, não afetam
o conteúdo gerado."""


def montar_metadata(populacionais: ParametrosPopulacionaisStub, grade: GradeFatorial) -> dict:
    return {
        "git_commit": _git_commit_atual(),
        "git_dirty": _git_dirty(),
        "data_inicio": datetime.now(timezone.utc).isoformat(),
        "alpha_popularidade": populacionais.alpha_popularidade,
        "superpor_trafego_fundo_positiva": populacionais.superpor_trafego_fundo_positiva,
        "seeds": grade.seeds,
        "grid": _resumo_grade(grade),
    }


def verificar_compatibilidade_retomada(diretorio: Path, metadata_nova: dict) -> None:
    """Se `diretorio/METADATA.json` já existir, compara os campos de
    `_CAMPOS_METADATA_COMPARAVEIS` com `metadata_nova` -- levanta
    `SystemExit` se qualquer um divergir. `git_dirty`/`data_inicio` NUNCA
    entram nesta comparação (ver docstring da constante).

    Se `METADATA.json` não existir (ex. diretório recém-criado com
    `--retomar` antes de qualquer sucesso), não há nada para comparar --
    não-op."""
    caminho_metadata = diretorio / "METADATA.json"
    if not caminho_metadata.exists():
        return

    metadata_existente = json.loads(caminho_metadata.read_text(encoding="utf-8"))
    divergentes = [
        campo
        for campo in _CAMPOS_METADATA_COMPARAVEIS
        if metadata_existente.get(campo) != metadata_nova.get(campo)
    ]
    if divergentes:
        raise SystemExit(
            f"--retomar recusado: METADATA.json existente em {caminho_metadata} diverge desta execução "
            f"nos campos {divergentes} -- existente={[metadata_existente.get(c) for c in divergentes]!r}, "
            f"nova={[metadata_nova.get(c) for c in divergentes]!r}. Rodar sobre este diretório com "
            "parâmetros diferentes dos que geraram o conteúdo já presente corromperia a consistência "
            "do dataset. Use um diretório novo se a intenção é mudar parâmetros."
        )


def verificar_diretorio_nao_sobrescreve(diretorio: Path, retomar: bool) -> None:
    """Recusa rodar se `diretorio` já existir com pelo menos um `.h5`, a
    menos que `retomar=True` -- proteção contra sobrescrever um dataset
    gerado por engano."""
    if not retomar and diretorio.exists() and any(diretorio.glob("*.h5")):
        raise SystemExit(
            f"{diretorio} já existe e contém arquivos .h5 -- recusando rodar sem --retomar, "
            "para não arriscar sobrescrever um dataset já gerado. Use --retomar para continuar "
            "uma execução interrompida (com checagem de compatibilidade de parâmetros), ou aponte "
            "para um diretório novo."
        )


def verificar_espaco_disco(diretorio: Path, minimo_gb: float) -> None:
    import shutil

    diretorio.parent.mkdir(parents=True, exist_ok=True) if not diretorio.exists() else None
    livre_gb = shutil.disk_usage(diretorio if diretorio.exists() else diretorio.parent).free / 1e9
    if livre_gb < minimo_gb:
        raise SystemExit(
            f"Espaço livre em disco insuficiente: {livre_gb:.1f} GB livres, mínimo exigido "
            f"{minimo_gb:.1f} GB. Libere espaço ou aponte para outro disco."
        )
    print(f"Espaço livre em disco: {livre_gb:.1f} GB (mínimo exigido: {minimo_gb:.1f} GB) -- OK")


def avisar_ram_livre() -> float:
    livre_gb = psutil.virtual_memory().available / 1e9
    if livre_gb < _RAM_LIVRE_AVISO_GB:
        print(f"AVISO: RAM livre baixa ({livre_gb:.2f} GB, piso recomendado {_RAM_LIVRE_AVISO_GB:.1f} GB) -- "
              "monitore o uso de memória durante a geração (ver CLAUDE.md, risco de OOM já observado "
              "no confundidor (b) V3 m=10000).")
    else:
        print(f"RAM livre: {livre_gb:.2f} GB -- OK")
    return livre_gb


@dataclass
class _RastreadorRSS:
    """Thread auxiliar que amostra o RSS somado (processo principal +
    filhos `loky`) a cada `intervalo_s`, guardando o MÁXIMO observado --
    `orquestrar_paralelo` é bloqueante, então a medição roda em paralelo
    numa thread leve, não dentro do fluxo principal."""

    intervalo_s: float = 1.0
    pico_rss_bytes: int = 0
    _parar: threading.Event = None  # type: ignore[assignment]
    _thread: threading.Thread = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._parar = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        processo_principal = psutil.Process()
        while not self._parar.is_set():
            try:
                processos = [processo_principal, *processo_principal.children(recursive=True)]
                rss_total = sum(p.memory_info().rss for p in processos if p.is_running())
                self.pico_rss_bytes = max(self.pico_rss_bytes, rss_total)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self._parar.wait(self.intervalo_s)

    def iniciar(self) -> None:
        self._thread.start()

    def parar(self) -> None:
        self._parar.set()
        self._thread.join(timeout=5)


def _manter_sistema_acordado() -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)


def _restaurar_sistema() -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def rodar_grade(
    grade: GradeFatorial,
    diretorio_output: Path,
    caminho_manifesto: str,
    caminho_mlflow: Path,
    n_jobs: int,
    n_janelas_por_classe: int = N_JANELAS_POR_CLASSE_PADRAO,
    rastrear_rss: bool = False,
) -> dict:
    """Roda `grade` via `orquestrar_paralelo` com o gerador real,
    envolto em `_manter_sistema_acordado`/`_restaurar_sistema` (Windows).
    Devolve `{"duracao_total_s": ..., "pico_rss_bytes": ... | None}`."""
    stub_geracao = montar_stub_geracao()
    populacionais = montar_populacionais()

    diretorio_output.mkdir(parents=True, exist_ok=True)
    metadata = montar_metadata(populacionais, grade)
    (diretorio_output / "METADATA.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    configurar_mlflow(caminho_mlflow)
    manifesto = Manifesto(caminho_manifesto)
    gerador = criar_gerador_real(populacionais, stub_geracao, diretorio_output)

    rastreador = _RastreadorRSS() if rastrear_rss else None
    if rastreador is not None:
        rastreador.iniciar()

    _manter_sistema_acordado()
    t0 = time.perf_counter()
    try:
        orquestrar_paralelo(
            grade,
            stub_geracao,
            populacionais,
            n_janelas_por_classe=n_janelas_por_classe,
            manifesto=manifesto,
            gerar_par_de_classes=gerador,
            n_jobs=n_jobs,
        )
    finally:
        _restaurar_sistema()
        duracao_total_s = time.perf_counter() - t0
        if rastreador is not None:
            rastreador.parar()

    manifesto.close()

    return {
        "duracao_total_s": duracao_total_s,
        "pico_rss_bytes": rastreador.pico_rss_bytes if rastreador is not None else None,
    }


def validar_piloto(diretorio_output: Path, n_janelas_por_classe: int = N_JANELAS_POR_CLASSE_PADRAO) -> None:
    """Checagens de sanidade sobre os arquivos gerados pelo piloto (ver
    CLAUDE.md para a lista completa)."""
    tabelas_esperadas = ("fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela")
    arquivos = sorted(diretorio_output.glob("*.h5"))
    if not arquivos:
        raise SystemExit(f"Nenhum arquivo .h5 encontrado em {diretorio_output} -- piloto não produziu saída.")

    encontrou_positiva_inativa_nao_vazia = False
    for caminho in arquivos:
        carregado = carregar_arquivo(caminho)
        metadados = carregado["metadados_janela"]
        for tabela in tabelas_esperadas:
            if tabela != "metadados_janela":
                pd.read_hdf(caminho, tabela)  # levanta KeyError se a tabela não existir

        assert len(metadados) == 2 * n_janelas_por_classe, (
            f"{caminho.name}: {len(metadados)} linhas em metadados_janela, esperado {2 * n_janelas_por_classe}"
        )

        # Reusa fracao_positiva_inativa_nao_vazia_por_celula (abaixo) em
        # vez de recalcular a mesma interseção de window_ids -- essa
        # função já encapsula sua própria leitura via carregar_arquivo
        # (I/O duplicado aceitável aqui: simplicidade > uma leitura
        # única, este é só um script de validação pontual, não o
        # caminho de geração em si).
        resultado = fracao_positiva_inativa_nao_vazia_por_celula(caminho)
        if resultado is not None and resultado["fracao_nao_vazia"] > 0:
            encontrou_positiva_inativa_nao_vazia = True

    print(f"Todos os {len(arquivos)} arquivos abrem corretamente, contagens de linhas conferem.")
    if encontrou_positiva_inativa_nao_vazia:
        print("Confirmado: janelas positiva_inativa têm Fonte A/B NÃO vazias (efeito do confundidor (b)).")
    else:
        print(
            "AVISO: nenhuma janela positiva_inativa com Fonte A/B não-vazia encontrada no piloto -- "
            "verifique se superpor_trafego_fundo_positiva está de fato ligada."
        )


def fracao_positiva_inativa_nao_vazia_por_celula(caminho: Path) -> dict | None:
    """Para UM arquivo (uma célula do grid), calcula a fração de janelas
    `positiva_inativa` (`classe=="positiva"`, `contrato_ativado==0.0`)
    cujo `window_id` tem pelo menos uma linha em Fonte A OU Fonte B --
    generaliza o booleano único de `validar_piloto` (que só reporta "achei
    alguma, em algum arquivo") para um número por célula, reusável por
    outros scripts (ex. `validar_integridade_dataset.py`) sem duplicar a
    lógica de leitura/filtro.

    Returns
    -------
    dict | None
        `{"n_inativas": int, "fracao_nao_vazia": float}`, ou `None` se o
        arquivo não tiver nenhuma janela `positiva_inativa` (célula onde
        o contrato sempre ativou, ex. recompensa alta -- `fracao` não é
        definível sobre zero janelas).
    """
    carregado = carregar_arquivo(caminho)
    metadados = carregado["metadados_janela"]

    inativas = metadados[(metadados["classe"] == "positiva") & (metadados["contrato_ativado"] == 0.0)]
    if inativas.empty:
        return None

    window_ids_inativas = set(inativas["window_id"])
    fonte_a_positiva = carregado["fonte_a"][carregado["fonte_a"]["classe"] == "positiva"]
    fonte_b_positiva = carregado["fonte_b"][carregado["fonte_b"]["classe"] == "positiva"]
    window_ids_nao_vazios = set(fonte_a_positiva["window_id"]) | set(fonte_b_positiva["window_id"])

    n_inativas = len(window_ids_inativas)
    n_nao_vazias = len(window_ids_inativas & window_ids_nao_vazios)
    return {"n_inativas": n_inativas, "fracao_nao_vazia": n_nao_vazias / n_inativas}


def calcular_projecao_piloto(duracao_total_s: float, n_combinacoes: int, n_jobs: int) -> tuple[float, float]:
    r"""Projeção de tempo (segundos) para o grid completo (675 arquivos),
    a partir do tempo de parede medido no piloto -- devolve
    ``(cota_superior_s, cota_inferior_s)``.

    ``duracao_total_s / n_combinacoes`` já é tempo de PAREDE por arquivo
    sob `n_jobs` workers rodando em paralelo (não um tempo serial por
    arquivo) -- dividir de novo por `n_jobs` ao projetar subestimaria o
    tempo em ~`n_jobs`x (bug corrigido: a fórmula antiga fazia
    exatamente isso). As duas cotas abaixo tratam esse tempo por arquivo
    como a unidade correta de escala, sem reaplicar o paralelismo:

    - **Cota superior** (pior caso, sem considerar que lotes grandes
      amortizam melhor o paralelismo): ``(duracao_total_s / n_combinacoes)
      × 675`` -- equivale a assumir que o tempo por arquivo observado no
      piloto se repete integralmente para cada um dos 675 arquivos, sem
      nenhum ganho de eficiência de lote.
    - **Cota inferior** (assume que o paralelismo se comporta igual em
      lotes maiores, sem efeito de cauda -- o último lote parcial, quando
      `n_combinacoes` não é múltiplo de `n_jobs`, não distorce a média):
      ``duracao_total_s / ceil(n_combinacoes / n_jobs) × 675 / n_jobs`` --
      normaliza pelo número de "rodadas" de workers que o piloto de fato
      precisou (``ceil(8/3)=3`` rodadas para 8 combinações com 3
      workers), depois escala essa taxa por rodada para 675 arquivos.
    """
    cota_superior_s = (duracao_total_s / n_combinacoes) * 675
    n_rodadas_piloto = math.ceil(n_combinacoes / n_jobs)
    cota_inferior_s = (duracao_total_s / n_rodadas_piloto) * 675 / n_jobs
    return cota_superior_s, cota_inferior_s


def imprimir_projecao_piloto(duracao_total_s: float, n_combinacoes: int, n_jobs: int) -> None:
    media_por_arquivo_s = duracao_total_s / n_combinacoes
    cota_superior_s, cota_inferior_s = calcular_projecao_piloto(duracao_total_s, n_combinacoes, n_jobs)
    print(f"\nTempo total do piloto ({n_combinacoes} combinações, n_jobs={n_jobs}): {duracao_total_s:.1f}s")
    print(f"Média por arquivo (tempo de parede, já com {n_jobs} workers): {media_por_arquivo_s:.1f}s")
    print(
        f"Projeção INDICATIVA para 675 arquivos -- "
        f"cota superior: {cota_superior_s / 3600:.2f}h; cota inferior: {cota_inferior_s / 3600:.2f}h -- "
        f"baseada em {n_combinacoes} amostras, 1 seed, não cobre todos os eixos do grid "
        "(pi em 0.75/0.9/0.95 e rho em 0.0/1.0 ausentes do piloto); não substitui as projeções "
        "estáticas já registradas no CLAUDE.md."
    )


def imprimir_pico_rss(pico_rss_bytes: int | None, ram_livre_inicio_gb: float) -> None:
    if pico_rss_bytes is None:
        return
    pico_rss_gb = pico_rss_bytes / 1e9
    print(
        f"\nPico de RSS da árvore de processos: {pico_rss_gb:.2f} GB "
        f"(RAM livre no início: {ram_livre_inicio_gb:.2f} GB)"
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-jobs",
        type=int,
        required=True,
        help="Número de processos paralelos (sem default -- nesta máquina, cpu_count()=4 sugere 3, "
        "ver CLAUDE.md; confirme o hardware real antes de escolher).",
    )
    parser.add_argument(
        "--retomar",
        action="store_true",
        help="Permite rodar sobre um diretório de output já existente (retoma via Manifesto). "
        "Recusa se METADATA.json existente divergir nos parâmetros desta execução.",
    )
    parser.add_argument(
        "--piloto",
        action="store_true",
        help="Roda o grid reduzido de validação (8 combinações) em diretório/manifesto separados, "
        "em vez do grid completo de produção (675 combinações).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if args.piloto:
        grade = montar_grade_piloto()
        diretorio_output = DIRETORIO_OUTPUT_PILOTO
        caminho_manifesto = CAMINHO_MANIFESTO_PILOTO
        caminho_mlflow = CAMINHO_MLFLOW_PILOTO
        espaco_minimo_gb = _ESPACO_LIVRE_MINIMO_PILOTO_GB
    else:
        grade = montar_grade_producao()
        diretorio_output = DIRETORIO_OUTPUT_PRODUCAO
        caminho_manifesto = CAMINHO_MANIFESTO_PRODUCAO
        caminho_mlflow = CAMINHO_MLFLOW_PRODUCAO
        espaco_minimo_gb = _ESPACO_LIVRE_MINIMO_PRODUCAO_GB

    combinacoes = expandir_grade(grade)
    populacionais = montar_populacionais()
    metadata_nova = montar_metadata(populacionais, grade)

    verificar_diretorio_nao_sobrescreve(diretorio_output, args.retomar)
    if args.retomar:
        verificar_compatibilidade_retomada(diretorio_output, metadata_nova)
    verificar_espaco_disco(diretorio_output, espaco_minimo_gb)
    ram_livre_inicio_gb = avisar_ram_livre()

    print(f"\n=== Geração do dataset de produção v4{' (PILOTO)' if args.piloto else ''} ===")
    print(f"Output: {diretorio_output}")
    print(f"Manifesto: {caminho_manifesto}")
    print(f"MLflow: {caminho_mlflow}")
    print(f"n_janelas_por_classe: {N_JANELAS_POR_CLASSE_PADRAO}")
    print(f"seeds: {grade.seeds}")
    print(f"n_jobs: {args.n_jobs}")
    print(f"combinações: {len(combinacoes)}")
    print(f"alpha_popularidade: {populacionais.alpha_popularidade} (confundidor (a))")
    print(f"superpor_trafego_fundo_positiva: {populacionais.superpor_trafego_fundo_positiva} (confundidor (b))")
    if not args.piloto:
        print(
            "\nProjeções de tempo registradas no CLAUDE.md: serial ≈22,5h; paralelo (n_jobs=3) ≈7,5h "
            "sem a flag (b); ≈8,4h (faixa ≈7,8-8,9h) com a flag (b) ligada (esta execução)."
        )
    print()

    resultado = rodar_grade(
        grade,
        diretorio_output,
        caminho_manifesto,
        caminho_mlflow,
        n_jobs=args.n_jobs,
        rastrear_rss=args.piloto,
    )

    print(f"\nConcluído. Verifique os HDF5s em {diretorio_output}")

    if args.piloto:
        validar_piloto(diretorio_output)
        imprimir_projecao_piloto(resultado["duracao_total_s"], len(combinacoes), args.n_jobs)
        imprimir_pico_rss(resultado["pico_rss_bytes"], ram_livre_inicio_gb)


if __name__ == "__main__":
    main()
