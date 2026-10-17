"""Testes em escala mínima para os scripts parametrizados com
`--diretorio-entrada` (features/M1/M2/ablação) e para o script novo de
validação de integridade (`validar_integridade_dataset.py`).

Fixture compartilhada: gera um dataset REAL pequeno (2 combinações, via
`gerar_dataset_producao_v4.rodar_grade`, mesmo gerador real usado em
`tests/test_gerar_dataset_producao_v4.py`) em `tmp_path`, não um mock de
schema -- confirma que os scripts rodam ponta a ponta sobre dados reais,
mesmo que pequenos.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import scripts.ablacao_c4_sem_fonte_c as ablacao_c4
import scripts.features_agregadas_grid_completo as features_script
import scripts.m1_cusum_grid_completo as m1_script
import scripts.rodar_m2_grid_completo as m2_script
import scripts.validar_integridade_dataset as validar_script
from scripts.gerar_dataset_producao_v4 import rodar_grade
from src.pipeline.config import GradeFatorial

_N_JANELAS_TESTE = 20


@pytest.fixture
def dataset_pequeno(tmp_path) -> Path:
    """2 combinações reais (pi x delta_t), seed=1, n_janelas pequeno --
    gerado uma vez por teste que usa esta fixture."""
    grade = GradeFatorial(
        g=["pool"], pi=[0.0, 0.5], delta_t=[0.0], recompensa=[1.0], rho=[0.5], beta=[1], seeds=[1]
    )
    diretorio = tmp_path / "dataset"
    rodar_grade(
        grade,
        diretorio,
        str(tmp_path / "manifesto.db"),
        tmp_path / "mlflow.db",
        n_jobs=1,
        n_janelas_por_classe=_N_JANELAS_TESTE,
    )
    return diretorio


# ---------------------------------------------------------------------------
# validar_integridade_dataset.py
# ---------------------------------------------------------------------------


def test_validar_integridade_com_grid_compativel(tmp_path, dataset_pequeno, monkeypatch) -> None:
    """Monkeypatch montar_grade_producao para o grid pequeno da fixture
    (o grid de produção real tem 675 combinações, não 2 -- o script de
    integridade precisa de um grid teórico que bata com o dataset sendo
    validado)."""

    def _grade_pequena():
        return GradeFatorial(g=["pool"], pi=[0.0, 0.5], delta_t=[0.0], recompensa=[1.0], rho=[0.5], beta=[1], seeds=[1])

    monkeypatch.setattr(validar_script, "montar_grade_producao", _grade_pequena)

    resultado = validar_script.validar(dataset_pequeno, str(tmp_path / "manifesto.db"), n_janelas_por_classe=_N_JANELAS_TESTE)

    cd = resultado["contagem_e_duplicatas"]
    assert cd["n_encontrado"] == 2
    assert cd["n_esperado"] == 2
    assert not cd["faltantes"]
    assert not cd["duplicadas"]
    assert not resultado["erros_schema"]
    assert resultado["manifesto_info"]["ok"]


def test_validar_integridade_detecta_arquivo_faltante(tmp_path, dataset_pequeno, monkeypatch) -> None:
    """Grid teórico maior que o dataset real -- deve reportar faltante,
    não falhar silenciosamente."""

    def _grade_maior():
        return GradeFatorial(
            g=["pool"], pi=[0.0, 0.5, 0.75], delta_t=[0.0], recompensa=[1.0], rho=[0.5], beta=[1], seeds=[1]
        )

    monkeypatch.setattr(validar_script, "montar_grade_producao", _grade_maior)

    resultado = validar_script.validar(dataset_pequeno, str(tmp_path / "manifesto.db"), n_janelas_por_classe=_N_JANELAS_TESTE)

    cd = resultado["contagem_e_duplicatas"]
    assert cd["n_encontrado"] == 2
    assert cd["n_esperado"] == 3
    assert len(cd["faltantes"]) == 1


def test_validar_integridade_main_levanta_systemexit_se_grid_nao_bate(tmp_path, dataset_pequeno, monkeypatch) -> None:
    def _grade_maior():
        return GradeFatorial(
            g=["pool"], pi=[0.0, 0.5, 0.75], delta_t=[0.0], recompensa=[1.0], rho=[0.5], beta=[1], seeds=[1]
        )

    monkeypatch.setattr(validar_script, "montar_grade_producao", _grade_maior)
    monkeypatch.setattr(validar_script, "DIRETORIO_SAIDA", tmp_path / "saida_validacao")

    with pytest.raises(SystemExit):
        validar_script.main(["--diretorio", str(dataset_pequeno), "--manifesto", str(tmp_path / "manifesto.db")])


def test_validar_integridade_diretorio_inexistente_nao_quebra_com_stacktrace_cru(tmp_path, monkeypatch) -> None:
    """Diretório inexistente -- glob() sobre um Path inexistente
    simplesmente não encontra nada (não levanta), então a validação
    reporta 0 arquivos encontrados e falha com SystemExit explícito, não
    uma exceção não tratada."""

    def _grade_pequena():
        return GradeFatorial(g=["pool"], pi=[0.0], delta_t=[0.0], recompensa=[1.0], rho=[0.5], beta=[1], seeds=[1])

    monkeypatch.setattr(validar_script, "montar_grade_producao", _grade_pequena)
    monkeypatch.setattr(validar_script, "DIRETORIO_SAIDA", tmp_path / "saida_validacao")

    caminho_manifesto = tmp_path / "manifesto_vazio.db"
    conexao = sqlite3.connect(str(caminho_manifesto))
    conexao.execute(
        "CREATE TABLE run_id (run_id TEXT PRIMARY KEY, params_json TEXT, seed INTEGER, status TEXT, "
        "n_janelas_ok INTEGER, n_janelas_falha INTEGER, n_contrato_nao_ativado INTEGER, "
        "caminho_output TEXT, timestamp TEXT, erro TEXT)"
    )
    conexao.commit()
    conexao.close()

    with pytest.raises(SystemExit):
        validar_script.main(
            ["--diretorio", str(tmp_path / "nao_existe"), "--manifesto", str(caminho_manifesto)]
        )


# ---------------------------------------------------------------------------
# features_agregadas_grid_completo.py
# ---------------------------------------------------------------------------


def test_features_agregadas_diretorio_saida_derivado_do_nome():
    assert features_script._diretorio_saida_para(Path("output/dataset_producao_v4")) == Path(
        "output/features_agregadas_v4"
    )
    assert features_script._diretorio_saida_para(Path("output/dataset_producao_v3")) == Path(
        "output/features_agregadas_v3"
    )


def test_features_agregadas_roda_sobre_dataset_pequeno(tmp_path, dataset_pequeno, monkeypatch) -> None:
    diretorio_saida = tmp_path / "features_saida"
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: diretorio_saida)

    features_script.main(dataset_pequeno)

    assert (diretorio_saida / "features.parquet").exists()
    assert (diretorio_saida / "metadados.parquet").exists()
    features = pd.read_parquet(diretorio_saida / "features.parquet")
    assert len(features) == 2 * 2 * _N_JANELAS_TESTE  # 2 combinações x 2 classes x n_janelas


def test_features_agregadas_diretorio_vazio_levanta_systemexit(tmp_path, monkeypatch) -> None:
    diretorio_vazio = tmp_path / "vazio"
    diretorio_vazio.mkdir()
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: tmp_path / "saida_nunca_criada")

    with pytest.raises(SystemExit):
        features_script.main(diretorio_vazio)


def test_features_agregadas_recusa_sobrescrever_sem_flag(tmp_path, monkeypatch) -> None:
    """Prova que a recusa acontece ANTES de qualquer processamento:
    diretorio_entrada aponta para um caminho que NÃO existe (nenhum .h5
    para ler) -- se a checagem de sobrescrita estivesse no fim (depois
    do glob/processamento), o script falharia antes com um erro de
    "nenhum arquivo encontrado", não com a recusa de sobrescrita. Como
    a recusa deve vir primeiro, o SystemExit de sobrescrita aparece
    mesmo com diretorio_entrada inexistente."""
    diretorio_saida = tmp_path / "features_saida"
    diretorio_saida.mkdir(parents=True)
    (diretorio_saida / "features.parquet").write_text("fake", encoding="utf-8")
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: diretorio_saida)

    with pytest.raises(SystemExit, match="features.parquet"):
        features_script.main(tmp_path / "diretorio_entrada_que_nao_existe", sobrescrever=False)


def test_features_agregadas_sobrescreve_com_flag(tmp_path, dataset_pequeno, monkeypatch) -> None:
    diretorio_saida = tmp_path / "features_saida"
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: diretorio_saida)

    features_script.main(dataset_pequeno)  # primeira execução, cria o parquet
    features_script.main(dataset_pequeno, sobrescrever=True)  # segunda, sobrescreve sem erro

    assert (diretorio_saida / "features.parquet").exists()


# ---------------------------------------------------------------------------
# m1_cusum_grid_completo.py
# ---------------------------------------------------------------------------


def test_m1_cusum_roda_sobre_dataset_pequeno(dataset_pequeno, capsys) -> None:
    m1_script.main(dataset_pequeno)

    saida = capsys.readouterr().out
    assert "TEMPO TOTAL" in saida
    assert "MÉTRICAS M1" in saida


def test_m1_cusum_diretorio_vazio_levanta_systemexit(tmp_path) -> None:
    diretorio_vazio = tmp_path / "vazio"
    diretorio_vazio.mkdir()

    with pytest.raises(SystemExit):
        m1_script.main(diretorio_vazio)


# ---------------------------------------------------------------------------
# rodar_m2_grid_completo.py / ablacao_c4_sem_fonte_c.py
# ---------------------------------------------------------------------------


@pytest.fixture
def diretorio_features_pequeno(tmp_path, dataset_pequeno, monkeypatch) -> Path:
    diretorio_saida = tmp_path / "features_saida"
    monkeypatch.setattr(features_script, "_diretorio_saida_para", lambda _: diretorio_saida)
    features_script.main(dataset_pequeno)
    return diretorio_saida


def test_m2_grid_completo_roda_sobre_features_pequenas(diretorio_features_pequeno, capsys) -> None:
    m2_script.main(diretorio_features_pequeno)

    saida = capsys.readouterr().out
    assert "TREINO REAL" in saida


def test_ablacao_c4_roda_sobre_features_pequenas(diretorio_features_pequeno, capsys) -> None:
    ablacao_c4.main(diretorio_features_pequeno)

    saida = capsys.readouterr().out
    assert "TREINO REAL -- C4" in saida
