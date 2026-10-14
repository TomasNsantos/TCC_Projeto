"""Testes de scripts/gerar_dataset_producao_v4.py -- escala mínima, nunca
roda as 675 combinações do grid de produção (só o grid de 675 é
expandido/contado, nunca gerado de fato)."""

from __future__ import annotations

import json

import pytest

from scripts.gerar_dataset_producao_v4 import (
    calcular_projecao_piloto,
    montar_grade_piloto,
    montar_grade_producao,
    montar_metadata,
    montar_populacionais,
    rodar_grade,
    validar_piloto,
    verificar_compatibilidade_retomada,
    verificar_diretorio_nao_sobrescreve,
)
from src.pipeline.config import SEEDS_PRODUCAO_V4, expandir_grade


def test_calcular_projecao_piloto_usa_numeros_reais_medidos() -> None:
    """Valores reais medidos no piloto (8 combinações, n_jobs=3,
    245,2s de parede total) -- confirma a correção da fórmula: a cota
    superior NÃO divide por n_jobs de novo (duracao_total_s/n_combinacoes
    já é tempo de parede sob paralelismo), só a cota inferior normaliza
    por "rodadas" de workers (ceil(8/3)=3)."""
    cota_superior_s, cota_inferior_s = calcular_projecao_piloto(
        duracao_total_s=245.2, n_combinacoes=8, n_jobs=3
    )

    assert cota_superior_s / 3600 == pytest.approx(5.75, abs=0.01)
    assert cota_inferior_s / 3600 == pytest.approx(5.10, abs=0.01)
    assert cota_inferior_s < cota_superior_s  # cota inferior sempre <= superior


def test_grade_producao_expande_para_675_combinacoes_com_seeds_v4() -> None:
    grade = montar_grade_producao()

    combinacoes = expandir_grade(grade)

    assert len(combinacoes) == 675
    assert set(grade.seeds) == set(SEEDS_PRODUCAO_V4)


def test_grade_piloto_expande_para_8_combinacoes_inclui_pi_zero() -> None:
    grade = montar_grade_piloto()

    combinacoes = expandir_grade(grade)

    assert len(combinacoes) == 8
    assert 0.0 in grade.pi
    assert 0.5 in grade.recompensa  # garante positiva_inativa presente


def test_rodar_piloto_de_fato_com_gerador_real_flag_b_ativa(tmp_path) -> None:
    """Roda o grid do piloto de verdade (n_janelas pequeno, não 1000) com
    o gerador real -- confirma HDF5 gerado, abre, e que a flag (b) está
    de fato conectada (positiva_inativa com Fonte A/B não-vazias)."""
    grade = montar_grade_piloto()
    diretorio = tmp_path / "piloto"

    resultado = rodar_grade(
        grade,
        diretorio,
        str(tmp_path / "manifesto.db"),
        tmp_path / "mlflow.db",
        n_jobs=2,
        n_janelas_por_classe=20,
    )

    assert resultado["duracao_total_s"] > 0
    assert (diretorio / "METADATA.json").exists()
    arquivos = sorted(diretorio.glob("*.h5"))
    assert len(arquivos) == 8

    validar_piloto(diretorio, n_janelas_por_classe=20)


def test_verificar_diretorio_nao_sobrescreve_recusa_sem_retomar(tmp_path) -> None:
    diretorio = tmp_path / "existente"
    diretorio.mkdir()
    (diretorio / "beta-1_delta_t-0.0000_g-pool_pi-0.0000_recompensa-0.5000_rho-0.5000_seed-1.h5").touch()

    with pytest.raises(SystemExit):
        verificar_diretorio_nao_sobrescreve(diretorio, retomar=False)


def test_verificar_diretorio_nao_sobrescreve_permite_com_retomar(tmp_path) -> None:
    diretorio = tmp_path / "existente"
    diretorio.mkdir()
    (diretorio / "beta-1_delta_t-0.0000_g-pool_pi-0.0000_recompensa-0.5000_rho-0.5000_seed-1.h5").touch()

    verificar_diretorio_nao_sobrescreve(diretorio, retomar=True)  # não levanta


def test_verificar_compatibilidade_retomada_aceita_metadata_identico(tmp_path) -> None:
    diretorio = tmp_path / "existente"
    diretorio.mkdir()
    grade = montar_grade_piloto()
    populacionais = montar_populacionais()
    metadata = montar_metadata(populacionais, grade)
    (diretorio / "METADATA.json").write_text(json.dumps(metadata), encoding="utf-8")

    verificar_compatibilidade_retomada(diretorio, metadata)  # não levanta


def test_verificar_compatibilidade_retomada_recusa_alpha_divergente(tmp_path) -> None:
    diretorio = tmp_path / "existente"
    diretorio.mkdir()
    grade = montar_grade_piloto()
    populacionais = montar_populacionais()
    metadata_existente = montar_metadata(populacionais, grade)
    (diretorio / "METADATA.json").write_text(json.dumps(metadata_existente), encoding="utf-8")

    metadata_nova = dict(metadata_existente)
    metadata_nova["alpha_popularidade"] = 2.0  # diverge do existente (1.0)

    with pytest.raises(SystemExit, match="alpha_popularidade"):
        verificar_compatibilidade_retomada(diretorio, metadata_nova)


def test_verificar_compatibilidade_retomada_recusa_seeds_divergente(tmp_path) -> None:
    diretorio = tmp_path / "existente"
    diretorio.mkdir()
    grade = montar_grade_piloto()
    populacionais = montar_populacionais()
    metadata_existente = montar_metadata(populacionais, grade)
    (diretorio / "METADATA.json").write_text(json.dumps(metadata_existente), encoding="utf-8")

    metadata_nova = dict(metadata_existente)
    metadata_nova["seeds"] = [1, 2, 3]  # diverge do existente ([1])

    with pytest.raises(SystemExit, match="seeds"):
        verificar_compatibilidade_retomada(diretorio, metadata_nova)


def test_verificar_compatibilidade_retomada_ignora_git_dirty_divergente(tmp_path) -> None:
    """git_dirty não entra na comparação de igualdade -- divergir sozinho
    não deve recusar a retomada (é informativo, não um parâmetro de
    reprodutibilidade determinística do conteúdo gerado)."""
    diretorio = tmp_path / "existente"
    diretorio.mkdir()
    grade = montar_grade_piloto()
    populacionais = montar_populacionais()
    metadata_existente = montar_metadata(populacionais, grade)
    (diretorio / "METADATA.json").write_text(json.dumps(metadata_existente), encoding="utf-8")

    metadata_nova = dict(metadata_existente)
    metadata_nova["git_dirty"] = not metadata_existente["git_dirty"]
    metadata_nova["data_inicio"] = "2099-01-01T00:00:00+00:00"

    verificar_compatibilidade_retomada(diretorio, metadata_nova)  # não levanta


def test_verificar_compatibilidade_retomada_sem_metadata_existente_nao_op(tmp_path) -> None:
    """Diretório sem METADATA.json (ex. recém-criado, nenhum sucesso
    ainda) -- nada para comparar, não levanta."""
    diretorio = tmp_path / "vazio"
    diretorio.mkdir()
    grade = montar_grade_piloto()
    populacionais = montar_populacionais()
    metadata_nova = montar_metadata(populacionais, grade)

    verificar_compatibilidade_retomada(diretorio, metadata_nova)  # não levanta
