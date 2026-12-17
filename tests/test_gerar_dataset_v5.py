"""Testes de scripts/gerar_dataset_v5.py. O piloto roda só em tmp_path, com poucas janelas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gerar_dataset_v5 as g


def test_recusa_rodar_sem_versao_sementes(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as erro:
        g.main(["--escala", "1", "--dry-run"])
    assert erro.value.code != 0
    assert "--versao-sementes" in capsys.readouterr().err


@pytest.mark.parametrize("delta_t", ["0", "2"])
def test_recusa_delta_t_diferente_de_24(delta_t: str) -> None:
    with pytest.raises(SystemExit, match="mudança explícita"):
        g.main(["--versao-sementes", "v5", "--escala", "1", "--delta-t", delta_t, "--dry-run"])


def test_recusa_rodar_sem_modo() -> None:
    """Não existe geração completa: sem --dry-run nem --piloto, recusa."""
    with pytest.raises(SystemExit):
        g.main(["--versao-sementes", "v5", "--escala", "1"])


@pytest.mark.parametrize("escala", ["1", "10", "100"])
def test_dry_run_conta_450_e_nao_cria_nada(
    escala: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    g.main(["--versao-sementes", "v5", "--escala", escala, "--delta-t", "24", "--dry-run"])
    assert "Total: 450 células" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("versao", ["v4", "v5"])
def test_piloto_grava_a_versao_no_metadata(tmp_path: Path, versao: str) -> None:
    diretorio = g.rodar_piloto(1, versao, 2, n_janelas=2, raiz=tmp_path)
    metadata = json.loads((diretorio / "METADATA.json").read_text(encoding="utf-8"))
    assert metadata["versao_sementes"] == versao
    assert metadata["escala"] == 1
    assert sorted(metadata["combinacoes"]) == sorted(p.stem for p in diretorio.glob("*.h5"))
    with pytest.raises(SystemExit):  # não sobrescreve
        g.rodar_piloto(1, versao, 2, n_janelas=2, raiz=tmp_path)
