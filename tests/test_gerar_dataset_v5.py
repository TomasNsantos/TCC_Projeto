"""Testes de scripts/gerar_dataset_v5.py. O piloto roda só em tmp_path, com poucas janelas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gerar_dataset_v5 as g
from scripts.gerar_dataset_producao_v4 import montar_stub_geracao

_OBRIGATORIOS = ("--versao-sementes", "v5", "--modo-fonte-b", "leitura_unica")


def test_recusa_rodar_sem_versao_sementes(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as erro:
        g.main(["--modo-fonte-b", "leitura_unica", "--escala", "1", "--dry-run"])
    assert erro.value.code != 0
    assert "--versao-sementes" in capsys.readouterr().err


def test_recusa_rodar_sem_modo_fonte_b(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as erro:
        g.main(["--versao-sementes", "v5", "--escala", "1", "--dry-run"])
    assert erro.value.code != 0
    assert "--modo-fonte-b" in capsys.readouterr().err


@pytest.mark.parametrize("delta_t", ["0", "2"])
def test_recusa_delta_t_diferente_de_24(delta_t: str) -> None:
    with pytest.raises(SystemExit, match="mudança explícita"):
        g.main([*_OBRIGATORIOS, "--escala", "1", "--delta-t", delta_t, "--dry-run"])


def test_recusa_rodar_sem_modo() -> None:
    """Não existe geração completa: sem --dry-run nem --piloto, recusa."""
    with pytest.raises(SystemExit):
        g.main([*_OBRIGATORIOS, "--escala", "1"])


@pytest.mark.parametrize("escala", ["1", "10", "100"])
def test_dry_run_conta_450_e_nao_cria_nada(
    escala: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    g.main([*_OBRIGATORIOS, "--escala", escala, "--delta-t", "24", "--dry-run"])
    assert "Total: 450 células" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("versao", ["v4", "v5"])
def test_piloto_grava_a_versao_no_metadata(tmp_path: Path, versao: str) -> None:
    diretorio = g.rodar_piloto(1, versao, "por_desembolso", 2, n_janelas=2, raiz=tmp_path)
    metadata = json.loads((diretorio / "METADATA.json").read_text(encoding="utf-8"))
    assert metadata["versao_sementes"] == versao
    assert metadata["escala"] == 1
    assert sorted(metadata["combinacoes"]) == sorted(p.stem for p in diretorio.glob("*.h5"))
    with pytest.raises(SystemExit):  # não sobrescreve
        g.rodar_piloto(1, versao, "por_desembolso", 2, n_janelas=2, raiz=tmp_path)


@pytest.mark.parametrize(
    ("modo", "escala", "escala_b", "pasta"),
    [
        ("leitura_unica", 1, None, "piloto_v5_leitura_unica_A1_B1"),
        ("leitura_unica", 10, None, "piloto_v5_leitura_unica_A10_B10"),
        ("por_desembolso", 1, None, "piloto_v5_por_desembolso_A1_B1"),
        ("leitura_unica", 1, 0.1, "piloto_v5_leitura_unica_A1_B0.1"),
    ],
)
def test_cada_cenario_tem_pasta_e_metadata_proprios(
    tmp_path: Path, modo: str, escala: int, escala_b: float | None, pasta: str
) -> None:
    diretorio = g.rodar_piloto(escala, "v5", modo, 1, escala_fundo_b=escala_b, n_janelas=2, raiz=tmp_path)
    assert diretorio == tmp_path / pasta
    metadata = json.loads((diretorio / "METADATA.json").read_text(encoding="utf-8"))
    efetiva = escala if escala_b is None else escala_b
    assert (metadata["modo_fonte_b"], metadata["escala"], metadata["escala_fundo_b"]) == (modo, escala, efetiva)
    base = montar_stub_geracao()
    taxas = metadata["parametros_geracao"]
    assert taxas["taxa_fonte_a"] == pytest.approx(base.taxa_fonte_a * escala)
    assert taxas["taxa_fonte_b"] == pytest.approx(base.taxa_fonte_b * efetiva)


def test_dry_run_do_oraculo_esparso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.chdir(tmp_path)
    g.main([*_OBRIGATORIOS, "--escala", "1", "--escala-fundo-b", "0.1", "--dry-run"])
    saida = capsys.readouterr().out
    assert "Total: 450 células" in saida and "piloto_v5_leitura_unica_A1_B0.1" in saida
    assert list(tmp_path.iterdir()) == []


def test_main_repassa_modo_e_escala_ao_piloto(monkeypatch: pytest.MonkeyPatch) -> None:
    chamadas = []
    monkeypatch.setattr(g, "rodar_piloto", lambda *args: chamadas.append(args))
    g.main([*_OBRIGATORIOS, "--escala", "1", "--escala-fundo-b", "0.1", "--piloto", "3"])
    assert chamadas == [(1, "v5", "leitura_unica", 3, 0.1)]
