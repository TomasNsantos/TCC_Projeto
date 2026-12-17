"""Testes de scripts/gerar_dataset_escala.py -- nunca geram dataset: só
expandem a grade, checam recusas e conferem o stub escalado."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import gerar_dataset_escala as g
from scripts.gerar_dataset_producao_v4 import montar_stub_geracao
from src.pipeline.config import SEEDS_PRODUCAO_V4, derivar_seeds, expandir_grade

_DIRETORIO_V4 = Path("output/dataset_producao_v4")


def _run_ids(escala: int) -> list[str]:
    grade = g.montar_grade(g.resolver_delta_t(escala, None))
    return [g.run_id_da_combinacao(c) for c in expandir_grade(grade)]


def test_dry_run_conta_270_para_x10_e_90_para_x100(capsys: pytest.CaptureFixture) -> None:
    g.main(["--escala", "10", "--dry-run"])
    assert "Total: 270 células" in capsys.readouterr().out
    g.main(["--escala", "100", "--dry-run"])
    assert "Total: 90 células" in capsys.readouterr().out


def test_dry_run_nao_cria_pasta_nem_manifesto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    g.main(["--escala", "10", "--dry-run"])
    assert list(tmp_path.iterdir()) == []


def test_x100_recusa_delta_t_diferente_de_24() -> None:
    with pytest.raises(SystemExit):
        g.main(["--escala", "100", "--delta-t", "2", "--dry-run"])
    with pytest.raises(SystemExit):
        g.resolver_delta_t(100, [24.0, 0.0])
    assert g.resolver_delta_t(100, None) == [24.0]
    assert g.resolver_delta_t(100, [24.0]) == [24.0]


def test_x10_aceita_subconjunto_de_delta_t_e_recusa_valor_fora_do_grid() -> None:
    assert g.resolver_delta_t(10, None) == [0.0, 2.0, 24.0]
    assert g.resolver_delta_t(10, [24.0]) == [24.0]
    with pytest.raises(SystemExit):
        g.resolver_delta_t(10, [5.0])


def test_seeds_sao_as_duas_primeiras_do_v4() -> None:
    assert g.SEEDS_ESCALA == [1, 2]
    assert g.SEEDS_ESCALA == SEEDS_PRODUCAO_V4[:2]


@pytest.mark.skipif(not _DIRETORIO_V4.exists(), reason="output/dataset_producao_v4 ausente")
@pytest.mark.parametrize("escala", [10, 100])
def test_run_ids_do_dry_run_estao_nos_nomes_do_v4(escala: int) -> None:
    nomes_v4 = {p.stem for p in _DIRETORIO_V4.glob("*.h5")}
    ids = _run_ids(escala)
    assert len(ids) == {10: 270, 100: 90}[escala]
    assert set(ids) <= nomes_v4


def test_escalar_stub_1_reproduz_o_stub_do_v4() -> None:
    assert g.escalar_stub(1) == montar_stub_geracao()


def test_escalar_stub_com_escala_propria_para_b() -> None:
    base, esc = montar_stub_geracao(), g.escalar_stub(1, 0.1)
    assert esc == dataclasses.replace(base, taxa_fonte_b=base.taxa_fonte_b * 0.1)
    assert g.escalar_stub(10, 10) == g.escalar_stub(10)


@pytest.mark.parametrize("escala", [10, 100])
def test_escalar_stub_multiplica_so_as_duas_taxas(escala: int) -> None:
    base, esc = montar_stub_geracao(), g.escalar_stub(escala)
    assert esc.taxa_fonte_a == base.taxa_fonte_a * escala
    assert esc.taxa_fonte_b == base.taxa_fonte_b * escala
    assert esc.volume_medio_fonte_a == base.volume_medio_fonte_a
    assert esc.tau_kendall == base.tau_kendall


def test_seeds_do_pipeline_nao_dependem_da_escala() -> None:
    """derivar_seeds não recebe o stub; a escala só entra depois, como argumento do fundo."""
    a = derivar_seeds(1, 5, "positiva")
    b = derivar_seeds(1, 5, "positiva")
    assert [s.spawn_key for par in a for s in par] == [s.spawn_key for par in b for s in par]


def test_recusa_pasta_com_arquivo_e_manifesto_existente(tmp_path: Path) -> None:
    pasta = tmp_path / "saida"
    pasta.mkdir()
    manifesto = tmp_path / "manifesto.db"
    g.verificar_pasta_livre(pasta, manifesto, retomar=False)  # vazia e sem manifesto: ok
    (pasta / "x.txt").write_text("a")
    with pytest.raises(SystemExit, match="apague a pasta"):
        g.verificar_pasta_livre(pasta, manifesto, retomar=False)
    g.verificar_pasta_livre(pasta, manifesto, retomar=True)  # retomar permite
    (pasta / "x.txt").unlink()
    manifesto.write_text("")
    with pytest.raises(SystemExit):
        g.verificar_pasta_livre(pasta, manifesto, retomar=False)


def test_retomar_recusa_metadata_divergente(tmp_path: Path) -> None:
    grade = g.montar_grade([24.0])
    meta = g.montar_metadata(100, grade, "producao", 1000)
    caminho = tmp_path / "METADATA.json"
    assert g.verificar_compatibilidade_retomada(caminho, meta) is None  # sem arquivo
    caminho.write_text(json.dumps(meta), encoding="utf-8")
    assert g.verificar_compatibilidade_retomada(caminho, meta)["escala"] == 100
    outra = g.montar_metadata(10, grade, "producao", 1000)
    with pytest.raises(SystemExit, match="escala"):
        g.verificar_compatibilidade_retomada(caminho, outra)


def test_metadata_registra_escala_taxas_status_e_referencia() -> None:
    meta = g.montar_metadata(10, g.montar_grade([24.0]), "producao", 1000)
    assert meta["escala"] == 10
    assert meta["taxas_efetivas"] == {"taxa_fonte_a": 10.0, "volume_medio_fonte_a": 1.0, "taxa_fonte_b": 10.0}
    assert meta["registro_previo"] == "c730ee8"
    assert meta["status"] == "em_andamento"
    assert {"git_commit", "git_dirty", "inicio", "fim", "tempo_total_s", "seeds", "grid"} <= set(meta)


def test_selecao_de_celulas_do_piloto_e_deterministica_e_inclui_a_primeira() -> None:
    combos = expandir_grade(g.montar_grade([24.0]))
    a = g.selecionar_celulas_piloto(combos, 4)
    assert a == g.selecionar_celulas_piloto(combos, 4)
    assert len(a) == 4 and a[0] == combos[0] and a[0]["seed"] == 1
    with pytest.raises(SystemExit):
        g.selecionar_celulas_piloto(combos, 0)
    with pytest.raises(SystemExit):
        g.selecionar_celulas_piloto(combos, len(combos) + 1)


def test_estimativa_do_grid_nao_conta_o_paralelismo_duas_vezes() -> None:
    est = g.estimar_grade_completa(t_arquivo_s=60.0, bytes_por_arquivo=1e8, n_grade=90, n_jobs=3, wall_total_s=240.0, n_piloto=4)
    assert est["tempo_estimado_s"] == 60.0 * 30
    assert est["tempo_cota_superior_s"] == 240.0 / 4 * 90
    assert est["disco_estimado_bytes"] == 1e8 * 90


def _escrever_hdf5_minimo(caminho: Path, ativado: float, fracao: float) -> None:
    md = pd.DataFrame({"classe": ["positiva"], "window_id": [0], "contrato_ativado": [ativado], "popularidade_alvo": [0.2]})
    fc = pd.DataFrame({"classe": ["positiva"], "window_id": [0], "unidade": [0], "fracao_candidato_alvo": [fracao]})
    with pd.HDFStore(caminho, "w") as s:
        s.put("metadados_janela", md, format="table")
        for t in g._TABELAS_FONTE_C:
            s.put(t, fc, format="table")


def test_checar_invariancia_detecta_divergencia_sem_ler_fonte_a_ou_b(tmp_path: Path) -> None:
    v4, novo, ruim = tmp_path / "v4.h5", tmp_path / "novo.h5", tmp_path / "ruim.h5"
    _escrever_hdf5_minimo(v4, 1.0, 0.4)
    _escrever_hdf5_minimo(novo, 1.0, 0.4)
    _escrever_hdf5_minimo(ruim, 1.0, 0.5)
    # nenhum dos arquivos tem fonte_a/fonte_b: a função não pode tentar abri-las
    assert g.checar_invariancia(novo, v4) == (1, 0)
    assert g.checar_invariancia(ruim, v4) == (1, 1)
