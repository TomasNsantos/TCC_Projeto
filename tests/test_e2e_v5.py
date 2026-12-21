"""As três etapas da v5 em sequência, pelas linhas de comando: geração, features e
avaliação. Só confere arquivos e o papel da execução; nenhuma métrica é lida."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.avaliar_v5 as avaliacao
import scripts.features_agregadas_grid_completo as features
import scripts.gerar_dataset_v5 as geracao
from src.pipeline.config import GradeFatorial

_CENARIO = ["--versao-sementes", "v5", "--modo-fonte-b", "leitura_unica", "--escala", "1"]


@pytest.fixture
def ambiente_mini(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pasta temporária, 10 células de 20 janelas por classe e Git simulado na
    geração. A avaliação continua comparando com a grade real."""
    grade = GradeFatorial(g=["pool"], pi=[0.0, 0.5, 0.75, 0.9, 0.95], delta_t=[24.0], recompensa=[0.5], rho=[0.5],
                          beta=[1], seeds=[1, 2])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(geracao, "montar_grade_v5", lambda: grade)
    monkeypatch.setattr(geracao, "N_JANELAS_POR_CLASSE_PADRAO", 20)
    monkeypatch.setattr(geracao, "verificar_registro_commitado", lambda: None)
    monkeypatch.setattr(geracao, "_git_commit_atual", lambda: "abc")
    monkeypatch.setattr(geracao, "_git_dirty", lambda: False)
    return tmp_path / "output"


def test_producao_features_e_avaliacao_se_encadeiam(ambiente_mini: Path) -> None:
    geracao.main([*_CENARIO, "--producao", "--n-jobs", "2"])
    assert len(list((ambiente_mini / "dataset_producao_v5_leitura_unica_A1_B1").glob("*.h5"))) == 10

    features.main(Path("output/dataset_producao_v5_leitura_unica_A1_B1"))
    pasta = ambiente_mini / "features_agregadas_v5_leitura_unica_A1_B1"
    assert {"features.parquet", "metadados.parquet", "METADATA_dataset.json", "parametros_referencia.json"} <= {
        p.name for p in pasta.iterdir()}

    avaliacao.main(["--diretorio-entrada", str(pasta), "--n-bootstrap", "20"])
    saida = ambiente_mini / "avaliacao_v5_leitura_unica_A1_B1_ref_boa_delta_teto_ic_98.75"
    assert {p.name for p in saida.iterdir()} == {
        "principal.csv", "regra_por_escala.csv", "secundarias.csv", "ponto_de_operacao.csv",
        "dispersao_por_semente.csv", "portao.csv", "parametros.json"}
    registro = json.loads((saida / "parametros.json").read_text(encoding="utf-8"))
    assert registro["papel"] == "descritivo" and "grade incompleta" in registro["motivos_descritivo"]
    assert registro["cenario"]["modo"] == "producao" and registro["cenario"]["status"] == "concluido"


def test_piloto_chega_as_features_mas_nao_a_avaliacao(ambiente_mini: Path) -> None:
    diretorio = geracao.rodar_piloto(1, "v5", "leitura_unica", 2, n_janelas=20)
    features.main(diretorio)
    pasta = next(p for p in ambiente_mini.iterdir() if (p / "features.parquet").exists())
    with pytest.raises(SystemExit, match="piloto"):
        avaliacao.main(["--diretorio-entrada", str(pasta), "--n-bootstrap", "20"])
    assert not list(ambiente_mini.glob("avaliacao_*"))
