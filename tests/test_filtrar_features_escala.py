"""Testes de scripts/filtrar_features_escala.py com dados sintéticos em
tmp_path -- nunca tocam em output/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import filtrar_features_escala as f

_SEEDS = [1, 2, 3]
_DELTA_T = [0.0, 2.0, 24.0]
_N_JANELAS = 10


def _tabelas() -> tuple[pd.DataFrame, pd.DataFrame]:
    linhas = [
        (seed, dt, classe, wid)
        for seed in _SEEDS for dt in _DELTA_T for classe in ("negativa", "positiva") for wid in range(_N_JANELAS)
    ]
    md = pd.DataFrame(linhas, columns=["seed", "delta_t", "classe", "window_id"])
    md["split"] = np.where(md["window_id"] < 7, "train", np.where(md["window_id"] < 8, "val", "test"))
    md["pi"] = 0.5
    md["grupo"] = md["classe"]
    ft = pd.DataFrame({
        "classe": md["classe"], "window_id": md["window_id"],
        "fonte_a_n_eventos_total": np.arange(len(md), dtype="float64"),
        "fonte_a_vazia": (np.arange(len(md)) % 2 == 0),
    })
    return ft, md


def _escrever_origem(raiz: Path, nome: str = "features_agregadas_v4") -> Path:
    pasta = raiz / nome
    pasta.mkdir(parents=True)
    ft, md = _tabelas()
    ft.to_parquet(pasta / "features.parquet", index=False)
    md.to_parquet(pasta / "metadados.parquet", index=False)
    return pasta


def _hash_pasta(pasta: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pasta.iterdir())}


def _ler(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(pasta / "features.parquet"), pd.read_parquet(pasta / "metadados.parquet")


def test_filtro_por_seed_e_delta_t(tmp_path: Path) -> None:
    _escrever_origem(tmp_path)
    f.main(["--alvo", "escala1_dt24", "--raiz", str(tmp_path)])
    ft, md = _ler(tmp_path / "features_agregadas_v4_escala1_dt24")
    assert set(md["seed"]) == {1, 2}
    assert set(md["delta_t"]) == {24.0}
    assert len(md) == len(ft) == 2 * 1 * 2 * _N_JANELAS


def test_escala1_mantem_todos_os_delta_t_e_so_seeds_1_e_2(tmp_path: Path) -> None:
    _escrever_origem(tmp_path)
    f.main(["--alvo", "escala1", "--raiz", str(tmp_path)])
    ft, md = _ler(tmp_path / "features_agregadas_v4_escala1")
    assert set(md["seed"]) == {1, 2}
    assert set(md["delta_t"]) == set(_DELTA_T)
    assert len(md) == 2 * 3 * 2 * _N_JANELAS


def test_escala10_dt24_le_da_pasta_escala10(tmp_path: Path) -> None:
    _escrever_origem(tmp_path, "features_agregadas_v4_escala10")
    f.main(["--alvo", "escala10_dt24", "--raiz", str(tmp_path)])
    _, md = _ler(tmp_path / "features_agregadas_v4_escala10_dt24")
    assert set(md["delta_t"]) == {24.0} and set(md["seed"]) == {1, 2}


def test_split_colunas_e_dtypes_preservados_e_alinhamento_mantido(tmp_path: Path) -> None:
    origem = _escrever_origem(tmp_path)
    ft0, md0 = _ler(origem)
    f.main(["--alvo", "escala1_dt24", "--raiz", str(tmp_path)])
    ft, md = _ler(tmp_path / "features_agregadas_v4_escala1_dt24")
    assert list(ft.columns) == list(ft0.columns) and list(md.columns) == list(md0.columns)
    assert (ft.dtypes == ft0.dtypes).all() and (md.dtypes == md0.dtypes).all()
    esperado = md0[md0["seed"].isin([1, 2]) & (md0["delta_t"] == 24.0)].reset_index(drop=True)
    pd.testing.assert_series_equal(md["split"], esperado["split"])  # sem re-sorteio
    assert (ft["classe"].to_numpy() == md["classe"].to_numpy()).all()
    assert (ft["window_id"].to_numpy() == md["window_id"].to_numpy()).all()
    esperado_ft = ft0[md0["seed"].isin([1, 2]).to_numpy() & (md0["delta_t"] == 24.0).to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(ft, esperado_ft)


def test_filtro_json_resume_origem_filtro_e_contagens(tmp_path: Path) -> None:
    _escrever_origem(tmp_path)
    f.main(["--alvo", "escala1", "--raiz", str(tmp_path)])
    resumo = json.loads((tmp_path / "features_agregadas_v4_escala1" / "FILTRO.json").read_text(encoding="utf-8"))
    assert resumo["filtro"] == {"seeds": [1, 2], "delta_t": None}
    assert resumo["linhas_origem"] == 3 * 3 * 2 * _N_JANELAS and resumo["linhas_destino"] == 2 * 3 * 2 * _N_JANELAS


def test_recusa_destino_existente_sem_alterar_nada(tmp_path: Path) -> None:
    _escrever_origem(tmp_path)
    destino = tmp_path / "features_agregadas_v4_escala1"
    destino.mkdir()
    (destino / "marca.txt").write_text("não mexer")
    antes = _hash_pasta(destino)
    with pytest.raises(SystemExit, match="já existe"):
        f.main(["--alvo", "escala1", "--raiz", str(tmp_path)])
    assert _hash_pasta(destino) == antes
    assert not list(tmp_path.glob(".tmp_*"))


def test_recusa_origem_ausente(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="origem"):
        f.main(["--alvo", "escala10_dt24", "--raiz", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_valida_todos_os_alvos_antes_de_gravar_qualquer_um(tmp_path: Path) -> None:
    _escrever_origem(tmp_path)  # só a do v4; a de escala10 não existe
    with pytest.raises(SystemExit):
        f.main(["--alvo", "escala1", "escala10_dt24", "--raiz", str(tmp_path)])
    assert not (tmp_path / "features_agregadas_v4_escala1").exists()


def test_origem_fica_intocada(tmp_path: Path) -> None:
    origem = _escrever_origem(tmp_path)
    antes = _hash_pasta(origem)
    f.main(["--alvo", "escala1", "escala1_dt24", "--raiz", str(tmp_path)])
    assert _hash_pasta(origem) == antes


def test_temporaria_nao_casa_com_regex_da_ablacao_e_some_no_sucesso(tmp_path: Path) -> None:
    import re
    assert re.search(r"features_agregadas_(.+)$", f"{f._PREFIXO_TEMPORARIA}escala1") is None
    _escrever_origem(tmp_path)
    f.main(["--alvo", "escala1", "--raiz", str(tmp_path)])
    assert not list(tmp_path.glob(".tmp_*"))


def test_excecao_na_gravacao_remove_temporaria_e_nao_cria_destino(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _escrever_origem(tmp_path)

    def falha(self, *a, **k):  # noqa: ANN001
        raise OSError("disco cheio simulado")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", falha)
    with pytest.raises(OSError, match="disco cheio"):
        f.main(["--alvo", "escala1", "--raiz", str(tmp_path)])
    assert not list(tmp_path.glob(".tmp_*"))
    assert not (tmp_path / "features_agregadas_v4_escala1").exists()


def test_temporaria_remanescente_de_execucao_anterior_e_limpa(tmp_path: Path) -> None:
    _escrever_origem(tmp_path)
    resto = tmp_path / ".tmp_filtro_escala1"
    resto.mkdir()
    (resto / "lixo.parquet").write_text("x")
    f.main(["--alvo", "escala1", "--raiz", str(tmp_path)])
    assert not resto.exists()
    assert (tmp_path / "features_agregadas_v4_escala1" / "features.parquet").exists()


def test_filtro_que_nao_deixa_linhas_e_erro(tmp_path: Path) -> None:
    ft, md = _tabelas()
    with pytest.raises(SystemExit, match="nenhuma linha"):
        f.filtrar(ft, md, [99], None)


def test_seeds_sao_as_duas_primeiras_do_v4() -> None:
    assert f.SEEDS_ESCALA == [1, 2]
