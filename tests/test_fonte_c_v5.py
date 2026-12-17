"""Fonte C sem depender do candidato-alvo (docs/desenho_v5.md, §1)."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.pipeline.storage as storage
from scripts.gerar_dataset_escala import escalar_stub
from scripts.gerar_dataset_producao_v4 import montar_populacionais
from src.generator.layer1_abm import ElectionModel
from src.generator.normal_mode import gerar_cenario_normal
from src.pipeline.config import K_RESULTADO_ALVO
from src.pipeline.features_agregadas import (
    PREFIXO_FONTE_C_ANTIGA,
    ROTULO_REFERENCIA,
    SIGMA_REF_BOA,
    SIGMA_REF_RUIM,
    atributos_fonte_c,
    kappa_de_sigma,
    montar_vetor_features_agregadas,
    seed_sequence_de_repr,
    semente_da_referencia,
    sortear_referencia,
)
from src.pipeline.geracao import gerar_par_de_classes_real
from src.pipeline.loader import carregar_arquivo

_N = 20
_N_CANDIDATOS = 5
_CHAVE = ["classe", "window_id"]
_COLUNAS_P = [f"popularidade_candidato_{i}" for i in range(_N_CANDIDATOS)]
_NOVAS = [f"fonte_c_{a}_ref_{q}" for q in ("boa", "ruim") for a in ("max_desvio", "variacao_total")]
_ANTIGAS = [f"fonte_c_antiga_{a}" for a in ("media", "min", "max", "std", "n_unidades")]
_TABELAS_V4 = {"fonte_a", "fonte_b", "fonte_c_secao", "fonte_c_municipio", "fonte_c_estado", "metadados_janela"}


def _gerar(diretorio: Path, versao: str = "v5", escala: float = 1, n: int = _N, **params) -> Path:
    celula = {"g": "pool", "pi": 0.0, "delta_t": 24.0, "recompensa": 0.5, "rho": 0.5, "beta": 1} | params
    resultado = gerar_par_de_classes_real(
        celula, seed=1, n_janelas=n, populacionais=dataclasses.replace(montar_populacionais(), versao_sementes=versao),
        stub_geracao=escalar_stub(escala), diretorio_output=diretorio,
    )
    assert resultado["n_janelas_falha"] == 0
    return Path(resultado["caminho_output"])


def _referencias(caminho: Path, sigma: float) -> np.ndarray:
    md = pd.read_hdf(caminho, "metadados_janela")
    return np.array(
        [sortear_referencia(seed_sequence_de_repr(s), p, sigma) for s, p in zip(md["seed_modelo"], md[_COLUNAS_P].to_numpy())]
    )


@pytest.fixture(scope="module")
def arquivo_v5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Célula com r = 0,5: tem positivas ativas e inativas."""
    return _gerar(tmp_path_factory.mktemp("v5"))


# --- (a) contagem de votos -------------------------------------------------


def test_votos_por_secao_somam_os_agentes_da_secao() -> None:
    modelo = ElectionModel(n_agentes=200, n_secoes=7, n_candidatos=4, candidato_alvo=2, recompensa=1.0, seed=3)
    modelo.run()
    estado_rng = modelo.rng.bit_generator.state
    votos = modelo.votos_por_secao_e_candidato()
    assert modelo.rng.bit_generator.state == estado_rng  # não consome números aleatórios
    agentes = np.bincount([a.secao for a in modelo.agents], minlength=7)
    np.testing.assert_array_equal(votos.sum(axis=1), agentes)
    np.testing.assert_array_equal(votos[:, 2] / agentes, modelo.resultado_eleitoral_por_secao())
    assert votos[:, 2].sum() / 200 == modelo.fonte_c_resultado_agregado()


def test_votos_com_secao_vazia_e_com_um_candidato() -> None:
    modelo = ElectionModel(n_agentes=2, n_secoes=50, n_candidatos=3, seed=0)
    votos = modelo.votos_por_secao_e_candidato()
    assert votos.shape == (50, 3) and votos.sum() == 2
    with pytest.raises(ValueError, match="n_candidatos > 1"):
        ElectionModel(n_agentes=2, n_candidatos=1, seed=0).votos_por_secao_e_candidato()


def test_fracao_do_alvo_derivada_dos_votos_bate_com_a_gravada(arquivo_v5: Path) -> None:
    votos = pd.read_hdf(arquivo_v5, "votos_candidato")
    assert len(votos) == 2 * _N * 5 * _N_CANDIDATOS
    assert (votos.groupby(_CHAVE)["votos"].sum() == 500).all()
    alvo = pd.read_hdf(arquivo_v5, "metadados_janela").set_index(_CHAVE)["candidato_alvo"]
    unidade = [*_CHAVE, "unidade"]
    do_alvo = votos[votos["candidato"].to_numpy() == alvo.loc[pd.MultiIndex.from_frame(votos[_CHAVE])].to_numpy()]
    derivada = do_alvo.set_index(unidade)["votos"] / votos.groupby(unidade)["votos"].sum()
    gravada = pd.read_hdf(arquivo_v5, "fonte_c_secao").set_index(unidade)["fracao_candidato_alvo"]
    pd.testing.assert_series_equal(derivada.sort_index(), gravada.sort_index(), check_names=False, check_exact=True)


def test_metadados_gravam_p_e_candidato_alvo(arquivo_v5: Path) -> None:
    md = pd.read_hdf(arquivo_v5, "metadados_janela")
    p = md[_COLUNAS_P].to_numpy()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_array_equal(p[np.arange(len(md)), md["candidato_alvo"]], md["popularidade_alvo"])


# --- (b) ativação ----------------------------------------------------------


def test_fracao_agregada_do_alvo_equivale_a_ativacao(arquivo_v5: Path) -> None:
    votos = pd.read_hdf(arquivo_v5, "votos_candidato")
    md = pd.read_hdf(arquivo_v5, "metadados_janela").query("classe == 'positiva'").set_index("window_id")
    totais = votos[votos["classe"] == "positiva"].groupby(["window_id", "candidato"])["votos"].sum().unstack()
    fracao = totais.to_numpy()[np.arange(_N), md["candidato_alvo"].loc[totais.index]] / 500
    ativa = md["contrato_ativado"].loc[totais.index].to_numpy() == 1.0
    assert ativa.any() and not ativa.all()  # sem os dois casos o teste não prova nada
    np.testing.assert_array_equal(fracao >= K_RESULTADO_ALVO / _N_CANDIDATOS, ativa)


# --- (c) simetria nos candidatos ------------------------------------------


def test_atributos_a_mao() -> None:
    assert atributos_fonte_c([0.5, 0.3, 0.2], [0.2, 0.4, 0.4]) == pytest.approx((0.3, 0.3))
    assert atributos_fonte_c([0.5, 0.5], [0.5, 0.5]) == (0.0, 0.0)


def test_permutar_candidatos_nao_muda_os_atributos() -> None:
    rng = np.random.default_rng(0)
    for i in range(50):
        p = rng.dirichlet(np.ones(_N_CANDIDATOS))
        v = rng.multinomial(500, p) / 500
        r = sortear_referencia(np.random.SeedSequence(i), p, SIGMA_REF_BOA)
        ordem = rng.permutation(_N_CANDIDATOS)
        assert atributos_fonte_c(v[ordem], r[ordem]) == pytest.approx(atributos_fonte_c(v, r), rel=1e-12)


def test_trocar_o_candidato_alvo_nao_muda_os_atributos_novos(arquivo_v5: Path, tmp_path: Path) -> None:
    copia = tmp_path / arquivo_v5.name
    shutil.copy(arquivo_v5, copia)
    with pd.HDFStore(str(copia), mode="a") as store:
        md = store["metadados_janela"]
        md["candidato_alvo"] = (md["candidato_alvo"] + 1) % _N_CANDIDATOS
        md["popularidade_alvo"] = 0.123
        store.put("metadados_janela", md, format="table")
        secao = store["fonte_c_secao"]
        secao["fracao_candidato_alvo"] = 1 - secao["fracao_candidato_alvo"]
        store.put("fonte_c_secao", secao, format="table")
    antes = montar_vetor_features_agregadas(arquivo_v5)["features"]
    depois = montar_vetor_features_agregadas(copia)["features"]
    pd.testing.assert_frame_equal(antes[_NOVAS], depois[_NOVAS], check_exact=True)
    assert (antes["fonte_c_antiga_media"] != depois["fonte_c_antiga_media"]).any()  # controle


# --- (d) referência reprodutível e pareada --------------------------------


def test_referencia_identica_entre_escalas_e_entre_pi(arquivo_v5: Path, tmp_path: Path) -> None:
    outros = [_gerar(tmp_path / "x10", escala=10), _gerar(tmp_path / "pi", pi=0.95)]
    base = montar_vetor_features_agregadas(arquivo_v5)["features"]
    for sigma in (SIGMA_REF_BOA, SIGMA_REF_RUIM):
        r = _referencias(arquivo_v5, sigma)
        np.testing.assert_array_equal(r, _referencias(arquivo_v5, sigma))
        for outro in outros:
            np.testing.assert_array_equal(r, _referencias(outro, sigma))
        assert len(np.unique(r, axis=0)) == 2 * _N  # difere entre janelas e entre classes
        np.testing.assert_allclose(r.sum(axis=1), 1.0)
    for outro in outros:
        features = montar_vetor_features_agregadas(outro)["features"]
        pd.testing.assert_frame_equal(base[_NOVAS + _ANTIGAS], features[_NOVAS + _ANTIGAS], check_exact=True)


# --- (e) calibração --------------------------------------------------------


def test_kappa_dos_padroes() -> None:
    assert kappa_de_sigma(SIGMA_REF_BOA) == pytest.approx(129.6, abs=0.05)
    assert kappa_de_sigma(SIGMA_REF_RUIM) == pytest.approx(31.7, abs=0.05)
    for invalido in (0.0, -0.1, 0.4, float("nan")):
        with pytest.raises(ValueError, match="sigma"):
            kappa_de_sigma(invalido)


def test_desvio_empirico_da_referencia_em_p_0_2() -> None:
    p = np.full(5, 0.2)
    sementes = np.random.SeedSequence(0).spawn(20_000)
    erros = {}
    for sigma in (SIGMA_REF_BOA, SIGMA_REF_RUIM):
        r = np.array([sortear_referencia(s, p, sigma) for s in sementes])
        np.testing.assert_allclose(r.std(axis=0), sigma, rtol=0.03)
        np.testing.assert_allclose(r.mean(axis=0), 0.2, atol=0.002)
        erros[sigma] = (r - p).ravel()
    assert np.corrcoef(erros[SIGMA_REF_BOA], erros[SIGMA_REF_RUIM])[0, 1] > 0.8  # pareadas pela semente


# --- (f) modo v4 -----------------------------------------------------------


def test_modo_v4_mantem_tabelas_colunas_e_features(tmp_path: Path) -> None:
    caminho = _gerar(tmp_path, versao="v4", n=5)
    with pd.HDFStore(str(caminho), mode="r") as store:
        assert {k.lstrip("/") for k in store.keys()} == _TABELAS_V4
    assert list(pd.read_hdf(caminho, "metadados_janela").columns) == [
        "window_id", "classe", "split", "contrato_ativado", "seed_modelo", "seed_fonte_b", "popularidade_alvo",
    ]
    carregado = carregar_arquivo(caminho)
    assert "votos_candidato" not in carregado and carregado["metadados_janela"]["candidato_alvo"].isna().all()
    resultado = montar_vetor_features_agregadas(caminho)
    assert [c for c in resultado["features"] if c.startswith("fonte_c_")] == [
        "fonte_c_media", "fonte_c_min", "fonte_c_max", "fonte_c_std", "fonte_c_n_unidades",
    ]
    assert len(resultado["features"].columns) == 2 + 26
    assert not {"candidato_alvo", *_COLUNAS_P} & set(resultado["metadados"].columns)


# --- (g) semente da referência --------------------------------------------


def test_semente_reconstruida_do_texto_gravado() -> None:
    for original in (
        np.random.SeedSequence([1, 0, 2, 3]).spawn(12)[11].spawn(2)[0],
        np.random.SeedSequence(2**70).spawn(1)[0],
    ):
        original.spawn(3)
        lida = seed_sequence_de_repr(repr(original))
        assert (lida.entropy, lida.spawn_key) == (original.entropy, original.spawn_key)
        np.testing.assert_array_equal(lida.generate_state(4), original.generate_state(4))
    raiz = repr(np.random.SeedSequence(1))  # sem spawn_key: a geração nunca grava uma raiz
    for invalido in ("", raiz, "__import__('os')"):
        with pytest.raises(ValueError, match="seed_modelo"):
            seed_sequence_de_repr(invalido)


def test_semente_da_referencia_nao_gasta_nem_repete_spawns() -> None:
    semente = np.random.SeedSequence([1, 0, 1, 1]).spawn(1)[0].spawn(2)[0]
    referencia = semente_da_referencia(semente)
    assert semente.n_children_spawned == 0
    filhos = semente.spawn(100)
    assert ROTULO_REFERENCIA > 1_000_000
    assert tuple(referencia.generate_state(4)) not in {tuple(s.generate_state(4)) for s in (semente, *filhos)}


def test_valores_fixos_da_referencia() -> None:
    """Calculados no commit f4af0cb, antes de ``semente_rotulada`` existir. Se
    falhar, todas as referências da v5 mudaram."""
    semente = np.random.SeedSequence([3, 1, 2, 1]).spawn(8)[7].spawn(2)[0]
    assert semente_da_referencia(semente).generate_state(4).tolist() == [1544931791, 3289848969, 1309775959, 790256994]
    p = [0.05, 0.4, 0.2, 0.3, 0.05]
    esperado = {
        0.035: [0.03730002444985841, 0.4309049655247931, 0.1766486395661188, 0.3165902301849586, 0.0385561402742711],
        0.07: [0.02324636333289601, 0.46506741496277293, 0.15296288189193477, 0.33354907666259564, 0.025174263149800747],
    }
    for sigma, r in esperado.items():
        np.testing.assert_allclose(sortear_referencia(semente, p, sigma), r, rtol=1e-12)


# --- (h) vazamento e recusas ----------------------------------------------


def test_alvo_e_p_ficam_so_nos_metadados(arquivo_v5: Path) -> None:
    resultado = montar_vetor_features_agregadas(arquivo_v5)
    features, metadados = resultado["features"], resultado["metadados"]
    assert [c for c in features if c.startswith("fonte_c_")] == _NOVAS + _ANTIGAS
    assert all(c.startswith(PREFIXO_FONTE_C_ANTIGA) for c in _ANTIGAS)
    segredos = {"candidato_alvo", "popularidade_alvo", *_COLUNAS_P}
    assert not segredos & set(features.columns) and segredos <= set(metadados.columns)
    assert features[_NOVAS].notna().all().all()
    assert (features["fonte_c_max_desvio_ref_boa"] <= features["fonte_c_variacao_total_ref_boa"] + 1e-12).all()


def _cenario_e_votos() -> tuple[tuple, storage.VotosJanela]:
    modelo = ElectionModel(n_agentes=50, n_candidatos=_N_CANDIDATOS, recompensa=0.0, seed=0)
    cenario = gerar_cenario_normal(modelo, janela=24.0, taxa_fonte_a=0.5, volume_medio_fonte_a=1.0, taxa_fonte_b=1.0,
                                   random_state_fonte_a=1, random_state_fonte_b=2)
    sementes = np.random.SeedSequence(0).spawn(2)
    votos = storage.VotosJanela(modelo.votos_por_secao_e_candidato(), np.full(_N_CANDIDATOS, 0.2), 0)
    return (0, cenario, *sementes), votos


def test_votos_incompletos_sao_recusados(tmp_path: Path) -> None:
    janela, votos = _cenario_e_votos()
    caminho = tmp_path / "x.h5"
    with pytest.raises(ValueError, match="juntos"):
        storage.escrever_run_hdf5(caminho, [], [janela], votos_negativas={0: votos}, n_candidatos=5)
    with pytest.raises(ValueError, match="n_candidatos"):
        storage.escrever_run_hdf5(caminho, [], [janela], votos_positivas={}, votos_negativas={0: votos})
    with pytest.raises(ValueError, match="cobrem"):
        storage.escrever_run_hdf5(caminho, [], [janela], votos_positivas={}, votos_negativas={}, n_candidatos=5)
    with pytest.raises(ValueError, match="número de candidatos"):
        storage.escrever_run_hdf5(caminho, [], [janela], votos_positivas={}, votos_negativas={0: votos}, n_candidatos=4)
    assert not caminho.exists()


# --- (i) nenhuma janela válida --------------------------------------------


def test_dict_de_votos_vazio_grava_tabela_vazia_com_dtypes(tmp_path: Path) -> None:
    """``format="table"`` com 0 linhas não grava nada, sem erro: a tabela
    precisa existir e reler com os tipos certos."""
    caminho = tmp_path / "vazio.h5"
    storage.escrever_run_hdf5(caminho, [], [], votos_positivas={}, votos_negativas={}, n_candidatos=_N_CANDIDATOS)
    with pd.HDFStore(str(caminho), mode="r") as store:
        assert {k.lstrip("/") for k in store.keys()} == _TABELAS_V4 | {"votos_candidato"}
    votos = pd.read_hdf(caminho, "votos_candidato")
    assert len(votos) == 0
    assert votos.dtypes.to_dict() == storage._dataframe_vazio(storage._DTYPES_VOTOS).dtypes.to_dict()
    md = pd.read_hdf(caminho, "metadados_janela")
    assert len(md) == 0 and {"candidato_alvo", *_COLUNAS_P} <= set(md.columns)
    assert md["candidato_alvo"].dtype.kind == "i" and all(md[c].dtype == float for c in _COLUNAS_P)


def test_uma_classe_vazia_nao_contamina_os_dtypes(tmp_path: Path) -> None:
    janela, votos = _cenario_e_votos()
    caminho = tmp_path / "uma_classe.h5"
    storage.escrever_run_hdf5(caminho, [], [janela], votos_positivas={}, votos_negativas={0: votos}, n_candidatos=_N_CANDIDATOS)
    tabela = pd.read_hdf(caminho, "votos_candidato")
    assert tabela["votos"].sum() == 50 and set(tabela["classe"]) == {"negativa"}
    assert all(tabela[c].dtype.kind == "i" for c in ("window_id", "unidade", "candidato", "votos"))
    assert pd.read_hdf(caminho, "metadados_janela")["candidato_alvo"].dtype.kind == "i"
