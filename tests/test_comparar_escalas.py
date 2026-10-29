"""Testes de scripts/comparar_escalas.py com dados sintéticos em tmp_path --
nunca tocam em output/. Só ``test_anexo_a_do_registro_real`` lê um arquivo
do repositório (docs/registro_previo_escala_fundo.md)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import comparar_escalas as c

_REGISTRO_REAL = Path("docs/registro_previo_escala_fundo.md")
_PIS = (0.0, 0.5, 0.75, 0.9, 0.95)

_REGISTRO_SINTETICO = """# Registro

| Δt (h) | recompensa | A (M=1 / 10 / 100) | B (M=1 / 10 / 100) | A+B (M=1 / 10 / 100) |
|---|---|---|---|---|
| 0 e 24 | 0,5 | 0,842 / 0,597 / 0,556 | 1,000 / 1,000 / 0,937 | 1,000 / 0,854 / 0,611 |
| 2 | 1,5 | 1,000 / 0,978 / 0,749 | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 1,000 |
"""


# --------------------------------------------------------------------------
# Fixtures sintéticas
# --------------------------------------------------------------------------
def _metadados(com_popularidade: bool = True) -> pd.DataFrame:
    linhas = []
    for seed in (1, 2):
        for classe, grupos in (("negativa", ("negativa",)), ("positiva", ("positiva_ativa", "positiva_inativa"))):
            for wid in range(6):
                grupo = grupos[wid % len(grupos)]
                for rec in (0.5, 1.5):
                    for pi in _PIS:
                        linhas.append(("pool", pi, 24.0, rec, 0.5, seed, classe, wid, grupo))
    md = pd.DataFrame(linhas, columns=c.CHAVE_8_COLUNAS[:2] + c.CHAVE_8_COLUNAS[2:] + ["grupo"])
    md["contrato_ativado"] = (md["grupo"] == "positiva_ativa").astype(float)
    md["split"] = "test"
    if com_popularidade:
        md["popularidade_alvo"] = 0.2 + 0.01 * md["window_id"]
    return md


def _features(md: pd.DataFrame) -> pd.DataFrame:
    n = len(md)
    a = np.where(md["grupo"] == "positiva_ativa", 50.0, 5.0) + (np.arange(n) % 3)
    b = np.where(md["grupo"] == "positiva_ativa", 100.0, 10.0) + (np.arange(n) % 4)
    return pd.DataFrame({
        "classe": md["classe"].to_numpy(), "window_id": md["window_id"].to_numpy(),
        "fonte_a_n_eventos_total": a, "fonte_b_n_eventos_total": b,
        "fonte_c_media": 0.3 + 0.05 * md["window_id"].to_numpy() + 0.01 * (md["grupo"] == "positiva_ativa").to_numpy(),
    })


def _escrever_features(raiz: Path, escala: str, md: pd.DataFrame, ft: pd.DataFrame) -> None:
    pasta = raiz / c.FEATURES_POR_ESCALA[escala]
    pasta.mkdir(parents=True)
    ft.to_parquet(pasta / "features.parquet", index=False)
    md.to_parquet(pasta / "metadados.parquet", index=False)


def _csvs_ablacao(pasta: Path, f1_inativa: float | None = 0.5) -> None:
    pasta.mkdir(parents=True)
    configs = [f"C{i}" for i in range(1, 8)]
    pd.DataFrame([
        {"config": cfg, "pi": pi, "tipo_pi": "criterio" if pi in c.PI_CRITERIO else "referencia", "descritivo": False,
         "precisao": 0.9, "recall": 0.8, "f1": 0.85, "auroc": 0.9, "fpr": 0.1, "n_positivas": 40, "n_negativas": 20}
        for cfg in configs for pi in _PIS
    ]).to_csv(pasta / "metricas_c1_c7.csv", index=False)
    mc = pd.DataFrame([
        {"f1_c7": 0.86, "isolada": "C2", "f1_isolada": 0.85, "delta_f1": 0.01, "b": 30, "c": 10,
         "p": c.p_mcnemar_exato(30, 10), "pi": pi, "tipo_pi": "criterio", "n_linhas": 100}
        for pi in c.PI_CRITERIO
    ])
    mc.to_csv(pasta / "mcnemar_c7_vs_melhor_isolada.csv", index=False)
    mc.drop(columns=["tipo_pi", "n_linhas"]).assign(n_total=100, n_efetivo=50).to_csv(pasta / "mcnemar_dedup.csv", index=False)
    grupos = ("negativa", "positiva_ativa", "positiva_inativa")
    pd.DataFrame([{"pi": pi, "grupo": g, "n_linhas": 10, "n_duplicadas": 4, "fracao_duplicada": 0.4}
                  for pi in _PIS for g in grupos]).to_csv(pasta / "duplicatas_teste.csv", index=False)
    pd.DataFrame([{"pi": pi, "grupo": g, "n_linhas": 10, "n_no_treino": 0, "fracao_no_treino": 0.0}
                  for pi in _PIS for g in grupos]).to_csv(pasta / "vazamento_treino_teste.csv", index=False)
    pd.DataFrame([{"estrato_recompensa": e, "pi": pi, "tipo_pi": "criterio" if pi in c.PI_CRITERIO else "referencia",
                   "n_linhas": 30, "melhor_isolada": "C2", "delta_f1_c7_menos_melhor_isolada": d}
                  for e, d in (("r=0.5", 0.1), ("r>=1.0", -0.001)) for pi in _PIS]).to_csv(
        pasta / "descritivo_estrato_recompensa.csv", index=False)
    # subgrupo: inativas tem P=n_linhas-20 negativas=20, fpr=0.1 => FP=2; TP=F1*(P+FP)/(2-F1)
    linhas = []
    for pi in _PIS:
        for sub, f1 in (("positiva_ativa", 0.9), ("positiva_inativa", f1_inativa)):
            linha = {"subgrupo_positivo": sub, "pi": pi, "tipo_pi": "criterio" if pi in c.PI_CRITERIO else "referencia",
                     "n_linhas": 30, "melhor_isolada": "C2", "delta_f1_c7_menos_melhor_isolada": 0.0}
            linha.update({f"f1_C{i}": f1 for i in range(1, 8)})
            linha["f1_C4_legado"] = f1
            linhas.append(linha)
    pd.DataFrame(linhas).to_csv(pasta / "descritivo_subgrupo.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(pasta / "mapeamento_colunas.csv", index=False)


def _montar_raiz(raiz: Path, com_popularidade: bool = True) -> Path:
    md = _metadados(com_popularidade)
    ft = _features(md)
    for escala in c.ESCALAS:
        _escrever_features(raiz, escala, md, ft)
    for mapa in (c.ABLACAO_PRINCIPAL, c.ABLACAO_DESCRITIVA, c.ABLACAO_REFERENCIA):
        for pasta in mapa.values():
            if not (raiz / pasta).exists():
                _csvs_ablacao(raiz / pasta)
    registro = raiz / "registro.md"
    registro.write_text(_REGISTRO_SINTETICO, encoding="utf-8")
    return registro


def _hash_arvore(pasta: Path) -> dict[str, str]:
    return {str(p.relative_to(pasta)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pasta.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------
# Anexo A
# --------------------------------------------------------------------------
def test_ler_anexo_a_sintetico(tmp_path: Path) -> None:
    arq = tmp_path / "r.md"
    arq.write_text(_REGISTRO_SINTETICO, encoding="utf-8")
    anexo = c.ler_anexo_a(arq)
    assert len(anexo) == 2 * 3 * 3  # 2 linhas x 3 fontes x 3 escalas
    v = anexo.set_index(["delta_t_linha", "recompensa", "fonte", "escala"])["auc_anexo"]
    assert v[("0 e 24", 0.5, "A", "x1")] == 0.842
    assert v[("0 e 24", 0.5, "B", "x100")] == 0.937
    assert v[("2", 1.5, "AB", "x10")] == 1.0


def test_ler_anexo_a_erro_sem_tabela_ou_com_celula_incompleta(tmp_path: Path) -> None:
    vazio = tmp_path / "v.md"
    vazio.write_text("sem tabela", encoding="utf-8")
    with pytest.raises(ValueError, match="Nenhuma linha"):
        c.ler_anexo_a(vazio)
    ruim = tmp_path / "r.md"
    ruim.write_text("| 0 e 24 | 0,5 | 0,8 / 0,5 | 1,0 / 1,0 / 1,0 | 1,0 / 1,0 / 1,0 |\n", encoding="utf-8")
    with pytest.raises(ValueError, match="3 valores"):
        c.ler_anexo_a(ruim)


@pytest.mark.skipif(not _REGISTRO_REAL.exists(), reason="registro real ausente")
def test_anexo_a_do_registro_real() -> None:
    anexo = c.ler_anexo_a(_REGISTRO_REAL)
    v = anexo.set_index(["delta_t_linha", "recompensa", "fonte", "escala"])["auc_anexo"]
    assert v[("0 e 24", 0.5, "A", "x1")] == 0.842
    assert v[("0 e 24", 0.5, "B", "x100")] == 0.937
    assert v[("0 e 24", 1.5, "AB", "x100")] == 0.679
    assert len(anexo) == 2 * 3 * 3 * 3  # 2 faixas de Δt x 3 recompensas x 3 fontes x 3 escalas


# --------------------------------------------------------------------------
# Estatística
# --------------------------------------------------------------------------
def test_p_mcnemar_exato() -> None:
    assert c.p_mcnemar_exato(0, 0) == 1.0
    assert c.p_mcnemar_exato(0, 10) == pytest.approx(2 / 1024)
    assert c.p_mcnemar_exato(7, 3) == c.p_mcnemar_exato(3, 7)
    assert c.p_mcnemar_exato(5, 5) == 1.0


def test_auc_contagem_trivial() -> None:
    assert c.auc_contagem(np.array([10.0, 11.0]), np.array([1.0, 2.0])) == 1.0
    assert c.auc_contagem(np.array([1.0, 2.0]), np.array([10.0, 11.0])) == 0.0
    assert c.auc_contagem(np.array([3.0, 3.0]), np.array([3.0, 3.0])) == 0.5
    assert np.isnan(c.auc_contagem(np.array([]), np.array([1.0])))


# --------------------------------------------------------------------------
# Tabelas
# --------------------------------------------------------------------------
def test_recall_inativas_deriva_tp_inteiro_e_marca_f1_nan(tmp_path: Path) -> None:
    # P = 30 - 20 = 10; FP = 0.1*20 = 2; F1 = 2TP/(TP+P+FP) com TP=6 => 12/18
    _csvs_ablacao(tmp_path / "pasta", f1_inativa=12 / 18)
    r = c.tabela_recall_inativas(tmp_path, [("t", {"x1": "pasta"})])
    ok = r[r["config"] == "C7"]
    assert (ok["tp_derivado"].round(6) == 6.0).all() and ok["tp_inteiro"].all()
    assert ok["recall_inativas"].round(6).eq(0.6).all() and not ok["recall_indefinido"].any()
    _csvs_ablacao(tmp_path / "pasta_nan", f1_inativa=None)
    r = c.tabela_recall_inativas(tmp_path, [("t", {"x1": "pasta_nan"})])
    assert len(r) == 7 * len(_PIS) and r["recall_indefinido"].all() and r["recall_inativas"].isna().all()
    assert set(r["motivo"]) == {"f1_nan"}


def test_recall_inativas_tp_nao_inteiro_e_sinalizado(tmp_path: Path) -> None:
    _csvs_ablacao(tmp_path / "pasta", f1_inativa=0.5)  # TP = 0.5*12/1.5 = 4 (inteiro)
    assert c.tabela_recall_inativas(tmp_path, [("t", {"x1": "pasta"})])["tp_inteiro"].all()
    _csvs_ablacao(tmp_path / "outra", f1_inativa=0.55)  # TP = 0.55*12/1.45 não inteiro
    assert not c.tabela_recall_inativas(tmp_path, [("t", {"x1": "outra"})])["tp_inteiro"].any()


def test_criterio_p_confere_atende_e_nao_avaliavel(tmp_path: Path) -> None:
    _csvs_ablacao(tmp_path / "p")
    tab, resumo = c.tabela_criterio(tmp_path, [("t", {"x1": "p"})])
    assert tab["p_confere"].all() and tab["atende"].all()
    assert resumo.loc[0, "veredito"] == "ATENDIDO" and resumo.loc[0, "n_pi_atendidos"] == 4
    mc = pd.read_csv(tmp_path / "p" / "mcnemar_c7_vs_melhor_isolada.csv")
    mc.loc[0, "p"] = 0.5  # adultera um p
    mc.to_csv(tmp_path / "p" / "mcnemar_c7_vs_melhor_isolada.csv", index=False)
    tab, _ = c.tabela_criterio(tmp_path, [("t", {"x1": "p"})])
    assert (~tab["p_confere"]).sum() == 1 and (~tab["atende"]).sum() == 1
    mc.loc[1, "delta_f1"] = -0.001  # p<0,05 mas C7 abaixo => não atende
    mc.to_csv(tmp_path / "p" / "mcnemar_c7_vs_melhor_isolada.csv", index=False)
    tab, resumo = c.tabela_criterio(tmp_path, [("t", {"x1": "p"})])
    assert not tab.loc[1, "atende"] and resumo.loc[0, "veredito"] == "NAO_ATENDIDO"
    mc.iloc[:3].to_csv(tmp_path / "p" / "mcnemar_c7_vs_melhor_isolada.csv", index=False)
    _, resumo = c.tabela_criterio(tmp_path, [("t", {"x1": "p"})])
    assert resumo.loc[0, "veredito"] == "nao_avaliavel"


def test_dedup_fica_ao_lado_do_criterio_sem_altera_lo(tmp_path: Path) -> None:
    _csvs_ablacao(tmp_path / "p")
    antes = c.tabela_criterio(tmp_path, [("t", {"x1": "p"})])[0].copy()
    dedup = c.tabela_criterio_dedup(tmp_path, [("t", {"x1": "p"})])
    assert set(dedup["pi"]) == set(c.PI_CRITERIO)  # π=0,00 (referência) fora
    assert dedup["p_confere"].all() and "p_recomputado" in dedup.columns
    pd.testing.assert_frame_equal(antes, c.tabela_criterio(tmp_path, [("t", {"x1": "p"})])[0])


def test_ler_csv_ablacao_erro_claro_se_faltar_coluna(tmp_path: Path) -> None:
    _csvs_ablacao(tmp_path / "p")
    pd.read_csv(tmp_path / "p" / "duplicatas_teste.csv").drop(columns="fracao_duplicada").to_csv(
        tmp_path / "p" / "duplicatas_teste.csv", index=False)
    with pytest.raises(SystemExit, match="fracao_duplicada"):
        c.ler_csv_ablacao(tmp_path, "p", "duplicatas_teste.csv")


def test_estrato_subgrupo_e_integridade_rotulados(tmp_path: Path) -> None:
    _csvs_ablacao(tmp_path / "p")
    grupos = [("principal", {"x1": "p"}), ("ref", {"v4": "p"})]
    est = c.tabela_descritiva(tmp_path, grupos, "descritivo_estrato_recompensa.csv")
    assert set(est["escopo"]) == {"principal", "ref"} and "delta_f1_c7_menos_melhor_isolada" in est.columns
    assert set(c.tabela_descritiva(tmp_path, grupos, "descritivo_subgrupo.csv")["subgrupo_positivo"]) == {
        "positiva_ativa", "positiva_inativa"}
    integ = c.tabela_integridade(tmp_path, grupos)
    assert {"fracao_duplicada", "fracao_no_treino", "escopo", "escala"} <= set(integ.columns) and len(integ) == 2 * 15


def test_manipulacao_por_pi_nan_e_fracao_b_baixo(tmp_path: Path) -> None:
    md = _metadados()
    ft = _features(md)
    ft.loc[0, "fonte_a_n_eventos_total"] = np.nan
    ft.loc[1:2, "fonte_b_n_eventos_total"] = np.nan
    _escrever_features(tmp_path, "x1", md, ft)
    dados = {"x1": c.carregar_escala(tmp_path, "x1")}
    man = c.tabela_manipulacao(dados)
    assert "pi" in man.columns and set(man["pi"]) == set(_PIS)
    nan = c.tabela_nan_preenchidos(dados)
    assert nan["n_nan_preenchidos_com_0"].sum() == 3
    assert nan.set_index(["grupo", "fonte"]).loc[("negativa", "A"), "n_nan_preenchidos_com_0"] == 1
    fr = c.tabela_fracao_b_baixo(dados)
    assert {"todos_pi", "pi=0.5"} <= set(fr["escopo"])
    todos = fr[fr["escopo"] == "todos_pi"].iloc[0]
    neg = dados["x1"].query("grupo == 'negativa'")
    assert todos["n_b_abaixo"] == int((neg["B"] < c.LIMIAR_B_BAIXO).sum())


# --------------------------------------------------------------------------
# Invariância
# --------------------------------------------------------------------------
def test_invariancia_sem_divergencia_e_com_divergencia_injetada(tmp_path: Path) -> None:
    md = _metadados()
    ft = _features(md)
    for e in ("x1", "x10"):
        _escrever_features(tmp_path, e, md, ft)
    dados = {e: c.carregar_escala(tmp_path, e) for e in ("x1", "x10")}
    inv = c.tabela_invariancia(dados)
    assert (inv["divergentes_fonte_c_media"] == 0).all() and (inv["divergentes_contrato_ativado"] == 0).all()
    dados["x10"].loc[3, "fonte_c_media"] += 0.1
    dados["x10"].loc[5, "contrato_ativado"] = 1.0 - dados["x10"].loc[5, "contrato_ativado"]
    inv = c.tabela_invariancia(dados)
    assert inv["divergentes_fonte_c_media"].sum() > 0 and inv["divergentes_contrato_ativado"].sum() > 0
    assert inv[inv["comparacao"].str.contains("x10 \\(intra")]["divergentes_fonte_c_media"].iloc[0] > 0


def test_invariancia_popularidade_a_parte_e_ausencia_declarada(tmp_path: Path) -> None:
    md = _metadados()
    ft = _features(md)
    _escrever_features(tmp_path, "x1", md, ft)
    _escrever_features(tmp_path, "x10", _metadados(com_popularidade=False), ft)
    dados = {e: c.carregar_escala(tmp_path, e) for e in ("x1", "x10")}
    pop = c.tabela_invariancia_popularidade(dados)
    assert pop.loc[pop["comparacao"] == "x10", "status"].iloc[0].startswith("popularidade_alvo ausente")
    assert pop.loc[pop["comparacao"] == "x1 (intra-escala)", "divergentes"].iloc[0] == 0
    assert "popularidade_alvo" not in c.tabela_invariancia(dados).columns


# --------------------------------------------------------------------------
# Execução ponta a ponta
# --------------------------------------------------------------------------
def test_executar_grava_saidas_nao_altera_entradas_e_nao_deixa_tmp(tmp_path: Path) -> None:
    registro = _montar_raiz(tmp_path)
    antes = _hash_arvore(tmp_path)
    saida = tmp_path / "saida" / "comparacao"
    saida.parent.mkdir()
    resumo = c.executar(tmp_path, registro, saida)
    assert any("Critério" in linha for linha in resumo)
    esperados = {"manipulacao_contagem.csv", "dispersao_negativas.csv", "auc_contagem.csv", "invariancia.csv",
                 "criterio_por_escala.csv", "criterio_resumo.csv", "criterio_dedup.csv", "desempenho_c1_c7.csv",
                 "recall_inativas.csv", "integridade_ablacao.csv", "estrato_recompensa_por_escala.csv",
                 "subgrupo_por_escala.csv", "fracao_b_menor_20.csv", "nan_preenchidos.csv",
                 "invariancia_popularidade_alvo.csv", "resumo.txt"}
    assert esperados <= {p.name for p in saida.iterdir()}
    assert not list(saida.parent.glob(".tmp_*"))
    depois = _hash_arvore(tmp_path)
    assert {k: v for k, v in depois.items() if not k.startswith("saida")} == antes


def test_recusa_saida_existente_sem_alterar_nada(tmp_path: Path) -> None:
    registro = _montar_raiz(tmp_path)
    saida = tmp_path / "saida"
    saida.mkdir()
    (saida / "marca.txt").write_text("não mexer")
    antes = _hash_arvore(saida)
    with pytest.raises(SystemExit, match="já existe"):
        c.executar(tmp_path, registro, saida)
    assert _hash_arvore(saida) == antes and not list(tmp_path.glob(".tmp_*"))


def test_excecao_na_gravacao_nao_deixa_tmp_nem_saida(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registro = _montar_raiz(tmp_path)
    saida = tmp_path / "saida"

    def falha(self, *a, **k):  # noqa: ANN001
        raise OSError("disco cheio simulado")

    monkeypatch.setattr(pd.DataFrame, "to_csv", falha)
    with pytest.raises(OSError, match="disco cheio"):
        c.executar(tmp_path, registro, saida)
    assert not list(tmp_path.glob(".tmp_*")) and not saida.exists()


def test_entrada_ausente_e_listada(tmp_path: Path) -> None:
    registro = _montar_raiz(tmp_path)
    (tmp_path / c.ABLACAO_PRINCIPAL["x100"] / "mcnemar_dedup.csv").unlink()
    with pytest.raises(SystemExit, match="mcnemar_dedup.csv"):
        c.executar(tmp_path, registro, tmp_path / "saida")
    assert not (tmp_path / "saida").exists()


def test_renomear_com_tentativas_repete_em_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    origem, destino = tmp_path / "a", tmp_path / "b"
    origem.mkdir()
    chamadas = {"n": 0}
    real = Path.rename

    def instavel(self, alvo):  # noqa: ANN001
        chamadas["n"] += 1
        if chamadas["n"] < 3:
            raise PermissionError("WinError 5")
        return real(self, alvo)

    monkeypatch.setattr(Path, "rename", instavel)
    c.renomear_com_tentativas(origem, destino, tentativas=5, espera_s=0.0)
    assert destino.exists() and chamadas["n"] == 3
