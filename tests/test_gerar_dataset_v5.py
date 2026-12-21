"""Testes de scripts/gerar_dataset_v5.py. Piloto e produção rodam só em tmp_path, com
poucas janelas; a produção, com uma grade de 4 células e sem tocar no registro real."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import gerar_dataset_v5 as g
from scripts.avaliar_v5 import ler_cenario
from scripts.features_agregadas_grid_completo import NOME_METADATA_DATASET, _diretorio_saida_para
from scripts.gerar_dataset_producao_v4 import montar_stub_geracao
from src.pipeline.config import GradeFatorial, expandir_grade
from src.pipeline.geracao import criar_gerador_real
from src.pipeline.manifest import Manifesto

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
    """Sem --dry-run, --piloto nem --producao, recusa."""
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


# --- produção ----------------------------------------------------------------

_CENARIOS = list(g.ESPACO_LIVRE_MINIMO_GB)


@pytest.fixture
def git_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Registro commitado e repositório limpo, sem depender do repositório real."""
    monkeypatch.setattr(g, "verificar_registro_commitado", lambda: None)
    monkeypatch.setattr(g, "_git_commit_atual", lambda: "abc")
    monkeypatch.setattr(g, "_git_dirty", lambda: False)


@pytest.fixture
def grade_mini(monkeypatch: pytest.MonkeyPatch) -> None:
    grade = GradeFatorial(g=["pool"], pi=[0.0, 0.5], delta_t=[24.0], recompensa=[0.5], rho=[0.5], beta=[1], seeds=[1, 2])
    monkeypatch.setattr(g, "montar_grade_v5", lambda: grade)


def _produzir(raiz: Path, cenario: tuple = ("leitura_unica", 1, None), **kwargs) -> Path:
    modo, escala, escala_b = cenario
    return g.rodar_producao(escala, "v5", modo, escala_b, **{"n_jobs": 2, "n_janelas": 2, "raiz": raiz, **kwargs})


def _metadata(diretorio: Path) -> dict:
    return json.loads((diretorio / "METADATA.json").read_text(encoding="utf-8"))


def _gerador_que_falha_na_seed_2(params: dict, seed: int, n_janelas: int) -> dict:
    if seed == 2:
        raise RuntimeError("falha de teste")
    return {"n_janelas_ok": 2 * n_janelas, "n_janelas_falha": 0, "n_contrato_nao_ativado": 0, "caminho_output": "x"}


def _gerador_com_janela_perdida(params: dict, seed: int, n_janelas: int) -> dict:
    return {"n_janelas_ok": 1, "n_janelas_falha": 1, "n_contrato_nao_ativado": 0, "caminho_output": "x"}


def test_grade_tem_450_celulas_e_10_lotes_de_45() -> None:
    combinacoes = expandir_grade(g.montar_grade_v5())
    assert len({g.run_id_da_combinacao(c) for c in combinacoes}) == 450
    assert [sum(c["seed"] == s for c in combinacoes) for s in range(1, 11)] == [45] * 10


def test_os_5_cenarios_tem_450_celulas_e_pastas_distintas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    datasets = set()
    for modo, escala, escala_b in _CENARIOS:
        g.main(["--versao-sementes", "v5", "--modo-fonte-b", modo, "--escala", str(escala),
                "--escala-fundo-b", str(escala_b), "--dry-run"])
        saida = capsys.readouterr().out
        assert "Total: 450 células" in saida
        datasets.add(next(l.split(": ")[1] for l in saida.splitlines() if l.startswith("Pasta de produção")))
    sufixos = {"leitura_unica_A1_B1", "leitura_unica_A10_B10", "leitura_unica_A100_B100", "por_desembolso_A1_B1",
               "leitura_unica_A1_B0.1"}
    assert datasets == {f"output/dataset_producao_v5_{s}" for s in sufixos}
    assert {_diretorio_saida_para(Path(d)).name for d in datasets} == {f"features_agregadas_v5_{s}" for s in sufixos}


@pytest.mark.parametrize("extra", [
    ["--producao", "--dry-run"], ["--producao", "--piloto", "2"], ["--dry-run", "--retomar"],
    ["--piloto", "2", "--n-jobs", "2"], ["--producao", "--n-jobs", "0"],
])
def test_recusa_opcoes_incompativeis(extra: list[str]) -> None:
    with pytest.raises(SystemExit) as erro:
        g.main([*_OBRIGATORIOS, "--escala", "1", *extra])
    assert erro.value.code == 2


def test_main_repassa_a_producao_com_n_jobs_4(monkeypatch: pytest.MonkeyPatch) -> None:
    chamadas = []
    monkeypatch.setattr(g, "rodar_producao", lambda *args: chamadas.append(args))
    g.main([*_OBRIGATORIOS, "--escala", "1", "--producao"])
    g.main([*_OBRIGATORIOS, "--escala", "1", "--escala-fundo-b", "0.1", "--producao", "--retomar", "--n-jobs", "2"])
    assert chamadas == [(1, "v5", "leitura_unica", None, 4, False, 1000), (1, "v5", "leitura_unica", 0.1, 2, True, 1000)]


def test_producao_recusa_cenario_fora_do_desenho_e_sementes_v4(git_ok: None, tmp_path: Path) -> None:
    for cenario in (("por_desembolso", 10, None), ("leitura_unica", 10, 0.1)):
        with pytest.raises(SystemExit, match="fora do desenho"):
            _produzir(tmp_path, cenario)
    with pytest.raises(SystemExit, match="só aceita"):
        g.rodar_producao(1, "v4", "leitura_unica", raiz=tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("nome", "valor", "mensagem"), [
    ("_git_dirty", True, "mudanças não commitadas"), ("_git_commit_atual", "desconhecido", "não identificado"),
])
def test_producao_recusa_repositorio_sujo_ou_desconhecido(
    git_ok: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, nome: str, valor: object, mensagem: str
) -> None:
    monkeypatch.setattr(g, nome, lambda: valor)
    with pytest.raises(SystemExit, match=mensagem):
        _produzir(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_producao_recusa_sem_o_registro_no_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Num repositório Git temporário, passa por todos os estados do arquivo."""
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                       check=True, capture_output=True)

    monkeypatch.chdir(tmp_path)
    registro = tmp_path / g.CAMINHO_REGISTRO
    registro.parent.mkdir()
    with pytest.raises(SystemExit, match="não está commitado"):  # fora de um repositório
        g.verificar_registro_commitado()
    git("init")
    registro.write_text("a", encoding="utf-8")
    with pytest.raises(SystemExit, match="não está commitado"):  # não rastreado
        _produzir(tmp_path / "saida")
    git("add", ".")
    with pytest.raises(SystemExit, match="mudanças não commitadas"):  # só no índice
        g.verificar_registro_commitado()
    git("commit", "-m", "registro")
    g.verificar_registro_commitado()
    registro.write_text("b", encoding="utf-8")
    with pytest.raises(SystemExit, match="mudanças não commitadas"):
        g.verificar_registro_commitado()
    registro.unlink()
    with pytest.raises(SystemExit, match="mudanças não commitadas"):
        g.verificar_registro_commitado()
    assert not (tmp_path / "saida").exists()


def test_producao_grava_metadata_aceito_pela_avaliacao(git_ok: None, grade_mini: None, tmp_path: Path) -> None:
    diretorio = _produzir(tmp_path, ("leitura_unica", 1, 0.1))
    assert diretorio == tmp_path.resolve() / "dataset_producao_v5_leitura_unica_A1_B0.1"
    md = _metadata(diretorio)
    esperado = {"modo": "producao", "status": "concluido", "versao_sementes": "v5", "modo_fonte_b": "leitura_unica",
                "escala": 1, "escala_fundo_b": 0.1, "git_commit": "abc", "git_dirty": False, "n_jobs": 2,
                "n_janelas_por_classe": 2, "n_celulas_pendentes": 0, "n_janelas_falha": 0}
    assert {k: md[k] for k in esperado} == esperado
    assert md["grid"]["seeds"] == [1, 2] and md["inicio"] < md["fim"] and md["tempo_total_s"] > 0
    assert sorted(md["combinacoes"]) == sorted(p.stem for p in diretorio.glob("*.h5")) and len(md["combinacoes"]) == 4

    (diretorio / NOME_METADATA_DATASET).write_text(json.dumps(md), encoding="utf-8")
    assert ler_cenario(diretorio) == md
    (diretorio / NOME_METADATA_DATASET).write_text(json.dumps({**md, "modo": "piloto"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="piloto"):
        ler_cenario(diretorio)

    with pytest.raises(SystemExit, match="não sobrescrever"):
        _produzir(tmp_path, ("leitura_unica", 1, 0.1))
    _produzir(tmp_path, ("leitura_unica", 1, 0.1), retomar=True)  # já concluído: não muda nada
    assert _metadata(diretorio) == md


def test_retomada_refaz_so_o_lote_interrompido(
    git_ok: None, grade_mini: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = g.orquestrar_paralelo

    def interrompido(grade: GradeFatorial, *args, **kwargs) -> None:
        if grade.seeds == [2]:
            raise KeyboardInterrupt
        original(grade, *args, **kwargs)

    monkeypatch.setattr(g, "orquestrar_paralelo", interrompido)
    with pytest.raises(KeyboardInterrupt):
        _produzir(tmp_path)
    diretorio = tmp_path / "dataset_producao_v5_leitura_unica_A1_B1"
    parcial = _metadata(diretorio)
    assert (parcial["status"], parcial["n_celulas_pendentes"]) == ("em_andamento", 2)
    datas = {p.name: p.stat().st_mtime_ns for p in diretorio.glob("*.h5")}
    assert len(datas) == 2

    monkeypatch.setattr(g, "orquestrar_paralelo", original)
    monkeypatch.setattr(g, "_git_commit_atual", lambda: "outro")
    with pytest.raises(SystemExit, match="git_commit"):
        _produzir(tmp_path, retomar=True)
    monkeypatch.setattr(g, "_git_commit_atual", lambda: "abc")
    with pytest.raises(SystemExit, match="n_janelas_por_classe"):
        _produzir(tmp_path, retomar=True, n_janelas=3)

    _produzir(tmp_path, retomar=True)
    final = _metadata(diretorio)
    assert (final["status"], final["n_celulas_pendentes"], final["inicio"]) == ("concluido", 0, parcial["inicio"])
    assert final["tempo_total_s"] > parcial["tempo_total_s"]
    assert len(list(diretorio.glob("*.h5"))) == 4
    assert all((diretorio / nome).stat().st_mtime_ns == data for nome, data in datas.items())


def test_retomada_recusa_sem_metadata_e_de_outro_cenario(git_ok: None, grade_mini: None, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="não há o que retomar"):
        _produzir(tmp_path, retomar=True)
    diretorio = tmp_path / "dataset_producao_v5_leitura_unica_A1_B1"
    diretorio.mkdir()
    (diretorio / "METADATA.json").write_text(json.dumps({"modo_fonte_b": "por_desembolso"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="modo_fonte_b"):
        _produzir(tmp_path, retomar=True)


def test_celula_com_falha_impede_concluir_e_e_refeita(
    git_ok: None, grade_mini: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g, "criar_gerador_real", lambda *_: _gerador_que_falha_na_seed_2)
    with pytest.raises(SystemExit, match="2 células sem sucesso"):
        _produzir(tmp_path)
    diretorio = tmp_path / "dataset_producao_v5_leitura_unica_A1_B1"
    assert _metadata(diretorio)["status"] == "em_andamento"
    manifesto = Manifesto(str(diretorio / "manifesto.db"))
    assert len(manifesto.pendentes()) == 2
    manifesto.close()
    monkeypatch.setattr(g, "criar_gerador_real", criar_gerador_real)
    _produzir(tmp_path, retomar=True)
    assert _metadata(diretorio)["status"] == "concluido"


def test_janela_com_falha_impede_concluir(
    git_ok: None, grade_mini: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g, "criar_gerador_real", lambda *_: _gerador_com_janela_perdida)
    with pytest.raises(SystemExit, match="4 janelas com falha"):
        _produzir(tmp_path)
