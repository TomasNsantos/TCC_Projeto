"""Testes de scripts/gerar_metadata_congelamento.py em tmp_path (repositório git
mínimo e árvore output/docs sintética) -- nunca tocam em output/ real."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts import gerar_metadata_congelamento as g


def _git(raiz: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=raiz, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture()
def raiz(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "Fulano Teste")
    _git(tmp_path, "config", "user.email", "fulano@exemplo.org")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "a.txt").write_text("a")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "primeiro assunto")

    out = tmp_path / "output"
    (out / "comparacao_escalas").mkdir(parents=True)
    (out / "comparacao_escalas" / "x.csv").write_bytes(b"a,b\n1,2\n")
    (out / "comparacao_escalas" / "resumo.txt").write_text("resumo")
    for nome in ("ablacao_v4", "ablacao_v4_escala10"):
        (out / nome).mkdir()
        (out / nome / "metricas_c1_c7.csv").write_text(nome)
    (out / "logs").mkdir()
    (out / "logs" / "m1.txt").write_bytes(b"\xff\xfel\x00o\x00")  # UTF-16, bytes brutos
    (out / "logs" / "ablacao_escala10.txt1=1").write_text("duplicada")
    (out / "logs" / "outro.txt9").write_text("x")
    for nome in g.PASTAS_FILTRADAS:
        (out / nome).mkdir()
        (out / nome / "FILTRO.json").write_text("{}")
    for nome, n in (("dataset_producao_v4", 3), ("piloto_escala10", 1), ("_m1_entrada_escala1", 2)):
        (out / nome).mkdir()
        for i in range(n):
            (out / nome / f"r{i}.h5").write_bytes(b"h5")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "registro_previo_escala_fundo.md").write_text("registro")
    (tmp_path / "docs" / g.ARQUIVOS_DOCS[1].split("/")[1]).write_bytes(b"xlsx")
    return tmp_path


def _commits(raiz: Path) -> dict[str, str]:
    return {"unico": _git(raiz, "rev-parse", "--short", "HEAD")}


def test_sha256_conhecido(tmp_path: Path) -> None:
    arq = tmp_path / "f.bin"
    arq.write_bytes(b"abc")
    assert g.sha256_arquivo(arq) == hashlib.sha256(b"abc").hexdigest()


def test_glob_e_arquivo_ausente_como_null(raiz: Path) -> None:
    (raiz / "output" / "comparacao_escalas" / "resumo.txt").unlink()
    (raiz / "output" / g.PASTAS_FILTRADAS[0] / "FILTRO.json").unlink()
    sha, _ = g.coletar_hashes(raiz)
    assert sha["output/comparacao_escalas/x.csv"] == hashlib.sha256(b"a,b\n1,2\n").hexdigest()
    assert sha["output/comparacao_escalas/resumo.txt"] is None
    assert sha[f"output/{g.PASTAS_FILTRADAS[0]}/FILTRO.json"] is None
    assert sha["output/ablacao_v4/metricas_c1_c7.csv"] and sha["output/ablacao_v4_escala10/metricas_c1_c7.csv"]
    assert sha["output/logs/m1.txt"] == hashlib.sha256(b"\xff\xfel\x00o\x00").hexdigest()
    assert sha[f"docs/{g.ARQUIVOS_DOCS[1].split('/')[1]}"] == hashlib.sha256(b"xlsx").hexdigest()


def test_ignorados_listados_com_sha_e_nota_sem_entrar_no_hash_regular(raiz: Path) -> None:
    sha, ign = g.coletar_hashes(raiz)
    chave = "output/logs/ablacao_escala10.txt1=1"
    assert chave not in sha and ign[chave]["sha256"] == hashlib.sha256(b"duplicada").hexdigest()
    assert ign[chave]["nota"].startswith("execução duplicada da ablação ×10 (todos os Δt) em 28/10")
    assert ign["output/logs/outro.txt9"]["nota"] == g._NOTA_IGNORADO_PADRAO
    assert (raiz / chave).read_text() == "duplicada"  # não apagado nem renomeado


def test_contagem_h5_por_pasta(raiz: Path) -> None:
    c = g.contar_h5(raiz)
    assert c == {"output/_m1_entrada_escala1": 2, "output/dataset_producao_v4": 3, "output/piloto_escala10": 1}


def test_git_dirty_lista_porcelain_e_ignora_claude(raiz: Path) -> None:
    assert g.coletar_git(raiz, _commits(raiz))["git_dirty"] is True  # output/ e docs/ ainda não rastreados
    _git(raiz, "add", "-A")
    _git(raiz, "commit", "-q", "-m", "tudo")
    limpo = g.coletar_git(raiz, _commits(raiz))
    assert limpo["git_dirty"] is False and limpo["git_status_porcelain"] == []
    (raiz / ".claude").mkdir()
    (raiz / ".claude" / "x").write_text("x")
    (raiz / "novo.py").write_text("x")
    sujo = g.coletar_git(raiz, _commits(raiz))
    assert sujo["git_status_porcelain"] == ["?? novo.py"]


def test_commits_de_referencia_com_hash_completo_e_assunto(raiz: Path) -> None:
    info = g.coletar_git(raiz, _commits(raiz))["commits_referencia"]["unico"]
    assert len(info["hash"]) == 40 and info["assunto"] == "primeiro assunto"
    with pytest.raises(subprocess.CalledProcessError):
        g.coletar_git(raiz, {"x": "deadbee"})


def test_montar_tem_campos_notas_e_nenhum_nome_ou_email(raiz: Path) -> None:
    meta = g.montar_metadata(raiz, _commits(raiz))
    assert {"data_utc", "data_local", "git", "ambiente", "escalas", "seeds", "contagem_h5", "sha256_arquivos",
            "ignorados", "notas"} <= set(meta)
    assert meta["escalas"] == [1, 10, 100] and meta["seeds"]["comparacao_entre_escalas"] == [1, 2]
    assert set(meta["notas"]) == {"a", "b", "c"} and "hard links" in meta["notas"]["a"]
    assert {"python", "pacotes"} <= set(meta["ambiente"]) and set(meta["ambiente"]["pacotes"]) == set(g.PACOTES)
    texto = json.dumps(meta, ensure_ascii=False)
    assert "@" not in texto and "Fulano" not in texto and "fulano" not in texto


def test_main_grava_json_e_recusa_destino_existente(raiz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g, "COMMITS_REFERENCIA", _commits(raiz))
    g.main(["--raiz", str(raiz)])
    destino = raiz / "METADATA.json"
    assert json.loads(destino.read_text(encoding="utf-8"))["git"]["head"]
    antes = destino.read_bytes()
    with pytest.raises(SystemExit, match="já existe"):
        g.main(["--raiz", str(raiz)])
    assert destino.read_bytes() == antes and not list(raiz.glob(".tmp_*"))


def test_excecao_na_escrita_nao_deixa_tmp_nem_destino(raiz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def falha(self, *a, **k):  # noqa: ANN001
        raise OSError("disco cheio simulado")

    monkeypatch.setattr(Path, "write_text", falha)
    with pytest.raises(OSError, match="disco cheio"):
        g.gravar({"a": 1}, raiz / "METADATA.json")
    assert not (raiz / "METADATA.json").exists() and not list(raiz.glob(".tmp_*"))


def test_leitura_nao_altera_entradas(raiz: Path) -> None:
    def arvore() -> dict[str, str]:
        return {str(p.relative_to(raiz)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(raiz.rglob("*")) if p.is_file() and ".git" not in p.parts}

    antes = arvore()
    g.montar_metadata(raiz, _commits(raiz))
    assert arvore() == antes
