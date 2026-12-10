from evaluation import gate
from techdoc.embedding import vector_store


def test_gate_passes_with_the_shipped_tokenizer(capsys):
    assert gate.main() == 0
    assert "PASS" in capsys.readouterr().out


def test_gate_fails_when_the_tokenizer_is_broken(monkeypatch, capsys):
    monkeypatch.setattr(vector_store, "_tokenize", lambda text: text.lower().split())
    assert gate.main() == 1
    assert "FAIL" in capsys.readouterr().out
