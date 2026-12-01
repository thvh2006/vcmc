import os

from vcmc.config import load_env


def test_load_env_reads_only_anthropic_keys_and_never_overrides(tmp_path, monkeypatch):
    # setenv first so monkeypatch records the original state and restores it after the test
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OTHER_SECRET", "x")
    monkeypatch.delenv("OTHER_SECRET")
    p = tmp_path / ".env"
    p.write_text('# comment\nexport ANTHROPIC_API_KEY="sk-test-123"\nOTHER_SECRET=x\n')
    assert load_env(p) == ["ANTHROPIC_API_KEY"]
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test-123" and "OTHER_SECRET" not in os.environ
    monkeypatch.setenv("ANTHROPIC_API_KEY", "already-set")
    assert load_env(p) == [] and os.environ["ANTHROPIC_API_KEY"] == "already-set"


def test_missing_or_empty_env_is_harmless(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert load_env(tmp_path / "nope") == []
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=\n")
    assert load_env(tmp_path / ".env") == [] and not os.environ.get("ANTHROPIC_API_KEY")
