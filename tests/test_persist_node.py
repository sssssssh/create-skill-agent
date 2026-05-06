from pathlib import Path

from create_skill_agent.nodes.persist import persist


def test_persist_writes_files(tmp_path):
    state = {
        "output_dir": str(tmp_path),
        "intent": {"name": "demo-skill"},
        "skill_files": {
            "SKILL.md": "hello",
            "scripts/run.py": "print('x')\n",
        },
    }
    out = persist(state)
    assert out["persist_error"] is None
    assert len(out["persisted_paths"]) == 2
    assert (tmp_path / "demo-skill" / "SKILL.md").read_text() == "hello"
    assert (tmp_path / "demo-skill" / "scripts" / "run.py").read_text() == "print('x')\n"


def test_persist_skips_when_no_output_dir():
    out = persist(
        {
            "output_dir": None,
            "intent": {"name": "x"},
            "skill_files": {"SKILL.md": "y"},
        }
    )
    assert out["persisted_paths"] == []
    assert out["persist_error"] is None


def test_persist_handles_oserror(tmp_path, monkeypatch):
    state = {
        "output_dir": str(tmp_path),
        "intent": {"name": "demo"},
        "skill_files": {"SKILL.md": "x"},
    }

    def boom(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", boom)
    out = persist(state)
    assert "disk full" in (out["persist_error"] or "")


def test_persist_falls_back_when_intent_missing_name(tmp_path):
    state = {
        "output_dir": str(tmp_path),
        "intent": {},
        "skill_files": {"SKILL.md": "x"},
    }
    out = persist(state)
    assert out["persist_error"] is None
    assert (tmp_path / "unnamed-skill" / "SKILL.md").read_text() == "x"
