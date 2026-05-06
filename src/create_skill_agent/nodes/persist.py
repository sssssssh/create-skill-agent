"""Persist node: optionally write skill files to disk.

When `output_dir` is unset, the node is a no-op for the filesystem; the
final state still carries `skill_files` so the API caller can read them.
"""

from __future__ import annotations

from pathlib import Path

from create_skill_agent.state import State


def persist(state: State) -> dict:
    output_dir = state.get("output_dir")
    if not output_dir:
        return {"persisted_paths": [], "persist_error": None}

    intent = state.get("intent") or {}
    name = intent.get("name") or "unnamed-skill"
    skill_files = state.get("skill_files") or {}
    paths: list[str] = []
    err: str | None = None

    try:
        root = Path(output_dir) / name
        for rel, content in skill_files.items():
            full = root / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content)
            paths.append(str(full.resolve()))
    except OSError as e:
        err = f"{type(e).__name__}: {e}"

    return {"persisted_paths": paths, "persist_error": err}
