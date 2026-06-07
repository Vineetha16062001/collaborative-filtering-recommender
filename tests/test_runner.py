"""Runner smoke."""

from __future__ import annotations

from pathlib import Path

from cfr.runner import run


def test_runner_smoke_lite(tmp_path: Path) -> None:
    s = run(
        tmp_path / "out",
        n_users=80,
        n_items=200,
        n_interactions=2000,
        ks=(5,),
        n_test_users=20,
        skip_heavy=True,
        seed=1,
    )
    assert s["n_interactions"] > 0
    assert (tmp_path / "out" / "summary.json").exists()
