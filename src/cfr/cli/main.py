"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from cfr.runner import run

app = typer.Typer(no_args_is_help=True, help="Collaborative-filtering recommender benchmark.")
console = Console()


@app.command()
def info() -> None:
    console.print("collaborative-filtering-recommender: see `cfr bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_users: int = typer.Option(18_500),
    n_items: int = typer.Option(4_600),
    n_interactions: int = typer.Option(1_200_000),
    skip_heavy: bool = typer.Option(False),
    seed: int = typer.Option(19),
) -> None:
    res = run(
        out_dir,
        n_users=n_users,
        n_items=n_items,
        n_interactions=n_interactions,
        skip_heavy=skip_heavy,
        seed=seed,
    )
    rows = cast(list[dict[str, Any]], res["results"])
    n_models = len({str(r["model"]) for r in rows})
    console.print_json(
        json.dumps({"n_interactions": res["n_interactions"], "n_models": n_models}, default=str)
    )


if __name__ == "__main__":
    app()
