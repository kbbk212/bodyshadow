"""End-to-end demo on synthetic data: `make demo`.

Stub until phase 8b, which wires every pipeline stage in order. It already takes the final CLI
shape so the Makefile and CI never change.
"""

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    clean: Annotated[
        bool, typer.Option("--clean", help="Remove demo outputs instead of running.")
    ] = False,
) -> None:
    action = "demo-clean" if clean else "demo"
    typer.echo(f"TODO(phase 8b): {action} with {config.as_posix()} - no stages wired yet.")


if __name__ == "__main__":
    app()
