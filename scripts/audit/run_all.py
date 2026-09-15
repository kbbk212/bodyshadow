"""Run every Phase 0 audit script, the smoke plot and the report, in order.

    uv run python -m scripts.audit.run_all --config configs/paths.yaml

Needs the raw data (scripts/fetch_data.py) and its Parquet (scripts/convert_match.py). Stops at the
first script that cannot answer its question.
"""

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False)
STEPS = [
    "scripts.audit.q00_inventory",
    "scripts.audit.q01_pose",
    "scripts.audit.q02_ball_z",
    "scripts.audit.q03_tracking_overlap",
    "scripts.audit.kloppy_check",
    "scripts.audit.q04_completeness",
    "scripts.audit.q05_event_sync",
    "scripts.audit.q06_counts",
    "scripts.audit.q07_physical_join",
    "scripts.audit.q08_joint_error",
    "scripts.audit.q09_ids",
    "scripts.audit.q10_pose_coverage",
    "scripts.audit.q11_z_datum",
    "scripts.audit.q12_throughput",
    "scripts.smoke_plot",
    "scripts.audit.render_report",
]


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    for module in STEPS:
        typer.echo(f"--- {module}")
        result = subprocess.run(
            [sys.executable, "-m", module, "--config", str(config)], check=False
        )
        if result.returncode != 0:
            raise typer.Exit(result.returncode)


if __name__ == "__main__":
    app()
