import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
SYNTHETIC = DATA / "synthetic"

# Paths real SkillCorner data would land at; probed even when data/ is empty (a clean clone).
PROBES = [
    "data/raw/match_1234/tracking.jsonl",
    "data/raw/match_1234/pose.parquet",
    "data/parquet/tracking/match_id=1234/part-0.parquet",
    "data/derived/occlusion/_SUCCESS.json",
    "data/anything.csv",
    "outputs/demo/timings.json",
    "notebooks/scratch.ipynb",
    "stray.parquet",
]
KEPT = ["data/.gitignore", "data/synthetic/raw/match_0001/tracking.parquet"]


def _in_git_repo() -> bool:
    if shutil.which("git") is None:
        return False
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=REPO, capture_output=True, text=True
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(not _in_git_repo(), reason="needs a git work tree")


def _ignored(rel_path: str) -> bool:
    # --no-index: judge by the ignore rules alone, even if the file were already tracked.
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", rel_path], cwd=REPO, capture_output=True
    )
    return result.returncode == 0


def test_no_data_files_tracked():
    on_disk = [
        p.relative_to(REPO).as_posix()
        for p in DATA.rglob("*")
        if p.is_file() and SYNTHETIC not in p.parents and p.name != ".gitignore"
    ]
    exposed = [p for p in on_disk + PROBES if not _ignored(p)]
    assert not exposed, f"not gitignored: {exposed}"

    tracked = subprocess.run(
        ["git", "ls-files", "data"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    leaked = [p for p in tracked if p != "data/.gitignore" and not p.startswith("data/synthetic/")]
    assert not leaked, f"tracked data files: {leaked}"


@pytest.mark.parametrize("rel_path", KEPT)
def test_synthetic_data_and_data_gitignore_are_not_ignored(rel_path):
    assert not _ignored(rel_path)


def _normalise(name: str) -> str:
    import re

    return re.sub(r"[-_.]+", "-", name).lower()


def test_notice_covers_lockfile():
    """Every locked package installed here has a row in NOTICE.md (regenerate with scripts/gen_notice.py)."""
    import re
    import tomllib
    from importlib import metadata

    locked = {
        _normalise(p["name"])
        for p in tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))["package"]
    }
    installed = {_normalise(d.metadata["Name"]) for d in metadata.distributions()}
    rows = re.findall(
        r"^\| ([^|]+?) \| [^|]+ \| [^|]+ \|$",
        (REPO / "NOTICE.md").read_text(encoding="utf-8"),
        re.M,
    )
    listed = {_normalise(r) for r in rows}
    missing = (locked & installed) - listed - {"bodyshadow"}
    assert not missing, f"NOTICE.md lacks {sorted(missing)}: regenerate it"


def test_no_unknown_or_gpu_vendor_licences():
    text = (REPO / "NOTICE.md").read_text(encoding="utf-8")
    assert "UNKNOWN" not in text
    assert "nvidia" not in text.lower()
