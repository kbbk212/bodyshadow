"""Mirror the SkillCorner open data into `raw_root`, verified and resumable.

- Repo files: listed with the GitHub tree API; each is downloaded from `raw.githubusercontent.com`
  and verified against its git blob sha1. Files stored in Git LFS come back as a pointer; the
  pointer's `oid sha256` and `size` are then used to download the real bytes from the LFS media
  host and verify them.
- Pose files: `bodypose/MANIFEST.json` names the Hugging Face `base_url` and each file's sha256 and
  size; each zip is downloaded and verified against it.

Every download streams to `<dest>.part` and is renamed into place only after verification (a
killed process never leaves a "done" file). Existing files with the expected size and hash are
skipped. Stdlib only — no extra dependency for a one-off transfer.
"""

import hashlib
import json
import os
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

LFS_PREFIX = b"version https://git-lfs.github.com/spec/"
CHUNK = 1 << 20
USER_AGENT = "bodyshadow-fetch/0.1"


class FetchError(RuntimeError):
    """Download failed or the bytes did not match the expected size/hash."""


@dataclass(frozen=True)
class LfsPointer:
    oid_sha256: str
    size: int


@dataclass
class FetchRecord:
    path: str
    url: str
    bytes: int
    sha256: str
    verified_by: str  # git_sha1 | lfs_sha256 | manifest_sha256
    status: str  # downloaded | skipped
    fetched_at: str


def git_blob_sha1(data: bytes) -> str:
    """The sha git assigns a blob: sha1(b"blob <size>\\0" + data)."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def parse_lfs_pointer(data: bytes) -> LfsPointer | None:
    """Parse a Git LFS pointer file; None if `data` is not one."""
    if not data.startswith(LFS_PREFIX) or len(data) > 1024:
        return None
    fields = dict(line.split(" ", 1) for line in data.decode("ascii").splitlines() if " " in line)
    oid = fields.get("oid", "")
    if not oid.startswith("sha256:") or "size" not in fields:
        raise FetchError(f"malformed LFS pointer: {data[:200]!r}")
    return LfsPointer(oid_sha256=oid.split(":", 1)[1], size=int(fields["size"]))


def _open(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_bytes(url: str, timeout: float = 60.0) -> bytes:
    """Small in-memory GET (tree listing, manifests, pointer files)."""
    try:
        with _open(url, timeout) as resp:
            return resp.read()
    except OSError as exc:
        raise FetchError(f"GET {url} failed: {exc}") from exc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(
    url: str,
    dest: Path,
    *,
    size: int | None = None,
    sha256: str | None = None,
    timeout: float = 120.0,
    progress: Callable[[int, int | None], None] | None = None,
) -> str:
    """Stream `url` to `dest` via `dest.part`, verifying size/sha256 before the rename.

    Returns the sha256 of the written file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    n = 0
    try:
        with _open(url, timeout) as resp, part.open("wb") as out:
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                h.update(chunk)
                n += len(chunk)
                if progress:
                    progress(n, size)
            out.flush()
            os.fsync(out.fileno())
    except OSError as exc:
        raise FetchError(f"download {url} failed after {n} bytes: {exc}") from exc
    digest = h.hexdigest()
    if size is not None and n != size:
        part.unlink(missing_ok=True)
        raise FetchError(f"{dest.name}: size {n} != expected {size}")
    if sha256 is not None and digest != sha256:
        part.unlink(missing_ok=True)
        raise FetchError(f"{dest.name}: sha256 {digest} != expected {sha256}")
    os.replace(part, dest)
    return digest


def _already_have(dest: Path, size: int, sha256: str, verify: bool) -> bool:
    """True if `dest` is complete: right size, and (when `verify`) the right hash."""
    if not dest.exists() or dest.stat().st_size != size:
        return False
    return not verify or sha256_file(dest) == sha256


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def fetch_repo_file(
    rel_path: str, git_sha: str, raw_base: str, lfs_base: str, root: Path, verify_existing: bool
) -> FetchRecord:
    """One file under the repo's `data/` directory (`rel_path` is relative to `data/`)."""
    dest = root / rel_path
    raw_url = f"{raw_base}/{rel_path}"
    head = fetch_bytes(raw_url)
    pointer = parse_lfs_pointer(head)

    if pointer is None:  # an ordinary git blob: the raw response is the file
        actual = git_blob_sha1(head)
        if actual != git_sha:
            raise FetchError(f"{rel_path}: git sha1 {actual} != tree sha {git_sha}")
        if dest.exists() and dest.read_bytes() == head:
            status = "skipped"
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(head)
            os.replace(part, dest)
            status = "downloaded"
        return FetchRecord(
            rel_path, raw_url, len(head), hashlib.sha256(head).hexdigest(), "git_sha1",
            status, _now(),
        )  # fmt: skip

    lfs_url = f"{lfs_base}/{rel_path}"
    if _already_have(dest, pointer.size, pointer.oid_sha256, verify_existing):
        return FetchRecord(
            rel_path, lfs_url, pointer.size, pointer.oid_sha256, "lfs_sha256", "skipped", _now()
        )
    digest = download(lfs_url, dest, size=pointer.size, sha256=pointer.oid_sha256)
    return FetchRecord(rel_path, lfs_url, pointer.size, digest, "lfs_sha256", "downloaded", _now())


def fetch_manifest_file(
    rel_in_manifest: str, entry: dict, base_url: str, pose_root: Path, verify_existing: bool
) -> FetchRecord:
    """One Hugging Face file named in the pose MANIFEST (e.g. `raw/1925299.jsonl.zip`)."""
    dest = pose_root / rel_in_manifest
    url = f"{base_url}/{rel_in_manifest}"
    size, sha = int(entry["size_bytes"]), entry["sha256"]
    rel = dest.relative_to(pose_root.parent).as_posix()
    if _already_have(dest, size, sha, verify_existing):
        return FetchRecord(rel, url, size, sha, "manifest_sha256", "skipped", _now())
    digest = download(url, dest, size=size, sha256=sha)
    return FetchRecord(rel, url, size, digest, "manifest_sha256", "downloaded", _now())


def list_repo_data_files(tree_api: str, data_prefix: str) -> list[tuple[str, str]]:
    """`(path relative to data/, git blob sha)` for every file under `data_prefix` in the repo."""
    tree = json.loads(fetch_bytes(tree_api))
    if tree.get("truncated"):
        raise FetchError("GitHub tree listing truncated; cannot enumerate files reliably")
    return [
        (e["path"][len(data_prefix) :], e["sha"])
        for e in tree["tree"]
        if e["type"] == "blob" and e["path"].startswith(data_prefix)
    ]


def select_files(
    files: list[tuple[str, str]], match_ids: set[int] | None, include_tracking: bool
) -> list[tuple[str, str]]:
    """Filter the repo listing by match id and whether to include the large tracking files."""
    out = []
    for rel, sha in files:
        parts = rel.split("/")
        if parts[0] == "matches" and len(parts) >= 3:
            if match_ids is not None and int(parts[1]) not in match_ids:
                continue
            if not include_tracking and rel.endswith("_tracking_extrapolated.jsonl"):
                continue
        out.append((rel, sha))
    return out


def write_fetch_log(root: Path, records: list[FetchRecord]) -> Path:
    """Merge records into `root/_FETCH.json` (latest record per path wins)."""
    log_path = root / "_FETCH.json"
    existing = {}
    if log_path.exists():
        existing = {r["path"]: r for r in json.loads(log_path.read_text(encoding="utf-8"))}
    for r in records:
        existing[r.path] = asdict(r)
    log_path.write_text(
        json.dumps(sorted(existing.values(), key=lambda r: r["path"]), indent=1), encoding="utf-8"
    )
    return log_path
