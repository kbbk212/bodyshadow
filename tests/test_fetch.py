"""fetch_data against a local HTTP server — no network in CI."""

import hashlib
import http.server
import threading
from functools import partial

import pytest

from bodyshadow.io import fetch


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a, **k: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_sha256_mismatch_fails_and_leaves_no_file(server, tmp_path):
    root, base = server
    (root / "a.bin").write_bytes(b"hello")
    dest = tmp_path / "out" / "a.bin"
    with pytest.raises(fetch.FetchError, match="sha256"):
        fetch.download(f"{base}/a.bin", dest, sha256="0" * 64)
    assert not dest.exists() and not dest.with_name("a.bin.part").exists()


def test_download_verifies_size_and_hash(server, tmp_path):
    root, base = server
    data = b"x" * 5000
    (root / "b.bin").write_bytes(data)
    dest = tmp_path / "out" / "b.bin"
    digest = fetch.download(
        f"{base}/b.bin", dest, size=len(data), sha256=hashlib.sha256(data).hexdigest()
    )
    assert dest.read_bytes() == data and digest == hashlib.sha256(data).hexdigest()


def test_resume_skips_complete_files(server, tmp_path):
    root, base = server
    data = b"zip-bytes" * 100
    (root / "raw").mkdir()
    (root / "raw" / "1.jsonl.zip").write_bytes(data)
    entry = {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    pose_root = tmp_path / "bodypose"
    first = fetch.fetch_manifest_file(
        "raw/1.jsonl.zip", entry, base, pose_root, verify_existing=True
    )
    second = fetch.fetch_manifest_file(
        "raw/1.jsonl.zip", entry, base, pose_root, verify_existing=True
    )
    assert first.status == "downloaded" and second.status == "skipped"


def test_lfs_pointer_followed_and_verified(server, tmp_path):
    root, base = server
    content = b'{"frame": 1}\n' * 50
    oid = hashlib.sha256(content).hexdigest()
    (root / "raw" / "matches").mkdir(parents=True)
    (root / "lfs" / "matches").mkdir(parents=True)
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(content)}\n".encode()
    (root / "raw" / "matches" / "t.jsonl").write_bytes(pointer)
    (root / "lfs" / "matches" / "t.jsonl").write_bytes(content)
    rec = fetch.fetch_repo_file(
        "matches/t.jsonl",
        "unused-for-lfs",
        f"{base}/raw",
        f"{base}/lfs",
        tmp_path / "mirror",
        False,
    )
    assert (
        rec.verified_by == "lfs_sha256"
        and (tmp_path / "mirror" / "matches" / "t.jsonl").read_bytes() == content
    )


def test_plain_file_verified_by_git_blob_sha(server, tmp_path):
    root, base = server
    (root / "raw").mkdir()
    (root / "raw" / "m.json").write_bytes(b"[]")
    good = fetch.git_blob_sha1(b"[]")
    rec = fetch.fetch_repo_file(
        "m.json", good, f"{base}/raw", f"{base}/lfs", tmp_path / "mirror", False
    )
    assert rec.verified_by == "git_sha1"
    with pytest.raises(fetch.FetchError, match="git sha1"):
        fetch.fetch_repo_file(
            "m.json", "0" * 40, f"{base}/raw", f"{base}/lfs", tmp_path / "m2", False
        )


def test_git_blob_sha1_matches_git():
    assert fetch.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_parse_lfs_pointer():
    assert fetch.parse_lfs_pointer(b'{"not": "a pointer"}') is None
    p = fetch.parse_lfs_pointer(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:ab12\nsize 7\n"
    )
    assert p == fetch.LfsPointer("ab12", 7)


def test_select_files_filters_matches_and_tracking():
    files = [("matches.json", "s"), ("matches/1/1_match.json", "s"), ("matches/1/1_tracking_extrapolated.jsonl", "s"),
             ("matches/2/2_match.json", "s"), ("bodypose/MANIFEST.json", "s")]  # fmt: skip
    out = [f for f, _ in fetch.select_files(files, {1}, include_tracking=False)]
    assert out == ["matches.json", "matches/1/1_match.json", "bodypose/MANIFEST.json"]
