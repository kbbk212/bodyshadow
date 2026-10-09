"""Packed per-cell hit masks, so the 5b sweep re-weights without a single ray test.

`V` is linear in the per-cell weights `q (1 - s)` once the blocked sets are known, and the blocked
sets do not depend on the aim prior, the keeper or the location term. So for every non-culled
defender-frame the store keeps the measured, canonical and size-matched hit masks (`np.packbits`,
232 B each on a 74 x 25 grid) and per frame the scene's cell counts `c`, the ball and the keeper;
`recompute_dv` then re-evaluates the counterfactual for any `q`, `s`, `base`.

One `.npz` per sequence beside that sequence's Parquet chunk of the stage
(`{stage}/match_id=N/seq-XXXXXX.npz`), so `--force` clears both together and `scan` (which reads
`*.parquet`) never sees it. Written to a temporary name then renamed; never loaded whole.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bodyshadow.runtime import checkpoint as ck
from bodyshadow.value.counterfactual import scene_values


@dataclass(frozen=True)
class HitsChunk:
    match_id: int
    sequence_id: int
    n_cells: int
    frames: np.ndarray  # (F,) int32, shooting-zone frames of the sequence
    ball: np.ndarray  # (F, 3) float32
    keeper: np.ndarray  # (F, 2) float32, NaN = no keeper
    c: np.ndarray  # (F, R) uint8
    row_frame: np.ndarray  # (N,) int32 index into `frames`
    player_id: np.ndarray  # (N,) int32
    H: np.ndarray  # (N, ceil(R / 8)) uint8 packed
    G: np.ndarray
    Gs: np.ndarray

    def unpack(self, name: str) -> np.ndarray:
        """`(N, R)` bool of one packed mask."""
        packed = getattr(self, name)
        return np.unpackbits(packed, axis=1, count=self.n_cells).astype(bool)


def store_path(root: Path, stage: str, match_id: int, sequence_id: int) -> Path:
    return ck.chunk_path(root, stage, match_id, sequence_id).with_suffix(".npz")


class ChunkBuilder:
    """Accumulates one sequence's frames, then writes them as one `.npz`."""

    def __init__(self, match_id: int, sequence_id: int, n_cells: int):
        self.match_id, self.sequence_id, self.n_cells = match_id, sequence_id, n_cells
        self.frames: list[int] = []
        self.ball: list[np.ndarray] = []
        self.keeper: list[np.ndarray] = []
        self.c: list[np.ndarray] = []
        self.rows: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []

    def add_frame(self, frame: int, ball, keeper, c, player_ids, H, G, Gs, keep) -> None:
        """`H, G, Gs (R, D)` bool; `keep (D,)` the rows worth storing (not culled, no contact)."""
        f = len(self.frames)
        self.frames.append(int(frame))
        self.ball.append(np.asarray(ball, np.float32))
        k = np.full(2, np.nan, np.float32) if keeper is None else np.asarray(keeper, np.float32)
        self.keeper.append(k)
        self.c.append(np.asarray(c, np.uint8))
        for d in np.flatnonzero(keep):
            self.rows.append((f, int(player_ids[d]), H[:, d], G[:, d], Gs[:, d]))

    def build(self) -> HitsChunk:
        R = self.n_cells
        nb = (R + 7) // 8

        def packed(i: int) -> np.ndarray:
            if not self.rows:
                return np.zeros((0, nb), np.uint8)
            return np.packbits(np.stack([r[i] for r in self.rows]), axis=1)

        return HitsChunk(
            match_id=self.match_id,
            sequence_id=self.sequence_id,
            n_cells=R,
            frames=np.asarray(self.frames, np.int32),
            ball=np.asarray(self.ball, np.float32).reshape(-1, 3),
            keeper=np.asarray(self.keeper, np.float32).reshape(-1, 2),
            c=np.asarray(self.c, np.uint8).reshape(-1, R),
            row_frame=np.asarray([r[0] for r in self.rows], np.int32),
            player_id=np.asarray([r[1] for r in self.rows], np.int32),
            H=packed(2),
            G=packed(3),
            Gs=packed(4),
        )


def write_chunk(chunk: HitsChunk, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        meta=np.array([chunk.match_id, chunk.sequence_id, chunk.n_cells], np.int64),
        frames=chunk.frames, ball=chunk.ball, keeper=chunk.keeper, c=chunk.c,
        row_frame=chunk.row_frame, player_id=chunk.player_id, H=chunk.H, G=chunk.G, Gs=chunk.Gs,
    )  # fmt: skip
    os.replace(tmp, path)


def read_chunk(path: Path) -> HitsChunk:
    with np.load(path) as z:
        mid, sid, R = (int(v) for v in z["meta"])
        return HitsChunk(
            match_id=mid, sequence_id=sid, n_cells=R, frames=z["frames"], ball=z["ball"],
            keeper=z["keeper"], c=z["c"], row_frame=z["row_frame"], player_id=z["player_id"],
            H=z["H"], G=z["G"], Gs=z["Gs"],
        )  # fmt: skip


def iter_chunks(root: Path, stage: str, match_ids: list[int] | None = None):
    base = ck.stage_dir(root, stage)
    dirs = (
        sorted(base.glob("match_id=*"))
        if match_ids is None
        else [base / f"match_id={m}" for m in match_ids]
    )
    for d in dirs:
        for path in sorted(d.glob("seq-*.npz")):
            if not path.name.endswith(".part.npz"):
                yield read_chunk(path)


def recompute_dv(
    chunk: HitsChunk, q: np.ndarray, s: np.ndarray, base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`(dV, dV_posture)` per stored row for new per-frame `q (F, R)`, `s (F, R)`, `base (F,)`.

    Same algebra as `counterfactual_frame`, no ray tests. Rows not in the store (culled) are 0.
    """
    n = chunk.row_frame.size
    dv, dv_posture = np.zeros(n, np.float32), np.zeros(n, np.float32)
    if n == 0:
        return dv, dv_posture
    H, G, Gs = chunk.unpack("H"), chunk.unpack("G"), chunk.unpack("Gs")
    for f in np.unique(chunk.row_frame):
        rows = np.flatnonzero(chunk.row_frame == f)
        c = chunk.c[f]
        v_meas, v_cf = scene_values(q[f], s[f], float(base[f]), c, H[rows].T, G[rows].T)
        _, v_size = scene_values(q[f], s[f], float(base[f]), c, H[rows].T, Gs[rows].T)
        dv[rows] = v_cf - v_meas
        dv_posture[rows] = v_size - v_meas
    return dv, dv_posture
