"""Pass-lane geometry: where a defender stands relative to the ball -> receiver line (phase 4a).

The lane is the horizontal segment from the ball `B` at release to the intended receiver `R` at
release, with unit direction `u`, length `l` and lateral axis `n = z_hat x u`. For each defender:

    along     = (p - B).u / l          fraction along the lane
    perp_dist = |(p - B).n|            perpendicular distance, or distance to the nearer endpoint
    side      = sign((p - B).n)        which side of the lane
    margin_s  = t_ball - t_def         can the defender reach the line before the ball?
    closing   = -v.(side * n)          velocity component toward the line

Every quantity here comes from the **tracked 2D position**, never from pose: the baseline model
must be reproducible without any body data, and `test_baseline_columns_have_no_pose_dependency`
holds it to that. `reaction_s`, `reach_m` and `v_max_mps` are declared constants in
`configs/passblock.yaml`, not fitted values.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config

UP = np.array([0.0, 0.0, 1.0], dtype=np.float32)
ALONG_MARGIN = 0.05  # defenders just behind the ball or just past the receiver still count
SENTINEL_PERP_M = 30.0  # padding row for a pass with fewer than k lane defenders
EPS_LEN_M = 1e-3


@dataclass(frozen=True)
class Lane:
    """One pass lane in the normalised frame (the attacking team attacks toward +x)."""

    ball: np.ndarray  # (2,) float32, at release
    receiver: np.ndarray  # (2,) float32, at release
    u: np.ndarray  # (2,) unit, ball -> receiver
    n: np.ndarray  # (2,) unit, lateral (z_hat x u)
    length: float
    v_pass: float

    @classmethod
    def between(cls, ball: np.ndarray, receiver: np.ndarray, v_pass: float) -> "Lane":
        ball = np.asarray(ball, dtype=np.float32).reshape(2)
        receiver = np.asarray(receiver, dtype=np.float32).reshape(2)
        v = receiver - ball
        length = float(np.linalg.norm(v))
        if length < EPS_LEN_M:
            raise ValueError("degenerate pass lane: the receiver is at the ball")
        u = (v / length).astype(np.float32)
        return cls(
            ball=ball,
            receiver=receiver,
            u=u,
            n=np.array([-u[1], u[0]], dtype=np.float32),  # z_hat x u in the plane
            length=length,
            v_pass=float(v_pass),
        )

    @property
    def direction3(self) -> np.ndarray:
        """The lane direction as a 3-vector, for `projected_width`."""
        return np.array([self.u[0], self.u[1], 0.0], dtype=np.float32)


def lane_features(
    lane: Lane, def_xy: np.ndarray, def_v: np.ndarray, player_ids: np.ndarray, cfg: Config
) -> pl.DataFrame:
    """One row per defender: the pose-independent lane geometry.

    `def_xy` `(D, 2)` positions and `def_v` `(D, 2)` velocities (m/s) in the same normalised frame
    as the lane. Defenders outside `along in [-0.05, 1.05]` are kept with their endpoint distance —
    filtering happens in the slot selection, so the funnel stays visible.
    """
    pb = cfg.passblock
    xy = np.asarray(def_xy, dtype=np.float32).reshape(-1, 2)
    vel = np.asarray(def_v, dtype=np.float32).reshape(-1, 2)
    rel = xy - lane.ball
    along = (rel @ lane.u) / lane.length
    signed = rel @ lane.n
    side = np.sign(signed).astype(np.float32)

    on_segment = (along >= 0.0) & (along <= 1.0)
    to_ball = np.linalg.norm(rel, axis=1)
    to_receiver = np.linalg.norm(xy - lane.receiver, axis=1)
    perp = np.where(on_segment, np.abs(signed), np.minimum(to_ball, to_receiver)).astype(np.float32)

    with np.errstate(invalid="ignore", divide="ignore"):
        t_ball = np.clip(along, 0.0, 1.0) * lane.length / lane.v_pass
    t_def = float(pb.reaction_s) + np.maximum(perp - float(pb.reach_m), 0.0) / float(pb.v_max_mps)
    closing = -np.einsum("dk,dk->d", vel, side[:, None] * lane.n[None, :])

    return pl.DataFrame(
        {
            "player_id": pl.Series(np.asarray(player_ids, dtype=np.int32)),
            "along": pl.Series(along.astype(np.float32)),
            "perp_dist_m": pl.Series(perp),
            "side": pl.Series(side.astype(np.int8)),
            "t_ball_s": pl.Series(t_ball.astype(np.float32)).fill_nan(None),
            "t_def_s": pl.Series(t_def.astype(np.float32)),
            "margin_s": pl.Series((t_ball - t_def).astype(np.float32)).fill_nan(None),
            "closing_mps": pl.Series(closing.astype(np.float32)).fill_nan(None),
            "in_lane": pl.Series(
                ((along >= -ALONG_MARGIN) & (along <= 1.0 + ALONG_MARGIN)).astype(bool)
            ),
        }
    )


def select_slots(features: pl.DataFrame, k: int) -> pl.DataFrame:
    """The `k` defenders with `along in [0, 1]` and the smallest `perp_dist`, in slot order.

    Ordering is by `perp_dist_m` alone — never by anything that touches pose — so the baseline and
    the body-aware model see identical defenders in identical slots. `player_id` breaks ties, so
    the order is deterministic. A pass with fewer than `k` lane defenders is padded with sentinel
    rows (`player_id = -1`, `perp_dist = SENTINEL_PERP_M`, every other column null), which carry
    whatever columns the input had: the caller may pass lane features alone or lane plus body.
    """
    on_lane = features.filter(
        (pl.col("along") >= 0.0) & (pl.col("along") <= 1.0) & pl.col("perp_dist_m").is_not_null()
    ).sort("perp_dist_m", "player_id")
    chosen = on_lane.head(k).with_columns(
        pl.int_range(pl.len(), dtype=pl.Int8).alias("slot"),
        pl.lit(False).alias("padded"),
    )
    if chosen.height == k:
        return chosen
    pad = sentinel_rows(chosen, k - chosen.height).with_columns(
        pl.int_range(chosen.height, k, dtype=pl.Int8).alias("slot")
    )
    return pl.concat([chosen, pad], how="vertical")


SENTINEL_DEFAULTS: dict[str, object] = {
    "player_id": -1,
    "perp_dist_m": SENTINEL_PERP_M,
    "side": 0,
    "in_lane": False,
    "body_usable": False,
    "padded": True,
}


def sentinel_rows(like: pl.DataFrame, n: int) -> pl.DataFrame:
    """`n` padding rows shaped like `like`: an absent defender, infinitely far from the lane."""
    data = {}
    for name, dtype in like.schema.items():
        if name == "slot":
            data[name] = pl.Series([None] * n, dtype=dtype)
        elif name in SENTINEL_DEFAULTS:
            data[name] = pl.Series([SENTINEL_DEFAULTS[name]] * n, dtype=dtype)
        else:
            data[name] = pl.Series([None] * n, dtype=dtype)
    return pl.DataFrame(data)


def pressure(xy: np.ndarray, point: np.ndarray) -> float:
    """Distance from `point` to the nearest of `xy` — pressure on the passer or the receiver."""
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    if xy.size == 0:
        return float("nan")
    return float(np.min(np.linalg.norm(xy - np.asarray(point, dtype=np.float32), axis=1)))
