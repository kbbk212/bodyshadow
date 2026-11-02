"""Shared fixtures: a tiny match in the real SkillCorner open-data layout, and a config on tmp roots.

The fixture reproduces the quirks the real data has (pre-kick-off frames without a period, a
`__MACOSX` member in the pose zip, null joints, camera corners far off the pitch, CSV booleans as
"True"/"False", ids as "123.0") so the readers are tested against them without any real data.
"""

import csv
import json
import zipfile
from pathlib import Path

import pytest
import yaml

from bodyshadow.config import load_config
from bodyshadow.io.joints import JOINTS

REPO = Path(__file__).resolve().parents[1]
MATCH_ID = 900001
HOME, AWAY = 11, 22
PLAYERS = [  # (id, team, role)
    (101, HOME, "Goalkeeper"), (102, HOME, "Left Center Back"), (103, HOME, "Center Forward"),
    (201, AWAY, "Goalkeeper"), (202, AWAY, "Right Center Back"), (203, AWAY, "Left Winger"),
]  # fmt: skip
P2_START = 100  # period 2 starts at tracking frame 100

EVENT_COLS = [
    "event_id", "index", "match_id", "event_type", "event_subtype", "period", "frame_start",
    "frame_end", "player_id", "team_id", "phase_index", "x_start", "y_start", "x_end", "y_end",
    "end_type", "start_type", "game_interruption_before", "game_interruption_after",
    "pass_outcome", "player_targeted_id", "player_targeted_x_reception",
    "player_targeted_y_reception", "high_pass", "pass_distance", "pass_angle",
    "player_targeted_xpass_completion", "is_header", "one_touch", "lead_to_shot", "lead_to_goal",
    "fully_extrapolated", "is_pass_reception_matched",
]  # fmt: skip
ENGAGE_COLS = [
    "player_in_possession_id", "associated_player_possession_event_id", "force_backward",
    "beaten_by_possession", "beaten_by_movement", "stop_possession_danger",
    "reduce_possession_danger", "pressing_chain_end_type", "goal_side_start", "angle_of_engagement",
    "interplayer_distance_start", "duration", "targeted", "received", "dangerous",
]  # fmt: skip


def _pos(pid: int, frame: int) -> tuple[float, float]:
    return (pid % 100) * 3.0 - 6.0 + frame * 0.01, (1 if pid < 200 else -1) * (pid % 10) * 2.0


def write_raw_match(root: Path, match_id: int = MATCH_ID, n_frames: int = 200) -> Path:
    """Write matches.json + one match (tracking, events, phases, match.json, pose zip) under root."""
    mdir = root / "matches" / str(match_id)
    mdir.mkdir(parents=True, exist_ok=True)
    (root / "matches.json").write_text(json.dumps([{"id": match_id}]), encoding="utf-8")
    meta = {
        "id": match_id,
        "home_team": {"id": HOME}, "away_team": {"id": AWAY},
        "home_team_side": ["left_to_right", "right_to_left"],
        "pitch_length": 104, "pitch_width": 68,
        "match_periods": [
            {"period": 1, "start_frame": 10, "end_frame": P2_START - 1},
            {"period": 2, "start_frame": P2_START, "end_frame": n_frames - 1},
        ],
        "players": [
            {"id": pid, "team_id": team, "number": pid % 100, "trackable_object": pid * 10,
             "player_role": {"name": role, "acronym": role[:3].upper(), "position_group": "X"},
             "start_time": "00:00:00", "end_time": None}
            for pid, team, role in PLAYERS
        ],
    }  # fmt: skip
    (mdir / f"{match_id}_match.json").write_text(json.dumps(meta), encoding="utf-8")

    with (mdir / f"{match_id}_tracking_extrapolated.jsonl").open("w", encoding="utf-8") as fh:
        for f in range(n_frames):
            if f < 10:  # pre-kick-off: no period, no players (as in the real files)
                rec = {"frame": f, "timestamp": None, "period": None, "ball_data": {},
                       "possession": {}, "image_corners_projection": {}, "player_data": []}  # fmt: skip
            else:
                period = 1 if f < P2_START else 2
                rec = {
                    "frame": f, "timestamp": "00:00:00.00", "period": period,
                    "ball_data": {"x": f * 0.05, "y": 1.0, "z": 0.11, "is_detected": True},
                    "possession": {"player_id": 102, "group": "home team"},
                    "image_corners_projection": {
                        "x_top_left": -354.01, "y_top_left": 90.0, "x_top_right": 354.01,
                        "y_top_right": 90.0, "x_bottom_left": -20.0, "y_bottom_left": -34.0,
                        "x_bottom_right": 20.0, "y_bottom_right": -34.0,
                    },
                    "player_data": [
                        {"x": _pos(p, f)[0], "y": _pos(p, f)[1], "player_id": p, "is_detected": p != 203}
                        for p, _, _ in PLAYERS
                    ],
                }  # fmt: skip
            fh.write(json.dumps(rec) + "\n")

    events = [
        # a pass from 102 to 103 (successful), one to 203's side (unsuccessful), one offside
        ["8_0", 0, match_id, "player_possession", None, 1, 20, 24, "102.0", HOME, 0, 1.0, 2.0, 1.5, 2.0,
         "pass", "unknown", "throw_in_for", None, "successful", "103.0", 10.0, 3.0, "False", 9.0, 0.1,
         0.91, "False", "True", "False", "False", "False", "True"],
        ["8_1", 1, match_id, "player_possession", None, 1, 30, 33, "103.0", HOME, 0, 5.0, 3.0, 5.5, 3.0,
         "pass", "pass_reception", None, None, "unsuccessful", "102.0", 0.0, 1.0, None, 6.0, -0.3,
         0.7, "False", "False", "False", "False", "False", None],
        ["8_2", 2, match_id, "player_possession", None, 2, 120, 121, "202.0", AWAY, 1, -3.0, 1.0, -2.0, 1.0,
         "shot", "recovery", None, "goal_kick_for", None, None, None, None, None, None, None,
         None, "True", "False", "True", "False", "True", None],
        ["7_0", 3, match_id, "passing_option", None, 2, 125, 130, "203.0", AWAY, 1, None, None, None, None,
         None, None, None, None, None, None, None, None, None, None, None, None, None, None, "False",
         "False", None, None],
    ]  # fmt: skip
    events = [row + [None] * len(ENGAGE_COLS) for row in events]
    # 103 presses 202's possession (8_2); engagement fields live only on such rows
    events.append(
        ["9_0", 4, match_id, "on_ball_engagement", "pressure", 2, 120, 121, "103.0", HOME, 1, -2.5,
         1.0, -2.0, 1.0, None, None, None, None, None, None, None, None, None, None, None, None,
         None, None, None, None, "False", None, "202.0", "8_2", "True", "False", "False", "False", "True",
         "regain", "True", "-44.01", "3.32", "0.1", None, None, None]
    )  # fmt: skip
    with (mdir / f"{match_id}_dynamic_events.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(EVENT_COLS + ENGAGE_COLS)
        w.writerows([["" if v is None else v for v in row] for row in events])

    with (mdir / f"{match_id}_phases_of_play.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "match_id", "frame_start", "frame_end", "period", "team_in_possession_id",
                    "team_in_possession_phase_type", "team_out_of_possession_phase_type",
                    "team_possession_lead_to_shot", "team_possession_lead_to_goal",
                    "team_possession_loss_in_phase"])  # fmt: skip
        w.writerow(
            [0, match_id, 10, 60, 1, HOME, "build_up", "low_block", "False", "False", "True"]
        )
        w.writerow(
            [1, match_id, 110, 180, 2, AWAY, "create", "medium_block", "True", "False", "False"]
        )

    write_pose_zip(root / "bodypose" / "raw" / f"{match_id}.jsonl.zip", n_frames)
    return root


def write_pose_zip(path: Path, n_tracking_frames: int) -> None:
    """25 fps pose records; player 203 never has joints; 202 lacks joints on odd pose frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for pf in range(25, int(n_tracking_frames * 2.5)):
        f = pf / 2.5
        period = 1 if f < P2_START else 2
        players = []
        for pid, _, _ in PLAYERS:
            x, y = _pos(pid, f)
            has = pid != 203 and not (pid == 202 and pf % 2)
            joints = (
                {name: {"xyz": [x + 0.01 * (i % 3), y, 0.05 + 0.06 * i], "p90_mae_cm": 8.0 + i}
                 for i, name in enumerate(JOINTS)}
                if has else None
            )  # fmt: skip
            players.append(
                {"player_id": pid, "x": x, "y": y, "is_detected": pid != 203, "joints": joints}
            )
        lines.append(json.dumps({"frame": pf, "period": period,
                                 "ball_data": {"x": f * 0.05, "y": 1.0, "z": 0.11, "is_detected": True},
                                 "player_data": players}))  # fmt: skip
    data = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(path.name.removesuffix(".zip"), data)
        zf.writestr(
            f"__MACOSX/._{path.name.removesuffix('.zip')}", b"\x00\x05\x16\x07resource-fork"
        )


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    return write_raw_match(tmp_path / "raw")


@pytest.fixture
def make_cfg(tmp_path: Path, raw_root: Path):
    """Factory: a Config using the repo's section files, tmp data roots and optional overrides.

    Every Config it makes shares the same roots, so data converted with one is visible to all.
    """
    counter = iter(range(1_000))

    def _make(overrides: dict | None = None):
        entry = tmp_path / f"paths.test{next(counter)}.yaml"
        text = "\n".join(
            [
                f"config_dir: {(REPO / 'configs').as_posix()}",
                f"raw_root: {raw_root.as_posix()}",
                f"parquet_root: {(tmp_path / 'parquet').as_posix()}",
                f"derived_root: {(tmp_path / 'derived').as_posix()}",
                f"outputs_root: {(tmp_path / 'outputs').as_posix()}",
                f"synthetic_root: {(tmp_path / 'synthetic').as_posix()}",
                "use_synthetic: true",
            ]
        )
        if overrides:
            text += "\n" + yaml.safe_dump({"overrides": overrides})
        entry.write_text(text, encoding="utf-8")
        return load_config(entry)

    return _make


@pytest.fixture
def tmp_cfg(make_cfg):
    """A Config using the repo's section files but tmp data roots."""
    return make_cfg()


@pytest.fixture
def pose_cfg(make_cfg):
    """The fixture match converted to Parquet, registered as a pose match, sequences built."""
    from bodyshadow.io import convert
    from scripts.build_sequences import build_match

    cfg = make_cfg({"data.pose_match_ids": [MATCH_ID]})
    convert.convert_match(cfg, MATCH_ID)
    build_match(cfg, MATCH_ID)
    return cfg
