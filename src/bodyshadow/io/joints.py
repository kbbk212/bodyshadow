"""The provider's 29 body-pose joints: names, integer ids, left/right pairs, foot joints.

The index of a name in `JOINTS` is its `kp` id (int8) on disk. Order follows the provider's
`src/data/pose_loading.py` so ids are stable across sources.
"""

JOINTS: tuple[str, ...] = (
    "nose", "neck", "lEye", "rEye", "lEar", "rEar",
    "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist", "rWrist",
    "lThumb", "rThumb", "lPinky", "rPinky",
    "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle",
    "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe",
)  # fmt: skip

KP_ID: dict[str, int] = {name: i for i, name in enumerate(JOINTS)}

LR_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (name, "r" + name[1:]) for name in JOINTS if name.startswith("l") and name[1].isupper()
)

FOOT_JOINTS: tuple[str, ...] = (
    "lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe",
)  # fmt: skip


def kp_ids(names: tuple[str, ...] | list[str]) -> list[int]:
    """Map joint names to ids; unknown names raise, so config typos fail loudly."""
    unknown = [n for n in names if n not in KP_ID]
    if unknown:
        raise KeyError(f"unknown joint names {unknown}; valid: {JOINTS}")
    return [KP_ID[n] for n in names]
