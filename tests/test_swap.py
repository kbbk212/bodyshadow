import numpy as np
from pose_synth import KPI, walk

from bodyshadow.pose.swap import limb_chains, repair_limb_swaps

MARGIN, MIN_JOINTS = 0.8, 2
LEFT_LEG = [KPI[j] for j in ("lHip", "lKnee", "lAnkle", "lHeel", "lBigToe", "lSmallToe")]
RIGHT_LEG = [KPI["r" + j[1:]] for j in ("lHip", "lKnee", "lAnkle", "lHeel", "lBigToe", "lSmallToe")]


def test_chains_cover_arms_and_legs():
    chains = limb_chains(KPI)
    assert len(chains) == 2 and len(chains[0][0]) == 3 and len(chains[1][0]) == 6


def test_injected_swap_is_repaired():
    clean = walk(60, noise_m=0.005)
    bad = clean.copy()
    bad[20:23, :, LEFT_LEG], bad[20:23, :, RIGHT_LEG] = clean[20:23, :, RIGHT_LEG], clean[20:23, :, LEFT_LEG]  # fmt: skip
    fixed, swapped = repair_limb_swaps(bad, KPI, MARGIN, MIN_JOINTS)
    np.testing.assert_allclose(fixed, clean, atol=1e-6)
    assert swapped[20:23, 0].all() and swapped[:, 0].sum() == 3


def test_no_false_swap_on_clean_walk():
    pose = walk(250, players=3, noise_m=0.01, seed=1)
    fixed, swapped = repair_limb_swaps(pose, KPI, MARGIN, MIN_JOINTS)
    assert not swapped.any() and np.array_equal(fixed, pose)


def test_crossing_legs_not_swapped():
    pose = walk(60)
    y = np.linspace(0.12, -0.12, 60, dtype=np.float32)  # feet cross the midline mid-stride
    for part in ("Ankle", "Heel", "BigToe", "SmallToe"):
        pose[:, 0, KPI["l" + part], 1] = y
        pose[:, 0, KPI["r" + part], 1] = -y
    _, swapped = repair_limb_swaps(pose, KPI, MARGIN, MIN_JOINTS)
    assert not swapped.any()


def test_gap_restarts_unswapped():
    pose = walk(30)
    pose[10] = np.nan
    _, swapped = repair_limb_swaps(pose, KPI, MARGIN, MIN_JOINTS)
    assert not swapped.any()
