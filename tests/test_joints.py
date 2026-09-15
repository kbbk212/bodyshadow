import pytest

from bodyshadow.io import joints


def test_29_provider_names_in_order():
    assert len(joints.JOINTS) == 29
    assert joints.JOINTS[:2] == ("nose", "neck") and joints.JOINTS[-1] == "rSmallToe"
    assert joints.KP_ID["midHip"] == 16


def test_lr_pairs_are_symmetric():
    for left, right in joints.LR_PAIRS:
        assert left[0] == "l" and right == "r" + left[1:]
        assert right in joints.KP_ID
    assert len(joints.LR_PAIRS) == 13


def test_kp_ids_rejects_unknown_names():
    with pytest.raises(KeyError):
        joints.kp_ids(["left_shoulder"])
