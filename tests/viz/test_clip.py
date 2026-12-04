"""Phase 9: clip frames are written one at a time and every figure is closed; ffmpeg stitches them."""

import importlib.util

import matplotlib.pyplot as plt
import pytest

from bodyshadow.viz.clip import FrameSpec, stitch, write_frames


def _draw(spec, fig):
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, spec.t])


def test_frames_written_and_figures_closed(tmp_path):
    before = len(plt.get_fignums())
    n = write_frames((FrameSpec(t=i / 10) for i in range(5)), tmp_path, _draw, 320, 180, 80)
    assert n == 5
    assert len(plt.get_fignums()) == before
    assert sorted(p.name for p in tmp_path.glob("frame_*.png")) == [f"frame_{i:05d}.png" for i in range(5)]  # fmt: skip


def test_rerun_replaces_old_frames(tmp_path):
    write_frames((FrameSpec(t=0.0) for _ in range(4)), tmp_path, _draw, 320, 180, 80)
    write_frames((FrameSpec(t=0.0) for _ in range(2)), tmp_path, _draw, 320, 180, 80)
    assert len(list(tmp_path.glob("frame_*.png"))) == 2


@pytest.mark.skipif(
    importlib.util.find_spec("imageio_ffmpeg") is None, reason="render extra not installed"
)
def test_stitch_makes_an_mp4(tmp_path):
    frames = tmp_path / "f"
    write_frames((FrameSpec(t=i / 10) for i in range(6)), frames, _draw, 320, 180, 80)
    out = stitch(frames, 25, tmp_path / "clip.mp4")
    assert out.exists() and out.stat().st_size > 0
