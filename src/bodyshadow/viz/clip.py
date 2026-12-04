"""Video clips (phase 9): frames drawn one at a time to PNG, each figure closed, stitched by ffmpeg.

ffmpeg comes from the `render` extra (`imageio-ffmpeg`), imported only inside `stitch`.
"""

import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

PATTERN = "frame_%05d.png"


@dataclass
class FrameSpec:
    """One video frame: its time in seconds (relative to the clip's key moment) and what to draw."""

    t: float
    data: dict = field(default_factory=dict)


def write_frames(
    frames: Iterable[FrameSpec],
    out_dir: Path,
    draw: Callable[[FrameSpec, Figure], None],
    width_px: int = 1920,
    height_px: int = 1080,
    dpi: int = 160,
) -> int:
    """Draw each spec on a fresh figure and save it as `frame_00000.png`...; returns the count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()
    n = 0
    for spec in frames:
        fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
        try:
            draw(spec, fig)
            fig.savefig(out_dir / (PATTERN % n), dpi=dpi, facecolor="white")
        finally:
            plt.close(fig)
        n += 1
    return n


def stitch(out_dir: Path, fps: int, out_file: Path) -> Path:
    """H.264 MP4 from the numbered PNGs in `out_dir` (yuv420p, plays everywhere, YouTube-ready)."""
    import imageio_ffmpeg  # render extra only

    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(out_dir / PATTERN),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        str(out_file),
    ]
    subprocess.run(cmd, check=True)
    return out_file
