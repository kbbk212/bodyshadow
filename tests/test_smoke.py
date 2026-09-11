import importlib
import subprocess
import sys
from importlib import metadata

import pytest

import bodyshadow

SUBPACKAGES = ["io", "pose", "geometry", "shadow", "value", "surrogate", "metrics", "viz", "synth"]
BATCH_SUBPACKAGES = [name for name in SUBPACKAGES if name != "viz"]
RENDER_STACK = ["trimesh", "pyrender", "imageio_ffmpeg"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_all_submodules_import(name):
    module = importlib.import_module(f"bodyshadow.{name}")
    assert module.__doc__, f"bodyshadow.{name} needs a one-line docstring naming its responsibility"


def test_version_string():
    assert bodyshadow.__version__ == metadata.version("bodyshadow")


def test_batch_pipeline_does_not_import_render_stack():
    # Design decision 2: meshes are for video frames only, never the batch pipeline.
    # A fresh interpreter, because sys.modules is shared across the whole test session.
    imports = "; ".join(f"import bodyshadow.{name}" for name in BATCH_SUBPACKAGES)
    report = f"print(','.join(m for m in {RENDER_STACK!r} if m in sys.modules))"
    probe = f"{imports}; import sys; {report}"
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", f"render stack imported: {result.stdout.strip()}"
