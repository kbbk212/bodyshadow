from types import SimpleNamespace

import pytest

from bodyshadow.runtime import memory


def test_guard_raises_legibly(monkeypatch):
    monkeypatch.setattr(
        memory.psutil, "virtual_memory", lambda: SimpleNamespace(available=0.2 * 2**30)
    )
    with pytest.raises(memory.MemoryBudgetError) as exc:
        memory.assert_available_ram(0.3, "seq 17")
    msg = str(exc.value)
    assert msg.startswith("seq 17: only 0.20 GB free, need 0.3")
    assert "stream.subsample_hz" in msg and "paths.kaggle.yaml" in msg


def test_guard_passes_with_enough_ram(monkeypatch):
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: SimpleNamespace(available=2**31))
    memory.assert_available_ram(1.0, "seq 1")
    assert memory.rss_mb() > 0
