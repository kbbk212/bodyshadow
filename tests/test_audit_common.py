import json

import pytest

from scripts.audit._common import AuditAnswer, AuditIncomplete, write_answer


def test_write_answer_requires_answer_field(tmp_path):
    with pytest.raises(AuditIncomplete):
        write_answer(AuditAnswer(question="q", answer="  "), tmp_path, "q99")


def test_write_answer_serialises_numpy_and_nan(tmp_path):
    import numpy as np

    path = write_answer(
        AuditAnswer(
            question="q",
            answer="42",
            evidence={"a": np.int64(3), "b": float("nan"), "c": np.float32(0.5)},
        ),
        tmp_path,
        "q98",
    )
    assert json.loads(path.read_text())["evidence"] == {"a": 3, "b": None, "c": 0.5}
