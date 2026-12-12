import json

import pandas
import pytest

from . import common
from .simpleqa_eval import SimpleQAEval
from .types import SamplerBase, SamplerResponse


class StubSampler(SamplerBase):
    def __init__(self, responses):
        self.responses = iter(responses)

    def _pack_message(self, role, content):
        return {"role": role, "content": content}

    def __call__(self, message_list):
        return SamplerResponse(next(self.responses), message_list, {})


@pytest.mark.parametrize(
    "grades, score, attempted, accuracy, f1",
    [
        ("ABC", 1 / 3, 2 / 3, 1 / 2, 2 / 5),
        ("CC", 0, 0, 0, 0),
        ("AA", 1, 1, 1, 1),
        ("BB", 0, 1, 0, 0),
    ],
)
def test_simpleqa_report_metrics(monkeypatch, grades, score, attempted, accuracy, f1):
    monkeypatch.setenv("debug", "1")
    examples = pandas.DataFrame([{"problem": "Question", "answer": "Answer"}] * len(grades))
    monkeypatch.setattr(pandas, "read_csv", lambda url: examples)
    evaluate = SimpleQAEval(grader_model=StubSampler(grades))
    result = evaluate(StubSampler(["Prediction"] * len(grades)))

    assert result.score == pytest.approx(score)
    metrics = json.loads(json.dumps(result.metrics))
    assert metrics["is_correct"] == pytest.approx(score)
    assert {"is_given_attempted", "accuracy_given_attempted", "f1"} <= metrics.keys()
    assert metrics["is_given_attempted"] == pytest.approx(attempted)
    assert metrics["accuracy_given_attempted"] == pytest.approx(accuracy)
    assert metrics["f1"] == pytest.approx(f1)
    report = common.make_report(result)
    assert "<td>accuracy_given_attempted</td>" in report
    assert "<td>f1</td>" in report
