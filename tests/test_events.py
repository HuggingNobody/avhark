"""声学事件标注测试。"""

from __future__ import annotations

import numpy as np
import pytest

from avhark.events import EventTagger, frames_to_events


@pytest.fixture
def tagger() -> EventTagger:
    protos = {
        "掌声": np.array([1.0, 0.0, 0.0, 0.0]),
        "犬吠": np.array([0.0, 1.0, 0.0, 0.0]),
        "关门": np.array([0.0, 0.0, 1.0, 0.0]),
    }
    return EventTagger(protos, temperature=10.0)


def test_tagger_requires_prototypes() -> None:
    with pytest.raises(ValueError):
        EventTagger({})


def test_tagger_rejects_bad_temperature() -> None:
    with pytest.raises(ValueError):
        EventTagger({"a": np.ones(3)}, temperature=0.0)


def test_tagger_n_events(tagger: EventTagger) -> None:
    assert tagger.n_events == 3


def test_score_shape(tagger: EventTagger) -> None:
    feats = np.random.default_rng(0).random((10, 4))
    scores = tagger.score(feats)
    assert scores.shape == (10, 3)


def test_score_single_frame(tagger: EventTagger) -> None:
    scores = tagger.score(np.array([1.0, 0.0, 0.0, 0.0]))
    assert scores.shape == (1, 3)


def test_predict_proba_range(tagger: EventTagger) -> None:
    feats = np.random.default_rng(1).random((5, 4))
    p = tagger.predict_proba(feats)
    assert np.all((p >= 0) & (p <= 1))


def test_predict_matches_prototype(tagger: EventTagger) -> None:
    # 与“掌声”原型完全一致的帧应把掌声通道判为 1
    feats = np.tile([1.0, 0.0, 0.0, 0.0], (4, 1))
    pred = tagger.predict(feats)
    assert pred[:, 0].sum() == 4


def test_from_examples() -> None:
    examples = {
        "a": [np.array([1.0, 0.0]), np.array([0.9, 0.1])],
        "b": [np.array([0.0, 1.0])],
    }
    tagger = EventTagger.from_examples(examples)
    assert tagger.n_events == 2


def test_frames_to_events_basic() -> None:
    pred = np.zeros((10, 2), dtype=int)
    pred[2:7, 0] = 1
    events = frames_to_events(pred, ["x", "y"], hop_seconds=0.1, min_frames=2)
    assert len(events) == 1
    assert events[0][2] == "x"
    assert abs(events[0][0] - 0.2) < 1e-9


def test_frames_to_events_discards_short() -> None:
    pred = np.zeros((10, 1), dtype=int)
    pred[3, 0] = 1
    events = frames_to_events(pred, ["x"], min_frames=3)
    assert events == []


def test_frames_to_events_requires_2d() -> None:
    with pytest.raises(ValueError):
        frames_to_events(np.zeros(5, dtype=int), ["x"])
