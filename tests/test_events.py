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


