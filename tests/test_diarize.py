"""说话人分离测试。"""

from __future__ import annotations

import numpy as np

from avhark.diarize import (
    agglomerative_cluster,
    cosine_similarity_matrix,
    detect_change_points,
    diarize,
    segments_from_labels,
)


def test_cosine_similarity_diagonal(speaker_embeddings: np.ndarray) -> None:
    sim = cosine_similarity_matrix(speaker_embeddings)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-6)


def test_detect_change_points_finds_boundary(speaker_embeddings: np.ndarray) -> None:
    # 两个说话人在第 20 帧切换
    changes = detect_change_points(speaker_embeddings, window=5, threshold=0.3)
    assert any(15 <= c <= 25 for c in changes)


def test_detect_change_points_too_short() -> None:
    assert detect_change_points(np.zeros((4, 8))) == []


def test_agglomerative_two_speakers(speaker_embeddings: np.ndarray) -> None:
    labels = agglomerative_cluster(speaker_embeddings, n_clusters=2)
    assert len(np.unique(labels)) == 2


def test_agglomerative_auto_threshold(speaker_embeddings: np.ndarray) -> None:
    labels = agglomerative_cluster(speaker_embeddings, distance_threshold=0.5)
    assert len(np.unique(labels)) >= 2


def test_agglomerative_single_point() -> None:
    labels = agglomerative_cluster(np.ones((1, 4)))
    assert labels.tolist() == [0]


def test_agglomerative_empty() -> None:
    assert agglomerative_cluster(np.empty((0, 4))).size == 0


def test_segments_from_labels() -> None:
    labels = np.array([0, 0, 1, 1, 1, 0])
    segs = segments_from_labels(labels, hop_seconds=0.1)
    assert segs[0] == (0.0, 0.2, 0)
    assert segs[1][2] == 1
    assert len(segs) == 3


def test_diarize_end_to_end(speaker_embeddings: np.ndarray) -> None:
    segs = diarize(speaker_embeddings, n_speakers=2, hop_seconds=0.01)
    speakers = {s[2] for s in segs}
    assert len(speakers) == 2
