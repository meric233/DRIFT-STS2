from __future__ import annotations

import numpy as np

from drift_sts2.teacher_source import PrivatePackSource, npz_provider
from spire.actor import TorchPolicy
from spire.actor import EpisodeJob
from spire.ipc import decode_segment, pack_segment
from spire.rollout import EpisodeMeta, Segment, SegmentEnd, build_batch, GAEConfig


def test_private_records_are_padded_to_graph_batch() -> None:
    records = np.array([[[1, 3, 2, 0, 0], [2, 3, 2, 1, 1]]], dtype=np.int32)
    mask = np.array([[True, True]])
    padded_records, padded_mask = TorchPolicy._private_tensors(
        None, (records, mask), n=1, batch=4)
    assert padded_records.shape == (4, 2, 5)
    assert padded_mask.tolist() == [[True, True], [False, False], [False, False], [False, False]]
    assert padded_records[0, 1].tolist() == [2, 3, 2, 1, 1]
    assert padded_records[1:].count_nonzero() == 0


def test_private_records_are_absent_without_request() -> None:
    assert TorchPolicy._private_tensors(None, None, n=3, batch=8) is None


def test_pack_source_returns_new_job_without_mutating_public_job() -> None:
    public_job = EpisodeJob(characters=(1,), lineup="IRONCLAD", ascension=10)
    class Inner:
        exhausted = False
        def next_job(self, env_id):
            return public_job
    records = np.zeros((4, 5), dtype=np.int64)
    mask = np.array([True, True, False, False], dtype=np.bool_)
    source = PrivatePackSource(Inner(), lambda job: (records, mask))
    teacher_job = source.next_job(0)
    assert public_job.private_records is None
    assert teacher_job.private_records is records
    assert teacher_job.private_mask is mask


def test_teacher_private_records_survive_segment_transport_and_batch() -> None:
    records = np.arange(30, dtype=np.int32).reshape(1, 6, 5)
    mask = np.array([[True, True, True, True, False, False]])
    seg = Segment(
        meta=EpisodeMeta(0, 7, (1,), 10, 123),
        start=0,
        samples=[],
        actions=np.array([2], np.int64),
        logp=np.array([-1.2], np.float32),
        values=np.array([0.1], np.float32),
        kinds=np.array([1], np.int8),
        n_legal=np.array([4], np.int16),
        policy_version=np.array([0], np.int64),
        rewards=np.array([0.0], np.float32),
        combat_id=np.array([-1], np.int32),
        win=np.zeros(1, np.float32),
        win_mask=np.zeros(1, bool),
        floors_left=np.zeros(1, np.float32),
        hp_post=np.zeros(1, np.float32),
        hp_mask=np.zeros(1, bool),
        end=SegmentEnd.TERMINAL,
        private_records=records,
        private_mask=mask,
    )
    got = decode_segment(pack_segment(seg))
    np.testing.assert_array_equal(got.private_records, records)
    np.testing.assert_array_equal(got.private_mask, mask)
    batch = build_batch([got], GAEConfig(), 0)
    np.testing.assert_array_equal(batch.private_records, records)
    np.testing.assert_array_equal(batch.private_mask, mask)
