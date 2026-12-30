from __future__ import annotations

import numpy as np

from spire.actor import TorchPolicy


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
