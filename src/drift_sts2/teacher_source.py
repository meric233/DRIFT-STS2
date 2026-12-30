"""Attach teacher private packs to jobs produced by an EpisodeSource."""

from __future__ import annotations

from dataclasses import replace


class PrivatePackSource:
    """Wrap an episode source and add a pack supplied by ``provider(job)``."""

    def __init__(self, inner, provider):
        self.inner = inner
        self.provider = provider

    def next_job(self, env_id: int):
        job = self.inner.next_job(env_id)
        if job is None:
            return None
        records, mask = self.provider(job)
        if records.ndim != 2 or records.shape[1] != 5:
            raise ValueError("teacher pack records must have shape (capacity, 5)")
        if mask.shape != (records.shape[0],):
            raise ValueError("teacher pack mask must match record capacity")
        return replace(job, private_records=records, private_mask=mask)

    @property
    def exhausted(self):
        return self.inner.exhausted


def npz_provider(path):
    """Return a provider that reads one prebuilt ``build_teacher_pack.py`` NPZ."""
    import numpy as np
    data = np.load(path)
    records = data["private_records"].astype(np.int64, copy=True)
    mask = data["private_mask"].astype(np.bool_, copy=True)

    def provide(_job):
        return records.copy(), mask.copy()

    return provide
