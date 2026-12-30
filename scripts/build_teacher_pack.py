#!/usr/bin/env python3
"""Build a fixed-capacity teacher private pack from a real privilege probe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/spirenet/py"))

import numpy as np

from drift_sts2.teacher_records import records_from_probe
from spire.private_tokens import pack_records
from spire.tokenize import Tokenizer
from spire.vocab import Vocab


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vocab = Vocab.load(args.vocab)
    layout = Tokenizer(vocab).layout
    records = records_from_probe(args.probe, vocab, layout)
    packed, mask = pack_records(records, args.capacity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        private_records=packed.numpy().astype(np.int64, copy=False),
        private_mask=mask.numpy().astype(np.bool_, copy=False),
        count=np.array(len(records), dtype=np.int64),
    )
    print(f"wrote {args.output}: {len(records)} records / {args.capacity} capacity")


if __name__ == "__main__":
    main()
