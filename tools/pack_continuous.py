"""Store the six CRT ranks only, excluding all embeddings and raw samples."""

from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
arrays = {}
for panel in ("sim384", "sim1024", "arxiv", "coco"):
    blocks = []
    for start in range(0, 1000, 50):
        with np.load(root / "results/main" / panel / f"{start:04}.npz") as data:
            blocks.append(data["count"])
    x = np.concatenate(blocks)
    if x.shape != (1000, 6, 4, 6) or not np.all((x >= 1) & (x <= 200)):
        raise ValueError(panel)
    arrays[panel] = x
with Path(sys.argv[2]).open("xb") as f:
    np.savez_compressed(f, **arrays)
