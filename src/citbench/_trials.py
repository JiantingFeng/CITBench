"""Run trials in deterministic order while reporting completions on the caller thread."""

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext

from tqdm import tqdm


def batches(trial, total, workers, progress, label, *, size=256):
    """Yield ordered blocks and count only successfully completed datasets."""
    if progress is not None and not isinstance(progress, bool):
        raise TypeError("progress must be True, False or None")
    if progress is None:
        progress = sys.stderr is not None and (sys.stderr.isatty() or "ipykernel" in sys.modules)
        delay = 0.5
    else:
        delay = 0
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with (
        executor as pool,
        tqdm(
            total=total,
            desc=label,
            unit="dataset",
            disable=not progress,
            delay=delay,
            file=sys.stderr,
        ) as bar,
    ):
        for start in range(0, total, size):
            indices = range(start, min(start + size, total))
            if pool is None:
                rows = []
                for i in indices:
                    rows.append(trial(i))
                    bar.update()
            else:
                pending = {pool.submit(trial, i): i - start for i in indices}
                rows = [None] * len(indices)
                for task in as_completed(pending):
                    rows[pending[task]] = task.result()
                    bar.update()
            yield start, rows
