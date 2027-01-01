"""Encode a fixed-view text bank offline, preserving source and draw order.

Each JSONL object has source_id, text and four candidates. Each candidate
has source_id, draw (0 through 3), text and optionally candidate_id.
Supply one already grouped split and retain generation logs separately.
"""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np


@contextmanager
def _offline():
    """Disable model downloads and telemetry, then restore the prior environment."""
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(dict.fromkeys(keys, "1"))
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _digest(path):
    """Stream a model or output file into a hexadecimal SHA-256 digest."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _string(value, field):
    """Require a nonblank string without embedded null characters."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"Expected nonempty {field} string")
    return value


def _parse(raw):
    """Validate UTF-8 JSONL groups and order their four candidates by draw index."""
    ids, texts, candidates, candidate_ids = [], [], [], []
    seen_ids, seen_texts = set(), set()
    for line, record in enumerate(raw.decode("utf-8").splitlines(), start=1):
        obj = json.loads(record)
        sid = _string(obj["source_id"], "source_id")
        source = _string(obj["text"], "text")
        if sid in seen_ids or source in seen_texts:
            raise ValueError(
                f"Group repeated source IDs and identical contexts first (line {line})"
            )
        seen_ids.add(sid)
        seen_texts.add(source)
        draws = {}
        for item in obj["candidates"]:
            index = item["draw"]
            if type(index) is not int or index not in range(4) or index in draws:
                raise ValueError(f"Invalid or repeated draw on line {line}")
            if item["source_id"] != sid or item.get("failed", False):
                raise ValueError(f"Wrong source or failed candidate on line {line}")
            cid = _string(item.get("candidate_id", str(index)), "candidate_id")
            draws[index] = (cid, _string(item["text"], "candidate text"))
        if len(draws) != 4 or len({cid for cid, _ in draws.values()}) != 4:
            raise ValueError(f"Expected four distinct draw IDs on line {line}")
        ids.append(sid)
        texts.append(source)
        candidate_ids.append([draws[i][0] for i in range(4)])
        candidates.extend(draws[i][1] for i in range(4))
    if not ids:
        raise ValueError("Empty input")
    return ids, texts, candidates, candidate_ids


def _encode(model, texts, batch_size):
    """Encode the text sequence and return finite unit vectors in float64."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) != len(texts) or vectors.shape[1] not in (384, 768):
        raise ValueError("Expected a 384- or 768-dimensional embedding per text")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not (np.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Invalid or zero-length embedding")
    return vectors / norms


def build_bank(source, output, *, model, revision, split, batch_size=32, device="cpu"):
    """Write a new NPZ and adjacent JSON provenance record. No downloads."""
    source, output, model = Path(source), Path(output), Path(model).expanduser().resolve()
    manifest = output.with_suffix(".json")
    if output.suffix != ".npz" or batch_size <= 0:
        raise ValueError("Use an .npz destination and positive batch size")
    if output.exists() or manifest.exists():
        raise FileExistsError("Choose a fresh bank and manifest destination")
    if not (model / "modules.json").is_file():
        raise FileNotFoundError(
            "Provide a local SentenceTransformer snapshot containing modules.json"
        )
    _string(revision, "revision")
    _string(split, "split")
    raw = source.read_bytes()
    ids, texts, candidates, candidate_ids = _parse(raw)
    hashes = {
        p.relative_to(model).as_posix(): _digest(p) for p in sorted(model.rglob("*")) if p.is_file()
    }
    # Set offline flags before importing the optional backend.
    with _offline():
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(
            str(model), device=device, local_files_only=True, trust_remote_code=False
        )
        z = _encode(encoder, texts, batch_size)
        x = _encode(encoder, candidates, batch_size).reshape(len(ids), 4, z.shape[1])
    scores = np.round(np.einsum("nd,nkd->nk", z, x), 12)
    names = np.asarray(ids, dtype=str)
    metadata = dict(
        source_sha256=sha256(raw).hexdigest(),
        split=split,
        source_ids=ids,
        candidate_ids=candidate_ids,
        draws=[0, 1, 2, 3],
        revision=revision,
        model_files_sha256=hashes,
        max_seq_length=int(encoder.max_seq_length),
        batch_size=batch_size,
        device=device,
        dtype="float64",
        dimension=z.shape[1],
        preprocessing="Original strings in source order, model tokenizer and pooling, L2 normalization",
        scores="Cosine rounded to 12 decimal places",
        versions={
            name: version(name)
            for name in ("sentence-transformers", "transformers", "torch", "numpy")
        },
    )
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            z=z,
            x=x,
            scores=scores,
            source_ids=names,
            candidate_sources=np.repeat(names[:, None], 4, axis=1),
        )
    metadata["bank_sha256"] = _digest(output)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return metadata


def main():
    """Read local model and split settings and write the bank and provenance files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="One source per JSONL row")
    parser.add_argument("output", type=Path, help="New .npz output")
    parser.add_argument("--model", required=True, type=Path, help="Local model directory")
    parser.add_argument("--revision", required=True, help="Encoder revision identifier")
    parser.add_argument("--split", required=True, help="Split represented by this file")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build_bank(**vars(args))
    print(args.output, args.output.with_suffix(".json"))


if __name__ == "__main__":
    main()
