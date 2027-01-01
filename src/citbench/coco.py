"""Build a new five-caption COCO bank offline from the two local 2017 ZIPs.

Use the OpenAI CLIP package and a local RN50 checkpoint. This deterministic
image-ID prefix is a new design, independent of any archived split.
"""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


RN50 = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"


def group_coco(document, n):
    """Return the first n five-caption images with all captions in ID order.

    >>> images = [dict(id=i, file_name=f"{i:012d}.jpg") for i in (7, 3)]
    >>> rows = [dict(id=10*i+j, image_id=i, caption="text")
    ...         for j in reversed(range(5)) for i in (7, 3)]
    >>> groups = group_coco(dict(images=images, annotations=rows), 2)
    >>> [(i, [a["id"] for a in captions]) for i, captions in groups]
    [(3, [30, 31, 32, 33, 34]), (7, [70, 71, 72, 73, 74])]
    >>> group_coco(dict(images=images, annotations=rows + rows[:1]), 1)
    Traceback (most recent call last):
        ...
    ValueError: Invalid or duplicate annotation ID 74
    """
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    by_image = {}
    for image in document["images"]:
        i = image["id"]
        if type(i) is not int or i < 0 or i in by_image or image["file_name"] != f"{i:012d}.jpg":
            raise ValueError(f"Invalid image record for ID {i}")
        by_image[i] = []
    seen = set()
    for row in document["annotations"]:
        key, i = row["id"], row["image_id"]
        if type(key) is not int or key < 0 or key in seen:
            raise ValueError(f"Invalid or duplicate annotation ID {key}")
        if type(i) is not int or i not in by_image:
            raise ValueError(f"Unknown image ID {i}")
        if not isinstance(row["caption"], str) or not row["caption"].strip():
            raise ValueError(f"Empty caption at annotation ID {key}")
        seen.add(key)
        by_image[i].append(row)
    ids = sorted(i for i, rows in by_image.items() if len(rows) == 5)
    if len(ids) < n:
        raise ValueError(f"Requested {n} images but only {len(ids)} have five captions")
    return [(i, tuple(sorted(by_image[i], key=lambda r: r["id"]))) for i in ids[:n]]


def _digest(path):
    """Stream a file into a hexadecimal SHA-256 digest."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _unit(tensor):
    """Normalize each embedding on the CPU in float64, rejecting invalid rows."""
    values = tensor.cpu().numpy().astype(np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Non-finite or zero embedding")
    return values / norms


def _encode(groups, args):
    """Encode grouped images and captions and retain their order and provenance."""
    import clip
    import torch
    import torchvision
    from PIL import Image, __version__ as pillow_version

    # The absolute checkpoint filename forces the local-file branch of clip.load.
    model, preprocess = clip.load(
        str(args.weights.resolve(strict=True)), device=args.device, jit=False
    )
    model.float().eval()
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    z, x, records = [], [], []
    with ZipFile(args.images) as archive, torch.inference_mode():
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Duplicate image ZIP members")
        for start in range(0, len(groups), args.batch_size):
            images, captions = [], []
            for i, rows in groups[start : start + args.batch_size]:
                raw = archive.read(f"val2017/{i:012d}.jpg")
                with Image.open(BytesIO(raw)) as image:
                    images.append(preprocess(image.convert("RGB")))
                captions.extend(row["caption"] for row in rows)
                records.append(
                    dict(
                        image_id=i,
                        jpeg_sha256=sha256(raw).hexdigest(),
                        annotation_ids=[r["id"] for r in rows],
                    )
                )
            # Refuse truncation instead of silently changing a candidate.
            tokens = clip.tokenize(captions, context_length=77, truncate=False)
            z.append(_unit(model.encode_image(torch.stack(images).to(args.device))))
            x.append(_unit(model.encode_text(tokens.to(args.device))))
    versions = dict(
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        pillow=pillow_version,
        numpy=np.__version__,
        clip_source_sha256=_digest(Path(clip.__file__).with_name("clip.py")),
    )
    return np.concatenate(z), np.concatenate(x).reshape(len(groups), 5, 1024), records, versions


def main(argv=None):
    """Validate local COCO inputs and save a new NPZ bank and JSON manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="val2017.zip")
    parser.add_argument(
        "--annotations", type=Path, required=True, help="annotations_trainval2017.zip"
    )
    parser.add_argument("--weights", type=Path, required=True, help="local OpenAI RN50.pt")
    parser.add_argument("--out", type=Path, required=True, help="fresh .npz path")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.n < 1 or args.batch_size < 1:
        parser.error("--n and --batch-size must be positive")
    if args.out.suffix != ".npz":
        parser.error("--out must end in .npz")
    manifest = args.out.with_suffix(".json")
    if args.out.exists() or manifest.exists():
        parser.error("choose fresh output and manifest paths")
    if _digest(args.weights) != RN50:
        parser.error("checkpoint SHA-256 differs from OpenAI RN50")
    member = "annotations/captions_val2017.json"
    with ZipFile(args.annotations) as archive:
        if archive.namelist().count(member) != 1:
            parser.error(f"expected one {member}")
        groups = group_coco(json.loads(archive.read(member)), args.n)
    z, x, records, versions = _encode(groups, args)
    scores = np.einsum("nd,nkd->nk", z, x)
    if len(np.unique(z, axis=0)) != args.n or np.any(np.ptp(scores, axis=1) == 0):
        raise ValueError("Repeated conditioning vector or constant within-image scores")
    arrays = dict(
        z=z,
        x=x,
        scores=scores,
        source_ids=np.array([str(i) for i, _ in groups]),
        candidate_sources=np.array([[str(r["image_id"]) for r in rows] for _, rows in groups]),
    )
    info = dict(
        design="COCO val2017 ascending image ID, exactly five captions, ascending caption ID",
        n=args.n,
        model="OpenAI CLIP RN50",
        device=args.device,
        batch_size=args.batch_size,
        versions=versions,
        records=records,
        weights_sha256=RN50,
        images_sha256=_digest(args.images),
        annotations_sha256=_digest(args.annotations),
        prepare_sha256=_digest(Path(__file__)),
    )
    with args.out.open("xb") as stream:
        np.savez(stream, **arrays)
    info["bank_sha256"] = _digest(args.out)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
