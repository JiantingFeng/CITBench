# CITBench data guide

**Start with simulation.** The continuous panels `sim384` and `sim1024` run without downloads. Use the real sources below to construct a new benchmark, or obtain the frozen inputs for an exact replay. The package does not grant access to restricted data. Check source terms before downloading, processing or sharing. Store media, text, embeddings and weights outside the source tree.

For a controlled experiment the sampling unit is a source with its own candidate set. Keep the full conditioning vector Z. X is one candidate selected from that same source. Generate Y according to the experimental design. The original subject category, emotion or facial attribute has unknown population conditional-independence status. Use these recorded labels for observational diagnostics only.

## Prepare your own inputs

For each source, save its ID, the ordered candidate IDs and the encoder revision. Verify each candidate's parent ID before encoding. Save the source split, file hashes, preprocessing parameters and feature dtype. Use one row per source, never one independent row per caption. If two positions have the same embedding, retain both positions and their sampling mass.

### Images and descriptions

Use the [OpenAI CLIP implementation](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) with [RN50 weights](https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt) for COCO and PASCAL (1,024 coordinates). Use [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) for Flickr30k and RSICD (512 coordinates). Convert to RGB, use the model's image processor and tokenizer with 77 positions, evaluate in float32, then L2-normalize individual vectors in float64 for new designs. Record truncation. Keep separate caption vectors even when text is repeated.

| Dataset | What to obtain | How to group and order |
|---|---|---|
| [COCO 2017 validation](https://cocodataset.org/#download) | `val2017.zip` and `annotations_trainval2017.zip` | Join `annotations/captions_val2017.json` by image ID. Sort captions by annotation ID. The original confirmation cohort has 512 images and 2,561 positions. Its first 128 images each have five captions. The confirmation order requires the original split manifest. |
| [PASCAL Sentences](https://vision.cs.illinois.edu/pascal-sentences/) | Save the HTML table and fetch each JPEG relative to the index URL. Credit Rashtchian et al. (2010). | Take the first 128 images in table order and the five ordered cells under each. The original HTML SHA-256 is `305741eaa392135eb664572bd99648181583ccd7d088b937f028632b936642e3`. |
| [Flickr30k](https://hockenmaier.cs.illinois.edu/DenotationGraph/) | Obtain permitted JPEGs and the [Karpathy split](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip). | In `dataset_flickr30k.json`, retain the 1,000 test images, sort by numeric filename stem and use each five-element raw sentence list in order. The shared comparison uses the first 128. The original law uses frozen integer scores divided by 10⁷. Fresh GPU scores can differ. |
| [RSICD](https://github.com/201528014227051/RSICD_optimal/tree/fc33b4555e4baa4d2f05ff0449479c89da2eeac2) | Download `dataset_rsicd.json` and the actual `RSICD_images.zip` through Git LFS. | Keep test images with at least three distinct sentences after case folding and collapsing whitespace. Sort the 839 eligible images by `imgid`, take the first 128, and use all five original sentence positions per image. Reuse the first encoding for repeated strings. |

Check the files you obtained with the corresponding lines below, from the download directory. The digests identify the research snapshots. A changed source needs a new provenance record.

```sh
sha256sum -c <<'COCO'
4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05  val2017.zip
113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  annotations_trainval2017.zip
COCO
sha256sum -c <<'RSICD'
5e342037d469d074711676bdb9c02b6942a624530b1959d24d2734e68af9cede  dataset_rsicd.json
0d3ebda15b8b1e5c2754270d38462251e8c61489b54e463e499c978da4b91d10  RSICD_images.zip
RSICD
```

### Build a COCO bank with OpenAI CLIP

Use Python 3.12 with CITBench installed. These optional encoder dependencies are installed separately from the benchmark lock. Use a dedicated checkout for preprocessing. Use `uv run --no-sync` after installation to retain them. Install them while online, then run the encoder offline in the directory containing both ZIP files and the linked RN50 checkpoint. The CLIP code must come from OpenAI's repository.

```sh
uv sync --locked
uv pip install numpy==2.2.6 torch==2.7.1 torchvision==0.22.1 Pillow==11.2.1 \
  ftfy==6.3.1 regex==2024.11.6 tqdm==4.67.1 \
  'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
uv run --no-sync python -m citbench.coco --images val2017.zip \
  --annotations annotations_trainval2017.zip --weights RN50.pt \
  --n 128 --batch-size 8 --device cpu --out coco.npz
```

This command selects the first 128 numeric image IDs with exactly five captions. It sorts each group by annotation ID and rejects captions exceeding CLIP's 77-token limit. The resulting cohort follows a new selection rule. The program checks the RN50 weight digest, writes `coco.npz` and records image digests, annotation IDs and encoder details in `coco.json`. Use fresh output paths. The remaining image datasets require separate preprocessing using the table above.

### Text and generated candidates

1. Obtain titles and first categories following the [arXiv metadata terms](https://info.arxiv.org/help/api/tou.html), or use the English `eng` records of [BRIGHTER emotion categories](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories). Preserve source IDs. Group identical contexts before splitting. Check that recorded labels agree inside a group.
2. The original 2,000 arXiv records yielded 792 titles in the ten most common categories, breaking count ties lexically. The 2,000 BRIGHTER rows yielded 1,853 groups. New downloads do not identify these exact cohorts. For a new experiment, freeze the split and group order before generating candidates.
3. Issue four requests per evaluation context without supplying the label. Use an abstract based on the title for arXiv or a summary of the source text for BRIGHTER. The original generator was `qwen2.5:7b`. Save request IDs, prompts, generation settings, outputs and failure flags. Join by group and draw index 0–3. Do not replace a missing output with another group's text. The candidates are generated texts, including the arXiv abstracts.
4. Encode the source and its four candidates separately using [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) (384 coordinates) or [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130) (768). For the fixed-view comparison, round cosine scores to 12 decimals. The original comparison puts registry index 1134 for arXiv or 2004 for BRIGHTER first, then fills to 128 groups in evaluation order without repeating that index. These indices are specific to the frozen registry.

### Build a text bank with a local encoder

Install the optional text dependencies and download a complete snapshot of the linked MiniLM or MPNet revision, including `modules.json`, tokenizer files, weights and pooling configuration. The example uses a local directory named `minilm`. Use the matching directory and revision for MPNet. The revision is supplied by the caller. The manifest records the actual local file digests.

```sh
uv sync --locked
uv pip install numpy==2.2.6 torch==2.7.1 transformers==4.57.1 sentence-transformers==5.1.2
```

Write one UTF-8 JSON object per line in `evaluation.jsonl`, using one split and one row per distinct source. The following example illustrates the format. Supply your own four successful generations for each source. The encoder makes no generation requests.

```json
{"source_id":"t1","text":"Rainfall in April","candidates":[{"source_id":"t1","draw":0,"text":"April rain totals are compared."},{"source_id":"t1","draw":1,"text":"This study examines spring precipitation."},{"source_id":"t1","draw":2,"text":"Daily April rainfall is analyzed."},{"source_id":"t1","draw":3,"text":"We describe rainfall during April."}]}
```

```sh
uv run --no-sync python -m citbench.text evaluation.jsonl text.npz --model minilm \
  --revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf \
  --split evaluation --device cpu --batch-size 32
```

The output is `text.npz` with metadata in `text.json`. Preserve the original request log and check token lengths against the encoder limit before encoding. The same loading code works for both fixed-view banks.

```python
from citbench import CandidateBank

bank = CandidateBank.load("text.npz")  # or "coco.npz"
x0, y0, z0 = bank.sample(0.0, trial=0)
x1, y1, z1 = bank.sample(0.5, trial=0)
```

The two draws share trial randomness. Each bank contains `z[n,p]`, `x[n,k,d]`, `scores[n,k]`, `source_ids[n]` and `candidate_sources[n,k]`. Use these arrays for other modalities, keeping the parent IDs of all k slots in each row. The two-view continuous panels below use a separate file format.

### Observational diagnostics

For the recorded-label text analysis, use draw 0 of each label-blind or label-informed arm separately. Keep identical group splits across arms and encoders. The original evaluation has 145 arXiv and 387 BRIGHTER groups.

For [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), obtain the official `CelebAMask-HQ.zip` with masks, RGB images and `CelebAMask-HQ-attribute-anno.txt`. Match by HQ photo ID and union component masks within each region. Extract the 512-dimensional average-pooled features with ResNet-18 `IMAGENET1K_V1`. Use nose versus hair for Black_Hair, mouth versus eyes and glasses for Eyeglasses, nose versus ears and earrings for Wearing_Earrings, and nose versus eyebrows for Bushy_Eyebrows. Preserve empty masks and ties. Keep the same splits when swapping X and Z. Photo IDs do not establish distinct people. The original cohorts and splits require the archived assignments.

## Replay the continuous real-data panels

The exact runs require the original `input.npz` for each panel. They are available only to researchers with access to the prepared archives. **Downloads alone cannot recreate these files byte for byte.** The arXiv panel needs the original requests, encodings and registry. COCO needs the original ordered confirmation set and features. A fresh encoding, split or generated text defines a new experiment. Keep the replay hash checks enabled.

Each file contains distinct Unicode `ids` of shape (128,), plus float64 unit vectors `z0`, `z1` of shape (128, d) and `x` of shape (128, k, d).

| Panel | d | k | Two views of the same source |
|---|---:|---:|---|
| `arxiv` | 384 | 4 | Archived MiniLM masked-mean title embedding and the normalized first token of its final hidden layer before the pooler |
| `coco` | 1,024 | 5 | Archived RN50 image embedding and an RN50 embedding of the horizontally flipped RGB image, flipped before preprocessing |

Run in a fresh directory with the two input files under `arxiv/` and `coco/`. An individual run needs only its own file. The package validates the complete file hash and geometric conditions before simulation.

```python
from pathlib import Path
from citbench.continuous import run

for panel in ("arxiv", "coco"):
    run(panel, Path("replay"), phase="main", input_path=Path(panel) / "input.npz")
```

The matched synthetic panels use the same dimensions and candidate counts. They allow a full simulation without restricted inputs. Their results describe the specified synthetic laws.
