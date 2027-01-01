# Real dataset examples

**One source gives one row.** Keep every candidate tied to its original source. Read the examples as paired draws under two selection rules, not as evidence from one observation.

## COCO · one picture, two choices

<figure class="sample-photo">
<img src="_static/examples/coco-558421.jpg" width="640" height="427" alt="A blue and yellow passenger train on curving tracks near a bridge.">
<figcaption>COCO 558421 · <a href="https://www.flickr.com/photos/sideshowmatt/9008706940/">IMG_4800, Matt Hance</a> · <a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a> · Original photograph</figcaption>
</figure>

Which detail would you mention first, the passengers or the color? Two people described this very picture in different ways {cite:p}`coco`.

| Selection in this draw | Original human caption | Similarity |
|---|---|---:|
| Uniform | “Blue and yellow train that is heading down the tracks” | 0.1993 |
| Label-guided | “A train filled with passengers traveling down railroad tracks.” | 0.1915 |

**Keep the image and both candidates fixed.** In the archived two-draw example, the simulated label was 0, which favored the lower similarity. The uniform rule returned annotation 35250. The guided rule returned 29331. The switch tells you about the selection rule, not which person wrote a better caption.

[COCO Consortium annotations](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Try the two-caption calculation](example-first_test.md).

## COCO · two players, five captions

For the 32-draw benchmark, consider [COCO 429761, photographed by Pete Edgeler](https://www.flickr.com/photos/pete_edgeler/5893470938/) {cite:p}`coco`. Here are all five human annotations, in their original order. The same photo is used for every row of this table.

| Slot | Original caption | Similarity |
|---|---|---:|
| **1 · Uniform** | Two men shaking hands while standing on a tennis court. | 0.2307 |
| 2 | Two tennis players shaking hands over the net | 0.2613 |
| 3 | Two tennis players are facing each other over a tennis net. | 0.2069 |
| **4 · Guided** | Two tennis players on tennis court at net shaking hands. | 0.2477 |
| 5 | two men on a tennis court shaking hands over the net | 0.2353 |

Here is what the test sees in one row of `coco_balanced`.

- **Z** is the entire 1,024-dimensional CLIP RN50 image embedding.
- **Y** is a simulated coin flip. This time it was 1.
- **X** is the 1,024-dimensional embedding of the selected caption.

Cosine similarity ranks the captions. It does not replace either vector. The guided draw picked **slot 4**, even though slot 2 scored higher. Why?

The archive first samples 32 positions with replacement from this image's five captions. Under the null, it draws uniformly from that list. At full strength, label 1 draws uniformly from the upper half and label 0 from the lower half. The winner need not have the highest score.

**Check your understanding.** If the label is fair, how often is each half used overall?

<details><summary>Show the answer</summary>

Half the time each. Averaging over the label restores uniform selection from the list. Looking at the caption alone hides the change. Looking at the label and caption together can reveal it.

</details>

## Flickr30k · the label matters

For [Cathy Cole’s photograph 1989609](https://www.flickr.com/photos/mmewuji/1989609/) {cite:p}`flickr`, five captions describe the same scene. Both vectors have 512 coordinates. With a generated label of 1 in `flickr_context`, the selected caption changed from slot 2 (“navy blue jacket”, 0.2912) to slot 4 (“Man in a blue jumpsuit”, 0.2999). The probability of label 1 was 0.8.

In a separate fair-label draw for the same photograph, the label was 0. Selection moved from slot 3 (0.3273) to slot 2 (0.2912). Changing the design and label changes the direction of preference. These two draws illustrate the mechanism, not a controlled estimate of the effect of changing the label.

## PASCAL Sentences · preference is not accuracy

For [aircraft image 2008_000716](https://vision.cs.illinois.edu/pascal-sentences/aeroplane/2008_000716.jpg) {cite:p}`pascal`, a fair synthetic label was 1. The uniform draw picked slot 3, describing two passing jets (0.1877). At full strength the same list yielded slot 2, describing two parked aircraft (0.2194). These are paraphrases. The selector follows a CLIP RN50 score, with 1,024 coordinates per vector. It cannot decide which account is factually correct.

## RSICD · a repeated caption counts twice

For airport image `airport_353.jpg`, ID 282 {cite:p}`rsicd`, slots 1 and 2 encode the same text. The uniform probability of this embedding is **2/5**. Removing the duplicate changes the experiment.

A fair label of 1 accompanied a switch from slot 4 (“sits on the apron”, 0.3184086) to slot 1 (“surrounded by planes on the tarmac”, 0.3210955). The 512-dimensional CLIP ViT-B/32 vectors are retained. The [annotation file](https://github.com/201528014227051/RSICD_optimal/blob/fc33b4555e4baa4d2f05ff0449479c89da2eeac2/dataset_rsicd.json) identifies the two selected sentences as 1413 and 1410.

## arXiv · one title, four generated responses

**Source title** · [Balanced Multi-view Clustering](https://arxiv.org/abs/2501.02564)

The four texts below are model outputs from the same prompt. They are not excerpts from the authors' abstract. The score compares the full archived response with the title using MiniLM, with 384 coordinates on each side.

| Slot | Exact excerpt from the generated response | Score |
|---|---|---:|
| 1 | “Balanced Multi-view Clustering (BMC) is introduced as an advanced framework” | 0.8266 |
| **2 · Guided** | “Balanced Multi-view Clustering: A Unified Framework” | 0.8912 |
| **3 · Uniform** | “An Integrated Framework for Partitioning Data from Multiple Perspectives” | 0.7978 |
| 4 | “A Unified Framework for Integrating Multiple Data Views to Achieve Fair and Effective Cluster Partitioning” | 0.8027 |

The probability of label 1 was 0.2 and the realized label was 1. The subject category did not determine the label. You can use [arXiv metadata](https://info.arxiv.org/help/bulk_data.html) for a new study. Recreating these four responses requires the frozen generation records.

## BRIGHTER · the emotion label stays out

**Source sentence** · “at party start drinking.”

[BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories) {cite:p}`brighter`, record `eng_test_track_c_01050` · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Four summaries were generated without the recorded emotion. In the MiniLM design the simulated probability of label 1 was 0.8 and the label was 1.

| Slot | Exact excerpt from the generated summary | Score |
|---|---|---:|
| 1 | “an instruction to begin consuming alcohol upon arrival at a social gathering” | 0.8057 |
| **2 · Guided** | “conveys a straightforward instruction related to alcohol consumption during a social gathering” | 0.7573 |
| 3 | “This brief statement conveys a simple instruction or suggestion related to alcohol consumption” | 0.7754 |
| **4 · Uniform** | “The provided text is brief and lacks context” | 0.7225 |

The statistical question is whether selection reveals the generated label after conditioning on the sentence embedding. The example does not establish anything about the writer's emotion.

## Which rule am I running?

All switches above compare zero strength with full strength, using the first paired draws with different scores for these sources. Slot numbers start at one. A switch is easier to see than a repeated choice, so these examples do not estimate how often a switch occurs.

- **Archived binary experiments.** Fair labels use the two halves described above. Unequal label probabilities change the rank weights to keep the marginal selection uniform. A 50–50 split would not generally work.
- **New fixed banks.** `CandidateBank` uses a fair label and tilts slot probabilities directly. It does not recreate the 32-draw experiment.
- **Continuous panels.** The source representation moves between two views. For COCO 429761 at the midpoint of its original and flipped image embeddings, slot 4 scores 0.2524 instead of 0.2477. For the arXiv title at the midpoint of its two text views, slot 2 scores 0.8020 instead of 0.8912. The contents stay fixed. Changing the view changes the scores.

[Prepare your own inputs](data.md) · [Build a dataset from scratch](example-06_dataset.md)
