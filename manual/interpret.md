# Read the results

**Check the null first.** A large rejection rate under an alternative can reflect excessive false positives. Compare methods at comparable null rejection rates and with comparable information.

## One example

The simulated panel below uses 384 conditioning coordinates. Both tests know the candidate ordering and the true response law under the null. Each cell uses 1,000 independent datasets of 128 rows, with nominal level 5%.

| Score | Type I error under independence | Power under direction, $\eta=0.5$ |
|---|---:|---:|
| `rank_sign` | 5.8% | 88.9% |
| `rank_size` | 4.1% | 4.7% |

The alternative changes the sign association. It leaves little for a magnitude score to detect. [Compare the six scores](continuous.md) to see how a different alternative changes the question.

## Uncertainty and pairing

The Monte Carlo standard error of a rejection proportion is $\sqrt{\hat p(1-\hat p)/R}$ with $R$ independent datasets. For a rate near 5% with 1,000 trials, it is about 0.69 percentage points. The interactive plot shows pointwise 95% binomial intervals. The unified archive uses simultaneous limits.

Use the same trial IDs to compare two methods within one design. The paired difference is the number of trials only A rejects minus the number only B rejects, divided by the total. It describes this design and alternative.

[Explore the plots](gallery.md) · [Inspect the design](laws.md)
