Each of the four panels supplies 128 rows. A simulated row is a fresh Gaussian vector and its candidate set. A real row is a fixed source with two views, sampled along their connecting segment. Each test conditions on the complete vector $Z$. The null states $X\perp Y\mid Z$. Each trial pairs the six scores with the same 199 null replays. The observed response is included, giving 200 columns for calibration.

## Residual signs and ranks

Let $V_i=Y_i-m(Z_i)$, with a standard normal residual under the null. Define $s_i$ as the sign of $V_i$ and $b_i=2\mathbf{1}\{|V_i|>\Phi^{-1}(0.75)\}-1$. The selected candidate has score $t_i$ and one-based within-source rank $j_i$. Its centered rank is $a_i=(2j_i-1-k)/k$ among $k$ candidates.

All six statistics use an [upper-tail conditional randomization test](calibration.html) {cite:p}`crt`. The full experiment uses a tolerance of $10^{-11}$ to include numerical ties. The score computation is available separately as `statistics.continuous_scores`. The functions `calibration.tail_counts` and `calibration.crt` handle the reference distribution.

## Kernel similarity

`kernel` forms the entrywise product $G$ of the cosine similarity matrices for $X$ and $Z$. It uses $s^\top Gs$. Similar pairs with aligned response signs increase the score. No candidate ordering is needed. Pure magnitude dependence can leave signs unchanged.

## Scores and ranks

`score` uses $|\sum_i t_i s_i|$. Large score gaps give individual rows more weight. A narrow range of candidate similarities can hide an ordered association.

`rank_sign` uses $|\sum_i a_i s_i|$. Substituting rank for raw similarity removes sensitivity to gaps. An effect that flips sign with context can cancel in the sum.

`rank_size` uses $|\sum_i a_i b_i|$. It targets changes in residual magnitude, which can occur even when the conditional mean stays fixed. A shift in sign alone may go undetected.

## Direction and orthogonal contrasts

`rank_corrected` uses $|\sum_i a_i d_i s_i|$. The direction $d_i$ comes from the last simulated coordinate or the recovered interpolation weight. Knowing the reversal rule can prevent cancellation. This method needs that extra information.

`orth_sign` uses $|\sum_i c_i s_i|$. Within each candidate set standardize the scores to $v$. Center $v^2$, remove its linear projection onto $v$ and scale the residual to unit maximum absolute value. The selected entry is $c_i$. It targets the equal-score mechanism using knowledge of all scores. The contrast is tailored to that alternative.

## Reproduce one panel

```python
from citbench import continuous

tables = continuous.run("sim384", "runs/simulation", workers=2)
checked = continuous.replay("sim384", "runs/simulation")
assert tables == checked
```

Each call to `run` requires a fresh destination for that panel. Use the [data guide](data.html) before running a real panel. The [plot gallery](gallery.html) reads archived ranks without loading the private encodings.
