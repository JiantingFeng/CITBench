## What knowing the label law buys you

The 20 configurations marked `Y` know the probability $\pi_i=P(Y_i=1\mid Z_i)$ for each of 128 independent sources. Each source contributes one released vector $X_i$, one binary label $Y_i$ and its full context vector $Z_i$. The tests have no access to unselected candidates or their construction scores. The citations identify the methods behind each score. The archive specifies the fits, sample splits and calibration described below.

Under $H_0:X\perp Y\mid Z$, fixing the design and all $X,Z$ leaves independent Bernoulli labels with probabilities $\pi_i$. Most configurations use a conditional randomization test (CRT) {cite:p}`crt`. The full-sample CRT draws 199 new label vectors from this law. Each draw answers the same question. How large could the statistic be if context alone explained the association?

$$
p=\frac{1+\sum_{b=1}^{199}\mathbf{1}\{T_b\ge T_{\mathrm{obs}}\}}{200}.
$$

The archive rejects at $p\le 0.05$. Ties count against rejection, including near ties within the implementation's numerical tolerance. Exchangeability of the 200 scores bounds each test's false rejection probability by the nominal level. This relies on the correct joint label law. Plugging in fitted probabilities can invalidate the bound.

The default below is a full-sample label CRT. Split procedures freeze training and redraw only evaluation labels. Two procedures change the randomization itself, using within-source swaps or conditioning on the label count. Both retain the same rank rule.

## Residual covariance

Fit $X$ features and labels on $Z$ by ridge regression. Write $A$ for the matrix of inner products between residual feature vectors and $u$ for the label residuals. The score $2u^\top A u/n$ grows when residual vectors point in a common direction for one label and the opposite direction for the other. Recompute $u$ for every draw.

- `ghcm_crt` adapts the generalised Hilbertian covariance measure {cite:p}`ghcm` with centered, scaled linear kernels on $X$ and $Z$. A change in spread can leave average residual vectors unchanged.
- `gkcm_crt` adapts the generalised kernel covariance measure {cite:p}`gkcm` with Gaussian kernels on both vectors. Nonlinear differences can become visible, but similar pairwise distances give the kernel little contrast. Both fits use a diagonal penalty of $0.1$.

`rp_gcm_replay` searches for a strong direction using random projections {cite:p}`rpgcm`. Hold 1,000 random directions fixed. For each direction $l$, multiply the projected $X$ residual by the label residual to get $v_{il}$, using Gaussian kernel ridge on full $Z$. Rank the maximum anew for every label draw.

$$
T=\max_l\frac{|\sum_i v_{il}|}{\sqrt{\sum_i(v_{il}-\bar v_l)^2}}.
$$

Degenerate directions contribute zero. Calibrating the maximum accounts for searching across directions, although a finite set can miss a narrow signal.

## Kernel tests with and without splitting

`kci_crt` calibrates a kernel conditional independence (KCI) score {cite:p}`kci` by label randomization. Form the joint similarity $K_X\circ K_Z$ by multiplying Gaussian kernel entries. Apply the centered ridge residual operator $R$ for $Z$ with penalty $0.001$. Score each label vector by

$$
T=\frac{2}{n}(RY)^\top R(K_X\circ K_Z)R(RY).
$$

The joint kernel lets the relationship vary with context. Strong in-sample fitting can remove much of the variation of interest.

`splitkci_crt` adapts SplitKCI {cite:p}`splitkci` to a held-out label CRT. Two disjoint groups of 32 train separate regressions for both feature sets. On the remaining 64 rows, $A_{ij}$ compares the first fit's $X$ residual at $i$ with the second fit's at $j$. Build $B$ similarly for the binary equality kernel. With centering matrix $H$, rank $\sum_{ij}(HAH)_{ij}B_{ij}(K_Z)_{ij}/64^2$ on the evaluation labels. Separate fits reduce shared estimation error but each sees only 32 examples.

Two configurations compare fixed and tuned bandwidths in an adaptation of PowerKCI {cite:p}`powerkci`. Both use 64 training and 64 evaluation rows. Within each half, form $h_{ij}=(RK_XR)_{ij}(RK_YR)_{ij}(K_Z)_{ij}$ with label equality kernel $K_Y$ and ridge penalty $0.1$. Both rank the held-out sum of all entries, including the diagonal.

- `median_crt` sets Gaussian widths to the median positive training distances in each space. The typical distance can obscure small clusters.
- `power_crt` tries 11 multipliers of the squared $X$ width. For each, compute training row averages excluding the diagonal and maximize their mean divided by their standard deviation. The selected width may fit chance patterns. If every denominator vanishes, the procedure returns $p=1$.

## Marginal association with conditional calibration

These four scores use only $X,Y$. The label draws preserve variation in $\pi_i$ across contexts, so the reference distribution can itself contain marginal association. Effects in opposite directions across contexts may cancel in all four scores.

Write $c_i=Y_i-\bar Y$. The Hilbert–Schmidt independence criterion (HSIC) {cite:p}`hsic` compares similarities within and across label groups.

- `hsic_gaussian` scores $2c^\top K_Xc/n^2$ with a Gaussian kernel. Its sensitivity depends on the distance scale.
- `hsic_linear` scores $\|X^\top c\|^2/n^2$ with rows $X_i^\top$. It measures separation of group means and can miss differences in shape.
- `dcov` uses distance covariance {cite:p}`dcov`. For Euclidean distances $D_{ij}=\|X_i-X_j\|$, the binary-label score is $-2c^\top Dc/n^2$. A few distant observations can carry substantial weight.
- `hhg` averages the Pearson statistics of {cite:t}`hhg` over ordered pairs. Each pair sets a center and radii in $X$ and $Y$. Count the remaining rows inside or outside each closed ball in a $2\times2$ table. Empty margins contribute zero. Different labels in the defining pair put everyone inside the label ball, leaving fewer informative tables.

## Neighborhoods and local distances

`kpc_crt` adapts kernel partial correlation {cite:p}`kpc` to binary labels. Count disagreements with the nearest other row using first $Z$ alone and then the sum of separately median-scaled squared distances in $X$ and $Z$. Rank $1-D_{XZ}/D_Z$, with zero for $D_Z=0$. The graphs and random tie choices stay fixed. A single neighbor can change abruptly when distances nearly tie.

`cdcov_crt` adapts conditional distance covariance {cite:p}`cdcov`. At each center $i$, assign weights $w_{ij}=K_Z(i,j)/\sum_k K_Z(i,k)$ including the center itself. Compute squared distance covariance under these weights and average across centers. Broad Gaussian weights can mix contexts with different patterns. Only the score is local. The CRT still samples each label at its own probability.

`CMI0inf-CRT` calibrates a mixed-data conditional mutual information estimator {cite:p}`cmi` by label randomization. Different labels have infinite distance. For each label vector choose $k=\max(1,\lfloor\min(n_0,n_1)/10\rfloor)$ and find each row's $k$th same-label neighbor in joint maximum norm. At that radius count other rows in the indicated spaces, including boundary ties. Average

$$
g(N_{XYZ})+g(N_Z)-g(N_{XZ})-g(N_{YZ}).
$$

Use digamma for all four terms when $N_{XYZ}=k$ and logarithms when ties increase the count. A class with fewer than two rows gives score zero. Estimates can be negative and neighborhoods can be very wide in high dimensions. The rank test requires no claim of unbiased information estimation.

## Prediction and paired label swaps

`hrt` adapts the holdout randomization test {cite:p}`hrt` by randomizing the response. Train an additive Gaussian kernel ridge predictor on 64 rows using $K_X+K_Z$. Freeze its predictions and rank $-\sum_i(Y_i-\hat Y_i)^2/64$ on the other 64. An additive predictor can miss interactions between $X$ and $Z$.

`dcrt` adapts the distilled CRT {cite:p}`dcrt` to vector residuals. Regress the vector $X$ on $Z$ once by linear ridge and retain residuals $e_i$. Rank $\|\sum_i e_i(Y_i-\pi_i)\|^2/n$ without refitting. Opposing residual shifts can cancel.

`aug` uses the paired swaps of the AUG test {cite:p}`aug`. It draws one independent donor label $Y'_i$ from the same Bernoulli law as the observed label at each source. Put $d_i=Y_i-Y'_i$ and use a score proportional to $\sum_{i\ne j}d_i d_j K_{ij}$, with a Gaussian kernel on $(X,Z)$ whose squared width equals the combined dimension of $(X,Y,Z)$. For each of 199 draws independently swap each pair with probability one half, equivalently flipping the sign of $d_i$. Under the null either order is equally likely given the unordered pair. Matching pairs contribute no information.

## Kernel conditional moments

For binary labels with known probabilities, the null is equivalent to $E[Y-\pi(Z)\mid X,Z]=0$. The archive adapts the kernel conditional moment test {cite:p}`kcm` to this binary residual. The score checks whether similar observations have residuals of the same sign. With $r_i=Y_i-\pi_i$, rank

$$
T=\frac{1}{n(n-1)}\sum_{i\ne j}r_i r_j K_{ij}.
$$

- `kcm_linear` uses unit vectors $x_i,z_i$ and $K_{ij}=(x_i^\top x_j)(1+z_i^\top z_j)/2$. The label CRT tests a limited set of linear and interaction features.
- `kcm_gaussian` uses the product of Gaussian kernels on $X$ and $Z$, with each squared width set to its median positive squared distance. The CRT uses the same kernel throughout. Very small off-diagonal similarities leave little information.
- `kcm_cpt` keeps the linear statistic and uses a conditional permutation test {cite:p}`cpt` for binary labels. Fix the observed number of positives. Draw each positive set $S$ of that size with probability proportional to $\prod_{i\in S}\pi_i/(1-\pi_i)$. Uniform shuffling works only for equal odds. Conditioning removes variation in the total count and leaves just one possible assignment if every label agrees.
