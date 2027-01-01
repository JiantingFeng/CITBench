## What the tests observe

Each of these 18 configurations receives one selected embedding $X$, one binary label $Y$ and the full context embedding $Z$ per source. The null is $X\perp Y\mid Z$. The tests have no access to the selection score, unused candidates or true label probabilities. The common archive has 128 distinct sources per dataset. A half-sample split therefore leaves 64 rows for evaluation.

The descriptions below refer to the archived implementations. The citations identify the underlying methods. Kernel choices, split sizes and reference draws describe the archived configurations and can differ from the papers’ defaults. Throughout, $K_U$ records pairwise kernel similarities for $U$, $\circ$ denotes entrywise multiplication and $H$ subtracts the sample mean. For kernel ridge regression with an intercept, the residual operator is

$$
R=\lambda H(HK_ZH+\lambda I)^{-1}H.
$$

The usual penalty here is $\lambda=0.1$ on the Gram matrix diagonal. For binary labels, $K_Y$ records whether two labels agree. Where a test uses $B$ simulated reference values, its upper rank includes the observed value, giving $p=(1+\#\{T_b\ge T\})/(B+1)$, up to numerical tie tolerances. This rank alone gives no guarantee when the reference law is approximate.

## Spectral tests of average residual covariance

`ghcm` implements the generalised Hilbertian covariance measure {cite:p}`ghcm` with linear kernels for $X$ and $Z$. `gkcm` implements the generalised kernel covariance measure {cite:p}`gkcm` with Gaussian kernels for both, allowing nonlinear features of $X$ to contribute. Each test measures the squared size of an average product of residual features. With $M=(RK_XR)\circ(RK_YR)$, the statistic is

$$
T=\frac{1}{n}\sum_{i,j}M_{ij}.
$$

Both compare $T$ with 999 draws of $\sum_j\widehat\lambda_j U_j^2$, using independent standard normals $U_j$ and the nonnegative eigenvalue weights of $HMH/(n-1)$. Regression error can distort this approximation. Opposite conditional covariances can cancel when averaged across contexts, even with Gaussian kernels.

## Projected covariance

`pcm` adapts the projected covariance measure {cite:p}`pcm`. On the training half, an additive kernel regression of $Y$ on $X$ and $Z$ supplies an $X$ component. The test removes its predictable part given $Z$ and chooses its sign on the training rows. On the evaluation half it regresses both this learned predictor and $Y$ on $Z$ again. For their residual products $u_i$, it uses the upper normal tail of $T=\sqrt{64}\,\bar u/\mathrm{sd}(u)$.

For binary $Y$, the conditional mean determines the distribution. Even so, an additive predictor can overlook effects that change direction with $Z$. The normal approximation also depends on the quality of the evaluation regressions.

## Coordinatewise residual covariance

`mgcm` applies the multivariate generalised covariance measure (GCM) {cite:p}`gcm` to all rows. It multiplies each coordinate residual by the label residual, giving $V_{ij}=(RX)_{ij}(RY)_i$ with Gaussian regression on $Z$. The largest standardized product sum determines the test.

$$
T=\max_j\frac{|\sum_i V_{ij}|}{\sqrt{\sum_i(V_{ij}-\bar V_j)^2}}.
$$

`mwgcm_est` uses the weighted GCM with estimated sign weights {cite:p}`wgcm`. On the training half it predicts each residual product from $Z$. On the evaluation half it refits the residual regressions and multiplies each product by the sign predicted for that row and coordinate. This can reduce cancellation across contexts if the signs are learned reliably.

Both compare the maximum with 199 Gaussian draws. Each draw replaces the numerator by $|\sum_i G_i(V_{ij}-\bar V_j)|$ using the same standard normal multipliers across coordinates. Constant columns are omitted. The approximation depends on the fitted residuals and how well the Gaussian maximum represents their joint fluctuations.

## Random projections

Our implementation of random projection aggregation (RP-GCM) {cite:p}`rpgcm` takes the preceding maximum over 1,000 random directions in place of individual coordinates. Only $X$ and $Y$ are projected. Multiplying the binary label by a nonzero scalar cancels in the standardized absolute statistic. Both configurations use the Bonferroni correction $p=\min\{1,2000[1-\Phi(T)]\}$, where $\Phi$ is the standard normal distribution function.

`rp_gcm_ols` uses least squares with an intercept. All 12 context designs had full row rank, so the fit reproduced the labels. The [software's residual check](https://github.com/TJ-cyber-kkk/rp-ci/blob/878b61b8642e34835db601708edb966b9bc637a6/src/rp_ci/gcm/api.py) set each direction's statistic to zero when the residual standard deviation fell below or equaled $10^{-8}$ times the original standard deviation. The resulting $p=1$ reflects interpolation.

`rp_gcm_ridge` substitutes Gaussian kernel ridge regression. Shrinkage leaves residual variation, but Bonferroni correction still relies on accurate scalar tail probabilities, particularly far into the normal tails.

## Kernel conditional independence and Gamma calibration

`kci_gamma` follows the kernel conditional independence test (KCI) {cite:p}`kci`. It combines $X$ and $Z$ before regression so the tested features can vary with context. On all 128 rows it uses $\lambda=0.001$ and

$$
M=[R(K_X\circ K_Z)R]\circ(RK_YR).
$$

For this and the two split configurations below, the equivalent unscaled statistic is $\sum_{i,j}M_{ij}$. Its Gamma reference matches mean $\mathrm{tr}(M)$ and variance $2\|M\|_F^2$. Matching these moments can still give an inaccurate upper tail.

`median_gamma` and `power_gamma` instead combine similarities **after** regression. They use $\lambda=0.1$ and $M=(RK_XR)\circ(RK_YR)\circ K_Z$ on the evaluation half. The former fixes the $X$ bandwidth from median positive training distances. The latter adapts the PowerKCI criterion {cite:p}`powerkci`. It tries 11 squared bandwidths on the training half, maximizing the mean of the off-diagonal row averages of $M$ divided by their standard deviation. The split isolates selection from evaluation. It costs half the rows and leaves the Gamma approximation in place.

## Random Fourier features

RCIT and RCoT {cite:p}`rcit` approximate kernels by random cosine features. Both use five features per tested side. Let $A$ encode $X$, $B$ encode the second side and $D$ remove the linear fit on context features with a small ridge penalty. The statistic is $T=n\|A^\top DB/(n-1)\|_F^2$.

- `rcit` and `rcit_20` encode $(Y,Z)$ jointly in $B$. They use 100 and 20 context features respectively.
- `rcot` and `rcot_20` encode $Y$ alone in $B$. They use 100 and 20 context features respectively and check a weaker residual correlation condition.

The [R package](https://github.com/ericstrobl/RCIT/tree/7a7fb2be17ca6d8c657c750d435032824d1111a9) estimates weights for a sum of independent chi-squared variables from residual feature products. It approximates the tail with the four-component Lindsay–Pilla–Basak method and a Hall–Buckley–Eagleson fallback. With 128 rows, fitting 100 features can leave little residual variation. The 20-feature runs were exploratory follow-ups. Both sizes use every coordinate of $Z$.

## Two independent regression fits

`splitkci` follows SplitKCI {cite:p}`splitkci`. Two disjoint groups of 32 sources each train separate conditional feature regressions for both variables. For the remaining $m=64$ rows, $A_{ij}$ compares the first fit's $X$ residual at $i$ with the second fit's at $j$. Define $B$ similarly for $Y$. The statistic is

$$
T=m^{-2}\sum_{i,j}(HAH)_{ij}B_{ij}(K_Z)_{ij}.
$$

The 199 wild bootstrap draws use $A$ without centering and multiply each summand by $s_i s_j$ for independent random signs. Separate fits reduce the reuse of regression errors. With just 32 rows per fit, the regression accuracy needed for calibration remains uncertain.

## Prediction risk

`rbpt2` adapts RBPT2 {cite:p}`rbpt`. It fits a predictor $g(X,Z)$ of $Y$ with a product kernel, then regresses its fitted values on $Z$ to obtain $f(Z)$. Both predictions are clipped to $[0,1]$. On the held-out half the loss difference is

$$
d_i=(Y_i-f(Z_i))^2-(Y_i-g(X_i,Z_i))^2.
$$

A positive difference favors using $X$. The test uses the upper normal tail of $\sqrt{64}\,\bar d/s_d$ with the sample standard deviation $s_d$. An inaccurate second regression can make the context-only predictor look worse even under independence.

## Estimated conditional randomization

`estimated_crt` adapts the conditional randomization test {cite:p}`crt`. Gaussian kernel ridge regression on the first half estimates $P(Y=1\mid Z)$, clipped to $[0.01,0.99]$. On the other half it compares the observed labels with 199 independent Bernoulli label vectors drawn using these fitted probabilities. For each vector $v$ it uses

$$
T(v)=\|X^\top R(v-\widehat p)\|_2^2/64,
$$

where $R$ uses the linear context kernel. If the fitted probabilities differ from the true ones, the observed and simulated labels need not be exchangeable. Holding out rows alone cannot make this rank exact.

## Mixed conditional mutual information

`CMI0inf-local` uses the mixed-data estimator of {cite:t}`cmi` to estimate conditional mutual information by counting neighbors. Different labels have infinite distance in the joint space. Each row's radius reaches its $k$th same-label neighbor in $(X,Z)$ under the maximum norm, with $k=\max(1,\lfloor\min(n_0,n_1)/10\rfloor)$ for class counts $n_0,n_1$. Within this closed radius, count other rows in each indicated space and average

$$
g(N_{XYZ})+g(N_Z)-g(N_{XZ})-g(N_{YZ}).
$$

Here $g$ is digamma when $N_{XYZ}=k$ and log when ties increase that count. For each of 199 local permutations {cite:p}`localperm`, the algorithm visits each source in order and shuffles labels among its five nearest other contexts. Successive shuffles can move labels beyond their original neighborhoods. Nearby sources can also have different label probabilities, so this reference is approximate.
