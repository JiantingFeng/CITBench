## What the benchmark supplies

These 17 archived configurations test $X\perp Y\mid Z$ with one released embedding $X_i$ and one binary label $Y_i$ per fixed source. The full embedding $Z_i$ identifies the source. Each configuration receives some additional information. The archive tags refer to the following inputs.

- `X` supplies the conditional distribution $Q_i$ of the released embedding. It assigns equal mass to each of the source's four or five candidate positions. Duplicate embeddings retain their combined mass.
- `Y` supplies $\pi_i=P(Y_i=1\mid Z_i)$.
- `score` supplies the construction score $s_i(X_i)$. The tag `mean` adds its expectation under $Q_i$. The tag `rank` supplies the ordering of the candidate scores, including ties.

Under the controlled null the rows are independent and the two draws within each row are independent given $Z_i$. A **label CRT** holds $X,Z$ fixed and redraws every label independently with probability $\pi_i$. An **input CRT** holds $Y,Z$ fixed and redraws each embedding from its own $Q_i$. Both versions of the conditional randomization test {cite:p}`crt` use 199 reference datasets. With the observation included, the upper-tail p-value is

$$
p=\frac{1+\sum_{b=1}^{199}\mathbf{1}\{T_b\ge T_{\mathrm{obs}}\}}{200}.
$$

The archive counts numerical near-ties conservatively where applicable. Exchangeability gives a finite-sample bound for each prespecified test under the supplied laws. This argument does not cover estimated laws or selection of a test after comparing results.

## Prediction with a known candidate distribution

`rbpt_true_x` (`X`) uses the Rao–Blackwellized predictor test {cite:p}`rbpt` with exact averaging over the candidate positions. Fit a kernel ridge predictor $g(X,Z)$ of the label on 64 rows using a product of Gaussian kernels. Clip predictions to $[0,1]$. On the other 64 rows, compare each prediction with its average $\bar g_i=E_{Q_i}[g(X,Z_i)]$ over the same source's candidates. The improvement in squared loss is

$$
D_i=(Y_i-\bar g_i)^2-(Y_i-g(X_i,Z_i))^2.
$$

Use the upper standard normal tail of $\sqrt{64}\,\bar D/s_D$, where $s_D$ is the sample standard deviation. A constant difference gives $p=1$. The candidate average is exact, but the normal calibration is approximate. A predictor that ignores useful variation in $X$ can miss dependence.

## Centered candidate embeddings

Three configurations use `X+Y`. Let $f_i(x)$ be the unit vector in the direction of $x$ minus the average unit vector over source $i$'s candidates. Write $z_i=Z_i/\lVert Z_i\rVert$. The shared kernel is

$$
K_{ik}(x,x')=f_i(x)^\top f_k(x')\,\frac{1+z_i^\top z_k}{2}.
$$

`kcm_bank` adapts the kernel conditional moment test {cite:p}`kcm` by using the centered kernel above and calibrating with the known label law. With $v_i=Y_i-\pi_i$, it asks whether similar candidate deviations have similar label residuals. Use a label CRT for

$$
T=\frac{1}{n(n-1)}\sum_{i\ne k}v_i v_k K_{ik}(X_i,X_k).
$$

The statistic ignores self-pairs. Its linear features can miss associations that cancel in this average.

The two sequential tests process rows in a prespecified order. For each current candidate $x$, sum $K_{ik}(x,X_k)v_k$ over earlier rows $k$ to get $a_i(x)$. Let $d_i$ be its root mean square over candidates. Predict the label using

$$
\operatorname{logit} q_i(x)=\operatorname{logit}\pi_i+0.5\tanh(a_i(x)/d_i),
$$

taking the ratio as zero when $d_i=0$. Poor early predictions can slow both tests.

- `mx_normalized_e` applies the predictive e-value construction of {cite:t}`normalized` to the benchmark predictor above. Let $h_i(x)$ be the probability assigned to the observed label by $q_i(x)$. Multiply wealth by $h_i(X_i)/E_{Q_i}[h_i(X)]$. The factor has conditional null mean one given the past, current context and label.
- `mx_sign_e` adapts the betting procedure of {cite:t}`betting` by averaging the sign of the loss difference over every candidate position. With $L_i(x)=(Y_i-q_i(x))^2$, compute $W_i=E_{Q_i}[\operatorname{sign}(L_i(X)-L_i(X_i))]$. Equal losses contribute zero. For each $b=0.1,0.2,\ldots,0.9$, multiply a separate wealth by $1+bW_i$ and monitor the arithmetic mean of the nine wealths. Symmetry gives $W_i$ conditional null mean zero. Signs discard the size of the loss difference.

Each wealth starts at one. For either monitored process $M_t$, report $1/\max_{0\le t\le128} M_t$. The null martingale bound permits rejection on reaching 20 at level 0.05. Neither process uses reference datasets.

## Estimating regressions with the construction score

Both `score` configurations receive the scalar score and the full $Z$, with no supplied conditional means. Within each archived source, two positions have equal scores exactly when their embeddings agree. This makes the scalar and vector independence nulls equivalent on these supports. The score still gives the method a useful direction that a generic vector test would have to find.

- `gcm` applies the generalised covariance measure {cite:p}`gcm` to the score and label. Regress the raw score and label separately on $Z$ in sample using Gaussian kernel ridge with an intercept and ridge 0.1. For residual products $R_i$, compare $\sqrt n\,\bar R/s_R$ to a two-sided standard normal reference. Regression errors can distort this approximation, and positive and negative associations can cancel.
- `blitz` uses BLITZ {cite:p}`blitz` with quadratic ridge regression including interactions, followed by the tree stage and the implementation's moment-based null approximation. The benchmark solves the quadratic fit in the dual form to avoid constructing the full feature covariance matrix. Near interpolation can make subsequent tree choices numerically sensitive.

## Centering the score with known conditional means

All four `score+mean+Y` configurations form $u_i=s_i(X_i)-E_{Q_i}[s_i(X)]$ and $v_i=Y_i-\pi_i$. Each uses a label CRT, recomputing the entire statistic for each new label vector.

- `score_crt` uses the absolute average residual product $|\sum_i u_i v_i|/n$. As in the generalised covariance measure {cite:p}`gcm`, the products measure residual association. Here the benchmark supplies both means and uses a label CRT. Large deviations carry more weight, and opposing directions can cancel.
- `partial_pearson` uses $|\operatorname{cor}(u,v)|$. This Pearson correlation {cite:p}`pearson` subtracts the two sample means and scales by the centered norms. It measures linear association.
- `partial_spearman` uses the absolute Spearman correlation {cite:p}`spearman`. Compute midranks **after** forming residuals and take the absolute Pearson correlation of those midranks. It discards the spacing between values.
- `partial_kendall` uses absolute Kendall $\tau_b$ {cite:p}`kendall`. Divide the concordant minus discordant pair count by the geometric mean of the counts untied in each variable, then take the absolute value. Many ties leave few informative pairs.

All three correlations are set to zero for a constant residual vector. Their calibration depends on the known design. Ordinary correlation tables do not account for this conditional replay.

## Candidate ranks and input randomization

For candidate $x$, let $R_i(x)$ count positions with lower scores minus positions with higher scores. Write $m_i$ for the number of positions and $r_i(x)=R_i(x)/m_i$.

- `mx_pcr` (`rank+X`) adapts the Pearson chi-squared conditional randomization test {cite:p}`pcr`. The benchmark computes the rank distribution directly from the candidate positions. Rank $(2Y_i-1)r_i(X_i)$ within its source, spreading ties uniformly over their probability interval. Under the null the percentiles are independent uniforms. Count them in four equal bins and compare $\sum_{j=1}^4(N_j-32)^2/32$ with 199 multinomial draws of size 128 and equal probabilities, using the inclusive rank above. Coarse bins can hide within-bin changes.
- `mx_likelihood` (`rank+X+Y`) uses a conditional likelihood statistic {cite:p}`likelihood` with a logistic model specified for the benchmark. Set $\operatorname{logit} q_i(x)=\operatorname{logit}\pi_i+2r_i(x)$ and sum the log probabilities assigned to the observed labels. Use an input CRT. The logistic curve is a working model. A different direction of dependence can give small likelihoods even when the labels are informative.

## Weighted rank contrasts

These five `rank+X+Y` configurations adapt the weighted generalised covariance measure {cite:p}`wgcm` using known conditional means, candidate ranks and label randomization. They use the raw contrast $R_i$ and, where specified, its centered square $S_i=m_i(R_i^2-E_{Q_i}[R_i^2])$. The latter compares extreme ranks with central ones. For each feature $F$ and sign weight $w$, form $A_i=F_i(Y_i-\pi_i)w_i$ and compute

$$
T=\max_{F,w}\frac{(\sum_i A_i)^2}{\sum_i A_i^2}.
$$

An all-zero vector contributes zero. A label CRT repeats the maximum in every reference dataset. Each extra weight gives the lowest 64 values of a context summary sign $+1$ and the rest $-1$, breaking ties by original index. The full $Z$ still determines the conditional laws.

- `wg_linear` uses only $R$ with constant weight. Opposite directions can cancel.
- `wg_shape` adds $S$ with constant weight. Both features can still miss changes across contexts.
- `wg_projection` uses both features and adds 128 fixed Gaussian projections of $Z$ to the constant weight. A finite set of directions can miss the relevant split.
- `wg_landmark` uses both features, the constant weight and 128 splits by Euclidean distance to each source embedding in turn. The first landmark exactly reproduces the benchmark's reversal split by design. This gives the test a structural advantage.
- `wg_minus_first` omits only that first landmark. All 128 observations remain. The other 127 landmarks can still align with the reversal split, so this sensitivity check cannot establish performance on arbitrary reversals.
