A statistic measures a pattern in the sample. Calibration asks how often a value at least this extreme would occur under $H_0: X \perp Y \mid Z$. Fix the statistic first, then specify what supplies the null distribution.

## One statistic, three calibrations

For a scalar response, CITBench adapts KCI {cite:p}`kci`. It uses Gaussian kernels on $X$ and $Z$ and a linear response kernel. With $H=I-\mathbf{1}\mathbf{1}^\top/n$, define

$$
R=\lambda H(HK_ZH+\lambda I)^{-1}H,\quad u=RY.
$$

The default penalty is $\lambda=0.001$. The joint kernel lets the signal vary with context. After residualization the quadratic score is

$$
A=R(K_X\circ K_Z)R,\qquad T=\frac{2}{n}u^\top A u.
$$

The factor of two reproduces the centered binary equality kernel for labels in $\{0,1\}$. A linear response kernel can miss a change in variance alone for continuous $Y$. The estimated null mixture uses $M_{ij}=2 A_{ij}u_i u_j/n$. The library returns the score and this matrix separately.

```python
import numpy as np
import citbench as cb
from citbench import calibration

x, y, z = cb.sample("sim384", "direction", 0)
score = cb.kci(x, y, z)
p = calibration.gamma(score.value, *score.moments)
print(score.value, p)
```

## Gamma approximation

Match the first two moments of the estimated weighted chi-square law. Write $\mu=\mathrm{tr}(M)$ and $v=2\sum_{ij} M_{ij}^2$. The shape $k$ and scale $\theta$ are

$$
k=\frac{\mu^2}{v},\qquad \theta=\frac{v}{\mu}.
$$

The upper Gamma tail avoids an eigendecomposition. Matching two moments does not guarantee an accurate upper tail. A zero matrix and zero score give a conservative p-value of one in the adapter. See {cite:t}`kci`, Section 3.4.

## Spectral approximation

Use the eigenvalues of $M$ to simulate $\sum_j \lambda_j U_j^2$ with independent standard normals $U_j$. The simulated tail depends on the estimated spectrum. Increasing the number of draws reduces simulation noise but cannot resolve errors in that approximation. This option is an additional KCI adapter, separate from the archived comparison.

```python
gamma_test = cb.test(cb.kci, "gamma")
spectral_test = cb.test(cb.kci, "spectral", draws=999)
print(gamma_test(x, y, z))
print(spectral_test(x, y, z, rng=np.random.default_rng(173)))
```

## Conditional randomization

The conditional randomization test {cite:p}`crt` keeps $X,Z$ fixed. Generate $B$ independent copies of the response vector under the correct conditional law and apply the same score to all $B+1$ datasets. Count ties against rejection.

$$
p=\frac{1+\sum_{b=1}^{B}\mathbf{1}\{T_b\geq T_0\}}{B+1}.
$$

Conditional exchangeability under the null makes this rank valid. A fitted response model need not provide that property. The KCI adapter caches response-independent matrices and uses a tie tolerance of $10^{-12}$ times the squared range of the pooled responses. This gives the archived tolerance for binary responses and scales with the statistic when the units of Y change. This sampler is specific to the two **simulated** continuous panels.

```python
def sample_y(z, rng):
    """Draw one null response for each simulated conditioning vector."""
    p = z.shape[1]
    mean = np.tanh(z @ ((-1.) ** np.arange(p)) / np.sqrt(p))
    return mean + rng.normal(size=len(z))

crt_test = cb.test(cb.kci, "crt", sample_y=sample_y, draws=199)
methods = {"Gamma": gamma_test, "Spectral": spectral_test, "CRT": crt_test}
null = cb.type1(methods, trials=20, seed=173)
alternative = cb.power(methods, eta=.5, trials=20, seed=173)
```

These 20 trials check the interface. For inference, set the trial count and precision in advance. The CRT uses the true response law. Record this information advantage when interpreting rejection rates.

## Normal approximation and custom scores

The example `ridge_gcm` adapts the generalised covariance measure {cite:p}`gcm`. It splits the sample in half. It fits ridge regressions of the first coordinate of $X$ and the scalar $Y$ on all columns of $Z$ in the first half. On the remaining $m$ rows, let $V_i$ be the product of the two residuals. The signed statistic `ridge_score` is $\sqrt{m}\bar V/s_V$, or zero when the sample standard deviation vanishes. Its two-sided normal approximation depends on regression accuracy. A mean product of zero can also hide nonlinear dependence.

```python
ridge = cb.test(cb.ridge_score, "normal")

def absolute_score(x, y, z):
    """Use both tails of the signed statistic in an upper-tail CRT."""
    return abs(cb.ridge_score(x, y, z))

randomized = cb.test(absolute_score, "crt", sample_y=sample_y)
```

A custom calibration function receives `result` and keyword `rng` and returns a scalar p-value. A CRT statistic must treat all response draws identically. Refit any response-dependent step on every draw. A single scalar cannot supply a Gamma null mean and variance.
