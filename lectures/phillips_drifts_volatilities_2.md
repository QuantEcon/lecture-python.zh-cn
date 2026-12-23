---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.7
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
translation:
  title: 2000年后的漂移与波动率
  headings:
    Overview: 概述
    The model and the sampler: 模型与抽样器
    The extended sample: 扩展样本
    Fitting the extended sample: 对扩展样本的拟合
    Did coefficient drift continue?: 系数漂移是否继续？
    Volatility after the Great Moderation: 大缓和之后的波动率
    Core inflation, the natural rate, and persistence: 核心通货膨胀、自然率与持续性
    Core inflation, the natural rate, and persistence::Two measures of persistence: 两种持续性度量
    What the additional observations change: 新增观测数据带来的变化
    Exercises: 练习
---

(phillips_drifts_volatilities_2)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img
                    style="width:250px;display:inline;"
                    width="250px"
                    src="https://assets.quantecon.org/img/qe-menubar-logo.svg"
                    alt="QuantEcon"
                >
        </a>
</div>
```

# 2000年后的漂移与波动率

```{index} single: Phillips Curve; Drifts and Volatilities after 2000
```

```{contents} Contents
:depth: 2
```

## 概述

{doc}`phillips_drifts_volatilities` 将 {cite:t}`CogleySargent2005` 的贝叶斯向量自回归模型（带有漂移系数和随机波动率）拟合到了1959--2000年美国利率、失业率与通货膨胀的季度数据上。

研究发现波动率和系数都发生了漂移：1980年前后冲击较大，核心通货膨胀和通货膨胀持续性在整个20世纪70年代上升，并在1980年后一起下降。

科格利和萨金特的样本止于2000年，因而错过了金融危机、长期处于零利率下限的阶段、新冠疫情，以及2021--2022年的通货膨胀飙升。

本讲座使用相同的先验和相同的1948--1958年训练样本，重新估计同一模型，数据延伸至最新的完整季度，并提出两个问题。

1. 新的观测数据是否改变了模型对1959--2000年的说法？
2. 近期通货膨胀飙升是否带回了20世纪70年代式的持续性？

代码重复了 {doc}`phillips_drifts_volatilities` 中的内容（其中每一部分都有解释），在此处被折叠起来，以便本讲座可以独立运行。

我们从导入模块和数据地址开始。

```{code-cell} ipython3
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg
from scipy.special import expit
from threadpoolctl import threadpool_limits

# 本讲座中的矩阵很小，因此额外的BLAS线程只会增加开销。
threadpool_limits(1)

archive_url = 'https://github.com/QuantEcon/data-lectures/raw/main/lectures/NEWQDATA.csv'
fred_url = ('https://fred.stlouisfed.org/graph/fredgraph.csv?'
            'id=CPIAUCSL%2CUNRATE%2CTB3MS')
```

## 模型与抽样器

该模型即 {ref}`csdv-model` 中的模型：一个关于名义利率、失业率的logit和通货膨胀的VAR(2)模型，$y_t = X_t^\top\theta_t+\varepsilon_t$，其系数服从随机游走 $\theta_t=\theta_{t-1}+v_t$，其中 $v_t\sim N(0,Q)$，限制为稳定路径，其新息协方差 $R_t=B^{-1}H_tB^{-1\prime}$ 具有随机游走对数波动率。

第一个代码单元构建了模型、数据和先验。

```{code-cell} ipython3
:tags: [hide-input]

n_variables, n_lags = 3, 2
n_regressors = 1 + n_variables * n_lags
n_coefficients = n_variables * n_regressors


def companion_matrix(θ):
    """Return the intercept and companion matrix for one coefficient vector."""
    rows = np.asarray(θ, dtype=float).reshape(n_variables, n_regressors)
    intercept = np.r_[rows[:, 0], np.zeros(n_variables)]
    companion = np.zeros((n_variables * n_lags, n_variables * n_lags))
    companion[:n_variables] = rows[:, 1:]
    companion[n_variables:, :n_variables] = np.eye(n_variables)
    return intercept, companion


def is_stable(θ_path):
    """Test whether every companion root lies strictly inside the unit circle.

    Faddeev-LeVerrier gives each characteristic polynomial, and the Schur-Cohn
    recursion checks its roots without computing them.
    """
    rows = np.asarray(θ_path, dtype=float).reshape(n_variables, n_regressors, -1)
    A = np.zeros((rows.shape[2], 6, 6))
    A[:, :n_variables] = rows[:, 1:].transpose(2, 0, 1)
    A[:, n_variables:, :n_variables] = np.eye(n_variables)
    p = np.ones((len(A), 7))            # det(λI - A) = λ^6 + p_1 λ^5 + ... + p_6
    M = np.zeros_like(A)
    for k in range(1, 7):
        AM = A @ (M + p[:, k - 1, None, None] * np.eye(6))
        p[:, k] = -np.einsum('tii->t', AM) / k
        M = AM
    for m in range(6, 0, -1):
        reflection = p[:, m] / p[:, 0]
        if np.any(np.abs(reflection) >= 1):
            return False
        p = p[:, :m] - reflection[:, None] * p[:, m:0:-1]
    return True


def b_matrix(β):
    """Construct B from β_21, β_31, and β_32."""
    matrix = np.eye(n_variables)
    matrix[1, 0], matrix[2, 0], matrix[2, 1] = β
    return matrix


def innovation_covariance(h, β):
    """Construct R_t = B^{-1} H_t B^{-1}' from one vector of variances."""
    inverse = np.linalg.inv(b_matrix(β))
    return inverse @ np.diag(h) @ inverse.T


def prepare_data(table):
    """Transform a quarterly table and construct the VAR(2) data."""
    ur = table['ur'].to_numpy(dtype=float)
    raw_y = np.column_stack([table['y3'].to_numpy(dtype=float),
                             0.01 * np.log(ur / (1 - ur)),
                             table['dp'].to_numpy(dtype=float)])
    regressors = np.ones((len(raw_y) - n_lags, n_regressors))
    for lag in range(1, n_lags + 1):
        left = 1 + n_variables * (lag - 1)
        regressors[:, left:left + n_variables] = raw_y[n_lags - lag:-lag]
    targets = raw_y[n_lags:]
    dates = table['date'].to_numpy(dtype=float)[n_lags:]
    n_training = 4 * 11 - n_lags - 1          # 1948Q4--1958Q4
    return {'prior_y': targets[:n_training], 'prior_x': regressors[:n_training],
            'dates': dates[n_training:], 'y': targets[n_training:],
            'x': regressors[n_training:]}


def calibrate_prior(model_data, γ_squared=3.5e-4):
    """Calibrate every prior from a constant-coefficient training-sample VAR."""
    y, x = model_data['prior_y'], model_data['prior_x']
    xx_inverse = np.linalg.inv(x.T @ x)
    coefficients = xx_inverse @ x.T @ y
    r_bar = np.cov(y - x @ coefficients, rowvar=False, ddof=1)
    p_bar = np.kron(r_bar, xx_inverse)
    T0 = n_coefficients + 1
    return {'θ_mean': coefficients.T.reshape(-1), 'θ_covariance': p_bar,
            'q_center': γ_squared * p_bar, 'q_scale': T0 * γ_squared * p_bar,
            'q_degrees_freedom': T0, 'log_h_mean': np.log(np.diag(r_bar)),
            'log_h_variance': 10.0, 'β_variance': 10_000.0,
            'σ_degrees_freedom': 1.0, 'σ_scale': 0.01**2}
```

第二个代码单元是 {ref}`csdv-sampler` 中的抽样器：卡特—科恩（Carter-Kohn）系数路径抽样，若不稳定则重新抽样，随后更新 $Q$、波动率尺度 $\sigma$、协方差参数 $\beta$ 以及波动率路径。

```{code-cell} ipython3
:tags: [hide-input]

def stacked_cholesky(matrices):
    """Cholesky factors of a stack of covariance matrices, with tiny jitter."""
    matrices = 0.5 * (matrices + np.swapaxes(matrices, -1, -2))
    scale = np.abs(np.diagonal(matrices, axis1=-2, axis2=-1)).max(axis=-1)
    jitter = 1e-12 * np.maximum(1.0, scale)[..., None, None]
    return np.linalg.cholesky(matrices + jitter * np.eye(matrices.shape[-1]))


def design_matrices(x):
    """Stack the observation matrices X_t' = I_3 kron x_t'."""
    X = np.einsum('ij,tk->tijk', np.eye(n_variables), x)
    return X.reshape(len(x), n_variables, n_coefficients)


def kalman_forward(y, x, q, r, prior):
    """Kalman filter for θ_t given Q and R_1, ..., R_T."""
    T, k = len(y), n_coefficients
    X = design_matrices(x)
    means = np.empty((T + 1, k))
    covariances = np.empty((T + 1, k, k))
    predicted = np.empty((T + 1, k, k))
    means[0], covariances[0] = prior['θ_mean'], prior['θ_covariance']
    for t in range(T):
        p = covariances[t] + q
        px = p @ X[t].T
        gain = np.linalg.solve(X[t] @ px + r[t], px.T).T
        means[t + 1] = means[t] + gain @ (y[t] - X[t] @ means[t])
        c = p - gain @ px.T
        covariances[t + 1] = 0.5 * (c + c.T)
        predicted[t + 1] = p
    return means, covariances, predicted


def draw_coefficient_path(current, y, x, q, h, β, prior, rng,
                          max_passes=50):
    """Redraw the Carter-Kohn path until it is stable (else keep current)."""
    b_inverse = np.linalg.inv(b_matrix(β))
    r = np.einsum('ij,tj,kj->tik', b_inverse, h, b_inverse)
    means, covariances, predicted = kalman_forward(y, x, q, r, prior)
    gains = np.swapaxes(np.linalg.solve(predicted[1:], covariances[:-1]), 1, 2)
    roots = stacked_cholesky(np.concatenate((
        covariances[:-1] - covariances[:-1] @ np.swapaxes(gains, 1, 2),
        covariances[-1:])))
    T = len(y)
    for passes in range(1, max_passes + 1):
        noise = np.einsum('tij,tj->ti', roots, rng.standard_normal(means.shape))
        path = np.empty_like(means)
        path[T] = means[T] + noise[T]
        for t in range(T - 1, -1, -1):
            path[t] = means[t] + gains[t] @ (path[t + 1] - means[t]) + noise[t]
        if is_stable(path.T):
            return path.T, passes
    return current, max_passes + 1


def draw_q(θ_path, prior, rng):
    """Inverse-Wishart draw of Q given the increments (Bartlett decomposition)."""
    increments = np.diff(θ_path, axis=1)
    scale = prior['q_scale'] + increments @ increments.T
    degrees_freedom = prior['q_degrees_freedom'] + increments.shape[1]
    k = len(scale)
    A = np.tril(rng.standard_normal((k, k)), -1)
    A[np.diag_indices(k)] = np.sqrt(rng.chisquare(degrees_freedom - np.arange(k)))
    M = np.linalg.solve(A, np.linalg.cholesky(scale).T).T
    return M @ M.T


def var_residuals(y, x, θ_path):
    """VAR residuals at dates 1, ..., T for a path θ_0, ..., θ_T."""
    coefficients = θ_path[:, 1:].T.reshape(len(y), n_variables, n_regressors)
    return y - np.einsum('tk,tnk->tn', x, coefficients)


def draw_σ(h, prior, rng):
    """Inverse-gamma draws of the log-volatility innovation variances."""
    increments = np.diff(np.log(h), axis=0)
    shape = (prior['σ_degrees_freedom'] + len(increments)) / 2
    scale = (prior['σ_scale'] + np.sum(increments**2, axis=0)) / 2
    return np.sqrt(scale / rng.gamma(shape, 1.0, size=n_variables))


def draw_β(residuals, h, prior, rng):
    """Gaussian draws of the free elements of B."""
    β = np.empty(3)
    for equation, slots in ((1, slice(0, 1)), (2, slice(1, 3))):
        standardized = residuals / np.sqrt(h[1:, equation])[:, None]
        regressors = -standardized[:, :equation]
        covariance = np.linalg.inv(np.eye(equation) / prior['β_variance']
                                   + regressors.T @ regressors)
        mean = covariance @ regressors.T @ standardized[:, equation]
        β[slots] = mean + np.linalg.cholesky(covariance) @ (
            rng.standard_normal(equation))
    return β


def draw_volatility_path(h, residuals, β, σ, prior, rng):
    """Jacquier-Polson-Rossi single-site updates of log h_0, ..., log h_T."""
    T = len(residuals)
    squared = (residuals @ b_matrix(β).T)**2
    old, new = np.log(h), np.empty_like(h)
    variance = σ**2
    v0 = (prior['log_h_variance'] * variance
          / (variance + prior['log_h_variance']))
    new[0] = v0 * (prior['log_h_mean'] / prior['log_h_variance']
                   + old[1] / variance) + np.sqrt(v0) * rng.standard_normal(3)
    z = rng.standard_normal((T, n_variables))
    log_u = np.log(rng.random((T, n_variables)))
    for t in range(1, T + 1):
        if t < T:
            proposal = (0.5 * (new[t - 1] + old[t + 1])
                        + np.sqrt(variance / 2) * z[t - 1])
        else:
            proposal = new[t - 1] + σ * z[t - 1]
        log_ratio = 0.5 * (old[t] - proposal) + 0.5 * squared[t - 1] * (
            np.exp(-old[t]) - np.exp(-proposal))
        new[t] = np.where(log_u[t - 1] <= log_ratio, proposal, old[t])
    return np.exp(new)


def run_sampler(y, x, prior, n_sweeps, burn, thin, seed, warmup=200):
    """Simulate the stability-restricted posterior; keep every thin-th sweep."""
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    T = len(y)
    θ = np.repeat(prior['θ_mean'][:, None], T + 1, axis=1)
    residuals = var_residuals(y, x, θ)
    changes = np.diff(y, axis=0)
    h = np.exp(np.vstack((
        np.tile(prior['log_h_mean'], (2, 1)),
        np.log(np.maximum((changes - changes.mean(axis=0))**2, 1e-300)))))
    β = np.zeros(3)
    for _ in range(warmup):
        σ = draw_σ(h, prior, rng)
        β = draw_β(residuals, h, prior, rng)
        h = draw_volatility_path(h, residuals, β, σ, prior, rng)
    q = prior['q_center']
    n_keep = len(range(burn, n_sweeps, thin))
    draws = {'θ': np.empty((n_keep, n_coefficients, T)),
             'h': np.empty((n_keep, T, n_variables)),
             'β': np.empty((n_keep, 3)),
             'Q': np.empty((n_keep, n_coefficients, n_coefficients))}
    trace_q = np.empty(n_sweeps)
    passes = np.empty(n_sweeps, dtype=int)
    for sweep in range(n_sweeps):
        θ, passes[sweep] = draw_coefficient_path(θ, y, x, q, h, β, prior, rng)
        q = draw_q(θ, prior, rng)
        residuals = var_residuals(y, x, θ)
        σ = draw_σ(h, prior, rng)
        β = draw_β(residuals, h, prior, rng)
        h = draw_volatility_path(h, residuals, β, σ, prior, rng)
        trace_q[sweep] = np.trace(q)
        if sweep >= burn and (sweep - burn) % thin == 0:
            j = (sweep - burn) // thin
            draws['θ'][j], draws['h'][j] = θ[:, 1:], h[1:]
            draws['β'][j], draws['Q'][j] = β, q
    draws.update(trace_q=trace_q, passes=passes,
                 minutes=(time.perf_counter() - started) / 60)
    return draws
```

第三个代码单元计算 {ref}`csdv-results` 中的统计摘要：$R_t$ 的后验均值、核心通货膨胀与自然率，以及归一化通货膨胀谱 $g_{\pi\pi}(\omega,t)$。

```{code-cell} ipython3
:tags: [hide-input]

def mean_innovation_covariance(h_draws, β_draws):
    """E(R_t | T): the average of B^{-1} H_t B^{-1}' over retained draws."""
    b_inverse = np.linalg.inv(np.stack([b_matrix(β) for β in β_draws]))
    total = np.einsum('dij,dtj,dkj->tik', b_inverse, h_draws, b_inverse,
                      optimize=True)
    return total / len(β_draws)


def local_means(θ_path):
    """Core inflation (annual rate) and the natural unemployment rate."""
    θ_path = np.asarray(θ_path, dtype=float).reshape(n_coefficients, -1)
    core, natural = np.empty(θ_path.shape[1]), np.empty(θ_path.shape[1])
    for t, θ in enumerate(θ_path.T):
        intercept, companion = companion_matrix(θ)
        m = np.linalg.solve(np.eye(6) - companion, intercept)
        core[t], natural[t] = 4 * m[2], expit(100 * m[1])
    return core, natural


def inflation_spectrum(θ, covariance, frequencies):
    """Inflation power f(ω) and normalized power g(ω) at one date."""
    _, companion = companion_matrix(θ)
    innovation = np.zeros((6, 6))
    innovation[:3, :3] = covariance
    variance = linalg.solve_discrete_lyapunov(companion, innovation)[2, 2]
    power = np.empty(len(frequencies))
    for j, frequency in enumerate(frequencies):
        transfer = np.linalg.inv(
            np.eye(6) - companion * np.exp(-2j * np.pi * frequency))
        power[j] = np.real(transfer @ innovation @ transfer.conj().T)[2, 2]
    return power / (2 * np.pi), power / (2 * np.pi * variance)


def posterior_feature_draws(draws, indices):
    """Core inflation, the natural rate, and g(0) at selected dates, by draw."""
    n_draws = len(draws['β'])
    core = np.empty((len(indices), n_draws))
    natural, persistence = np.empty_like(core), np.empty_like(core)
    for d in range(n_draws):
        θ_d = draws['θ'][d][:, indices]
        core[:, d], natural[:, d] = local_means(θ_d)
        for row, t in enumerate(indices):
            covariance = innovation_covariance(draws['h'][d][t], draws['β'][d])
            persistence[row, d] = inflation_spectrum(
                θ_d[:, row], covariance, [0.0])[1][0]
    return {'core': 100 * core, 'natural': 100 * natural,
            'persistence': persistence}


def integrated_autocorrelation_time(x, c=5):
    """Sokal's adaptive-window estimate of the integrated autocorrelation time."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    spectrum = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
    τ = 2 * np.cumsum(acf / acf[0]) - 1
    window = np.flatnonzero(np.arange(n) >= c * τ)
    return τ[window[0]] if window.size else τ[-1]   # chain too short for the window
```

## 扩展样本

我们保留了科格利与萨金特归档数据中至2000年第四季度的部分，并从FRED追加了更新的观测数据：经季节调整的[CPI][fred-cpi]、经季节调整的[失业率][fred-unemployment]，以及[三个月期国库券利率][fred-interest]。

[fred-cpi]: https://fred.stlouisfed.org/series/CPIAUCSL
[fred-unemployment]: https://fred.stlouisfed.org/series/UNRATE
[fred-interest]: https://fred.stlouisfed.org/series/TB3MS

转换方式和季度内时序安排保持不变：CPI取自每个季度的第三个月，失业率为三个月平均值，利率取自第一个月。

保留1948--2000年的归档数据意味着对旧数据的修订不会被误认为是新季度中的信息；首个追加的通货膨胀率同时使用了2000年第四季度和2001年第一季度经过修订的CPI水平。

正如[美国劳工统计局（BLS）所指出的](https://www.bls.gov/web/empsit/cpsee_e12.pdf)，由于联邦政府停摆，2025年10月的失业率从未被采集，因此2025年第四季度缺少其中一个月的数据。

我们并未让样本永久止步于2025年第三季度，而是通过在相邻月份间线性插值填补孤立缺失的月份，并打印出被填补的月份。

然后，样本会自动止于所有三个序列都完整的最后一个季度。

```{code-cell} ipython3
archive = pd.read_csv(archive_url)
fred = pd.read_csv(fred_url, parse_dates=['observation_date'],
                   index_col='observation_date')

unrate = fred['UNRATE'].dropna()
unrate = unrate.reindex(pd.date_range(unrate.index[0], unrate.index[-1],
                                      freq='MS'))
filled_months = list(unrate.index[unrate.isna()].strftime('%Y-%m'))
unrate = unrate.interpolate(limit=1, limit_area='inside')


def by_quarter(series, months):
    """Observations from the given months of each quarter, indexed by quarter."""
    picked = series[series.index.month.isin(months)].dropna()
    picked.index = picked.index.to_period('Q')
    return picked


month_counts = unrate.groupby(unrate.index.to_period('Q')).count()
table = pd.concat({
    'interest': by_quarter(fred['TB3MS'], (1, 4, 7, 10)),
    'cpi': by_quarter(fred['CPIAUCSL'], (3, 6, 9, 12)),
    'unemployment': unrate.groupby(unrate.index.to_period('Q')).mean()[
        month_counts == 3],
}, axis=1)
table['y3'] = table['interest'] / (400 - table['interest'])
table['ur'] = table['unemployment'] / 100
table['dp'] = np.log(table['cpi']).diff()
table['date'] = table.index.year + (table.index.quarter - 1) / 4

extension = table.loc['2001Q1':, ['date', 'y3', 'ur', 'dp']]
incomplete = extension.index[extension.isna().any(axis=1)]
if len(incomplete):
    extension = extension.loc[:incomplete[0] - 1]
spliced = pd.concat((archive, extension.reset_index(drop=True)),
                    ignore_index=True)
assert np.allclose(np.diff(spliced['date']), 0.25)
sample_end = extension.index[-1]

print('months filled by interpolation:', filled_months)
print('last quarter of the sample:', sample_end)
```

下图展示了数据，虚线标注了科格利与萨金特样本的终点。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Observed $\pi_t$, $u_t$, and $i_t$ in the extended sample
    name: fig-csdv2-data
---
shown = spliced[spliced['date'] >= 1959]
fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
axes[0].plot(shown['date'], 400 * shown['dp'], lw=2)
axes[0].set_ylabel('inflation (annual %)')
axes[1].plot(shown['date'], 100 * shown['ur'], lw=2)
axes[1].set_ylabel('unemployment (%)')
axes[2].plot(shown['date'], 400 * shown['y3'] / (1 + shown['y3']), lw=2)
axes[2].set_ylabel('interest (annual %)')
axes[2].set_xlabel('year')
for ax in axes:
    ax.axvline(2000.75, color='0.6', ls='--', lw=1)
plt.tight_layout()
plt.show()
```

这段扩展数据增加了金融危机衰退期、疫情期间季度失业率的飙升、2021--2022年的短暂通货膨胀飙升，以及两段近零利率的长期阶段。

由于通货膨胀是由季度变化年化得到的，孤立的波动看起来会显得很大，但近期的飙升远比20世纪70年代的持续上升要短得多。

## 对扩展样本的拟合

样本现在长得多，在其上抽取稳定的系数路径也困难得多，因此一次扫描的成本要比 {doc}`phillips_drifts_volatilities` 中高出好几倍。

为了限制成本，一次扫描在保留当前路径之前最多尝试50次反向传递，这仍然使后验保持不变（表格报告了这种情况发生的频率），我们运行10000次扫描，舍弃前1000次，并在剩余部分每隔5次保留一次。

```{code-cell} ipython3
data = prepare_data(spliced)
prior = calibrate_prior(data)
burn = 1_000
posterior = run_sampler(data['y'], data['x'], prior,
                        n_sweeps=10_000, burn=burn, thin=5, seed=42)

dates = data['dates']
years = np.floor(dates + 1e-8).astype(int)
annual = np.array([np.flatnonzero(years == year)[-1]
                   for year in np.unique(years)])
trace_q = posterior['trace_q'][burn:]
τ = integrated_autocorrelation_time(trace_q)
passes = posterior['passes'][burn:]

pd.Series({
    'run time (minutes)': posterior['minutes'],
    'quarters in the estimation sample': len(dates),
    'retained draws': len(posterior['β']),
    'mean backward passes per sweep': passes.mean(),
    'sweeps that kept the current path': np.sum(passes > 50),
    'autocorrelation time of tr(Q)': τ,
    'effective sample size of tr(Q)': len(trace_q) / τ,
}, name='value').to_frame().round(3)
```

正如 {doc}`phillips_drifts_volatilities` 中那样，马尔可夫链在 $Q$ 的方向上移动缓慢，而扫描次数较少时，$\operatorname{tr}(Q)$ 的有效样本量更小，因此依赖于 $Q$ 的量会带有较大的蒙特卡洛误差；正文仅依赖于在使用其他随机种子的运行中依然成立的特征。

## 系数漂移是否继续？

直方图显示了烧入期后每次扫描中的 $\operatorname{tr}(Q)$ 值。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Posterior $\operatorname{tr}(Q)$ in the extended sample and prior $\operatorname{tr}(\bar Q)$
    name: fig-csdv2-drift-rate
---
fig, ax = plt.subplots()
ax.hist(trace_q, bins=50, histtype='step', lw=2)
ax.axvline(np.trace(prior['q_center']), color='C1', lw=2,
           label=r'prior $\mathrm{tr}(\bar Q)$')
ax.set_xlabel(r'$\mathrm{tr}(Q)$')
ax.set_ylabel('sweeps')
ax.legend()
plt.show()
```

下表给出了该图背后的数字。

```{code-cell} ipython3
q_eigenvalues = np.linalg.eigvalsh(posterior['Q'].mean(axis=0))[::-1]
pd.Series({
    'posterior mean of tr(Q)': trace_q.mean(),
    'smallest tr(Q) / tr(Q bar)': trace_q.min() / np.trace(prior['q_center']),
    'share of the first principal component': q_eigenvalues[0] / q_eigenvalues.sum(),
    'share of the first three': q_eigenvalues[:3].sum() / q_eigenvalues.sum(),
}, name='value').to_frame().round(3)
```

漂移率比 {doc}`phillips_drifts_volatilities` 中1959--2000年的拟合结果大了好几倍，且漂移集中在更少的方向上。

马尔可夫链对这个后验的探索非常缓慢：在使用其他随机种子的运行中，$\operatorname{tr}(Q)$ 的后验均值相差超过两倍，尽管它始终是1959--2000年数值的数倍。

一个可能的原因是疫情：2020年第二季度失业率的logit值跳升了数十个新息标准差，远远超出随机游走波动率在一个季度内所能吸收的范围，因此部分跳升被归因于系数本身。

由于 $Q$ 是整个样本期内单一的漂移协方差，这张直方图本身无法说明2000年之后漂移是放缓还是加快了；为此，我们需要考察系数所隐含的内容。

## 大缓和之后的波动率

新息标准差和相关系数来自后验均值 $\mathbb{E}(R_t\mid T)$，与 {doc}`phillips_drifts_volatilities` 中相同。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Standard deviations and correlations implied by $E(R_t\mid T)$, extended sample
    name: fig-csdv2-volatility-correlation
---
r_mean = mean_innovation_covariance(posterior['h'], posterior['β'])
sd = 1e4 * np.sqrt(np.diagonal(r_mean, axis1=1, axis2=2))


def correlation(left, right):
    return r_mean[:, left, right] / np.sqrt(r_mean[:, left, left]
                                            * r_mean[:, right, right])


fig, axes = plt.subplots(3, 2, figsize=(9, 8), sharex=True)
for row, (index, label) in enumerate(((0, 'Nominal interest'),
                                      (2, 'Inflation'), (1, 'Unemployment'))):
    axes[row, 0].plot(dates, sd[:, index], lw=2)
    axes[row, 0].set_title(label)
for row, (left, right, label) in enumerate(((0, 1, 'Interest--unemployment'),
                                            (0, 2, 'Interest--inflation'),
                                            (2, 1, 'Inflation--unemployment'))):
    axes[row, 1].plot(dates, correlation(left, right), lw=2)
    axes[row, 1].set_title(label)
for ax in axes.flat:
    ax.axvline(2000.75, color='0.6', ls='--', lw=1)
axes[1, 0].set_ylabel(r'standard deviation $\times 10^4$')
axes[1, 1].set_ylabel('correlation')
axes[-1, 0].set_xlabel('year')
axes[-1, 1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

下表给出了该图背后的数字。

```{code-cell} ipython3
pd.DataFrame({
    'peak date': [dates[np.argmax(sd[:, i])] for i in range(3)],
    'standard deviation at the end': sd[-1],
}, index=['interest', 'unemployment', 'inflation']).round(2)
```

沃尔克时期仍然主导着利率新息，金融危机产生了最大的通货膨胀新息，而疫情产生了远大于其他时期的失业率新息，同时伴随着通货膨胀—失业率相关系数的剧烈摆动。

因此，近期事件极大地改变了简约式冲击的规模和构成，这是坏运气成分的直接证据，尽管简约式新息并非结构性冲击。

广义新息方差 $\log|\mathbb{E}(R_t\mid T)|$ 概括了向前一步的总体不确定性。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Generalized innovation variance $\log |E(R_t\mid T)|$, extended sample
    name: fig-csdv2-total-variance
---
logdet_r = np.linalg.slogdet(r_mean)[1]
fig, ax = plt.subplots()
ax.plot(dates, logdet_r, lw=2)
ax.axvline(2000.75, color='0.6', ls='--', lw=1)
ax.set_xlabel('year')
ax.set_ylabel(r'$\log |E(R_t\mid T)|$')
plt.show()
```

下表给出了该图背后的数字。

```{code-cell} ipython3
def period_mean(values, first, last):
    """Average a quarterly series over the years first, ..., last."""
    return values[(years >= first) & (years <= last)].mean()


display_periods = {'1980--1982': (1980, 1982), '1990--2000': (1990, 2000),
                   '2010--2015': (2010, 2015), '2020--2021': (2020, 2021)}


def extreme(values, first, last, statistic):
    return statistic(values[(years >= first) & (years <= last)])


pd.DataFrame({
    'interest innovation sd (basis points)': [
        period_mean(sd[:, 0], *p) for p in display_periods.values()],
    'interest-inflation correlation': [
        period_mean(correlation(0, 2), *p) for p in display_periods.values()],
    'log |E(R_t | T)|, max or min': [
        extreme(logdet_r, 1980, 1982, np.max), extreme(logdet_r, 1990, 2000, np.min),
        extreme(logdet_r, 2010, 2015, np.min), extreme(logdet_r, 2020, 2021, np.max)],
}, index=display_periods.keys()).round(3)
```

联合新息方差在金融危机期间上升，在2010年代初跌至谷底（低于其20世纪90年代的低点），并在2020年跳升至高于其1981年峰值的水平，随后又回落。

这个谷底并不是第二次大缓和。

在零利率下限阶段，国库券利率几乎没有变动，因此其新息几乎消失，并与通货膨胀新息失去了相关性，如表所示，对数行列式也随之崩塌。

出于同样的原因，基于短期利率的政策积极性度量在2008年之后几乎不包含信息，我们在此不作计算。

(csdv2_persistence)=
## 核心通货膨胀、自然率与持续性

我们从每个保留的抽样中计算核心通货膨胀、自然率以及 $g_{\pi\pi}(0,t)$，与 {ref}`csdv_persistence` 中的做法相同。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Posterior medians and pointwise 90 percent intervals for $\bar\pi_t$, $\bar u_t$, and $g_{\pi\pi}(0,t)$, extended sample
    name: fig-csdv2-feature-uncertainty
---
feature_draws = posterior_feature_draws(posterior, annual)
medians = {key: np.median(value, axis=1) for key, value in feature_draws.items()}

fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, (key, ylabel) in zip(axes, (('core', 'core inflation (%)'),
                                    ('natural', 'natural rate (%)'),
                                    ('persistence', r'$g_{\pi\pi}(0,t)$'))):
    lower, upper = np.quantile(feature_draws[key], (0.05, 0.95), axis=1)
    line, = ax.plot(dates[annual], medians[key], lw=2)
    ax.fill_between(dates[annual], lower, upper, color=line.get_color(),
                    alpha=0.2)
    ax.axvline(2000.75, color='0.6', ls='--', lw=1)
    ax.set_ylabel(ylabel)
axes[2].axhline(1 / (2 * np.pi), color='0.45', ls=':', lw=1)
axes[-1].set_xlabel('year')
plt.tight_layout()
plt.show()
```

底部面板中的点线表示白噪声数值 $1/(2\pi)$。

该表按时期概括了后验中位数。

```{code-cell} ipython3
annual_years = years[annual]


def median_summary(key, first, last, statistic=np.mean):
    """Apply a statistic to the annual posterior medians over first, ..., last."""
    mask = (annual_years >= first) & (annual_years <= last)
    return statistic(medians[key][mask])


core_peak = np.argmax(medians['core'] * (annual_years <= 2000))
pd.Series({
    'core inflation, 1970s peak (%)': medians['core'][core_peak],
    'year of the core peak': annual_years[core_peak],
    'natural rate, 1970--1979 range (%)': (
        f"{median_summary('natural', 1970, 1979, np.min):.1f}--"
        f"{median_summary('natural', 1970, 1979, np.max):.1f}"),
    'g(0), 1970--1979 mean': median_summary('persistence', 1970, 1979),
    'last year before 2001 with g(0) > 1': annual_years[
        (annual_years <= 2000) & (medians['persistence'] > 1)].max(),
    'core inflation, 2001--2019 range (%)': (
        f"{median_summary('core', 2001, 2019, np.min):.1f}--"
        f"{median_summary('core', 2001, 2019, np.max):.1f}"),
    'core inflation, 2020 onward mean (%)': median_summary('core', 2020, 2100),
    'g(0), 2001--2019 mean': median_summary('persistence', 2001, 2019),
    'g(0), 2020 onward mean': median_summary('persistence', 2020, 2100),
}, name='posterior median').to_frame()
```

增加四分之一个世纪的数据，大大改变了对1959--2000年历史的估计。

由于漂移率更大，许多抽样使20世纪70年代末VAR模型的一个根接近单位圆，因此核心通货膨胀与自然率在1979年前后的中位数高于 {doc}`phillips_drifts_volatilities` 中的结果，在某些运行中甚至高得多，其区间非常宽，且持续性在1980年或更晚之前一直保持在1以上。

这些数字有多大取决于马尔可夫链在 $Q$ 的尾部游走得有多远，不同随机种子的运行结果差异很大；在所有运行中都保持一致的是其形态：核心通货膨胀和持续性在20世纪70年代上升，并在80年代初崩塌。

2000年以后的情形则平静而稳健。

核心通货膨胀保持在约4%以下，持续性保持在接近白噪声的数值附近，除了2020--2021年前后的短暂上升——这一上升远小于20世纪70年代的情况，并很快逆转。

2021--2022年一连串大规模的通货膨胀新息使测得的通货膨胀在数个季度内保持高位，而没有出现模型在20世纪70年代发现的那种强传播效应。

所有频率上的归一化谱显示出同样的情形。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Normalized inflation spectrum $g_{\pi\pi}(\omega,t)$, extended sample
    name: fig-csdv2-spectrum
---
θ_mean = posterior['θ'].mean(axis=0)
frequencies = np.linspace(0, 0.5, 41)
normalized = np.column_stack([
    inflation_spectrum(θ_mean[:, t], r_mean[t], frequencies)[1]
    for t in range(len(dates))
])
fig, ax = plt.subplots(figsize=(8, 4))
image = ax.pcolormesh(dates, frequencies, np.log10(normalized), shading='auto')
ax.axvline(2000.75, color='0.9', ls='--', lw=1)
ax.set_xlabel('year')
ax.set_ylabel('cycles per quarter')
fig.colorbar(image, ax=ax, label=r'$\log_{10} g_{\pi\pi}(\omega,t)$')
plt.show()
```

归一化谱在20世纪60年代末到80年代初之间有一条低频脊，而在2000年之后，只在2020年前后出现了一条短暂的脊：近期通货膨胀飙升主要表现为大规模冲击，而不是持久增强的传播效应。

### 两种持续性度量

{doc}`phillips_lost_conquest` 为美联储设定了一个学习模型，在该模型中，感知持续性是对*同比*通货膨胀关于其自身滞后项（按季度采样）回归的系数。

同比变化率存在重叠：相邻的数值共享其四个季度中的三个季度。

即使季度通货膨胀是白噪声，按季度采样的同比通货膨胀也会有 $3/4$ 的一阶自相关，因此基于它的持续性度量会被推向1，且下降得比基于季度变化率的度量更晚、更小。

下一个代码单元逐期比较了我们数据中两种通货膨胀率的最小二乘 $AR(1)$ 系数；{ref}`lc_ex5` 在季度通货膨胀上重新运行了该讲座中学习型美联储的模型。

```{code-cell} ipython3
cpi_inflation = pd.Series(400 * spliced['dp'].to_numpy(), index=spliced['date'])
year_over_year = cpi_inflation.rolling(4).mean()


def ar1_coefficient(series, first, last):
    """Least-squares AR(1) slope over the years first, ..., last."""
    z = series[(series.index >= first) & (series.index < last + 1)].dropna()
    X = np.column_stack((np.ones(len(z) - 1), z.to_numpy()[:-1]))
    return np.linalg.lstsq(X, z.to_numpy()[1:], rcond=None)[0][1]


periods = ((1960, 1969), (1970, 1979), (1985, 1999), (2000, 2019), (2020, 2100))
pd.DataFrame({
    'quarterly inflation': [ar1_coefficient(cpi_inflation, *p) for p in periods],
    'year-over-year inflation': [ar1_coefficient(year_over_year, *p)
                                 for p in periods],
}, index=['1960s', '1970s', '1985--1999', '2000--2019', '2020 onward']).round(2)
```

同比通货膨胀的 $AR(1)$ 系数在20世纪60和70年代接近1，并且在1985年之后乃至2000--2019年间仍保持高位，而季度通货膨胀的对应系数却接近于零。

这种重叠既抬高了同比度量，又钝化了其下降，这正是为什么 {doc}`phillips_lost_conquest` 中的感知持续性比此处以及 {doc}`phillips_drifts_volatilities` 中的季度度量下降得更晚、更少。

## 新增观测数据带来的变化

额外四分之一个世纪的数据加强了近期坏运气的证据。

- 它增加了大波动率事件：金融危机期间的通货膨胀波动和疫情期间的失业率波动，以及一段短期利率几乎不能说明政策信息的零利率下限时期。
- 近期通货膨胀飙升并未带回20世纪70年代式的传播效应：2000年以后持续性保持在接近白噪声的水平，核心通货膨胀保持低位。
- 漂移率（以及随之而来的20世纪70年代估计历史）变得更加难以确定：后验在比1959--2000年拟合结果快得多的漂移速度上赋予了权重，而对于讲座来说足够短的马尔可夫链无法可靠地探索这一尾部，因此依赖于 $Q$ 的数值不应被按字面接受。

{doc}`phillips_drifts_volatilities` 中所记录的早期漂移形态依然成立：持续性和核心通货膨胀仍在20世纪70年代上升，并在80年代初下降。

下一讲，也是最后一讲 {doc}`phillips_lost_conquest`，回到学习型美联储的话题：它探讨了关于持续性和菲利普斯曲线斜率的漂移信念——{doc}`phillips_learning` 和 {doc}`phillips_priors` 所建模的那种信念——是否有助于解释美联储对2021--2022年通货膨胀反应迟缓的原因，以及美国征服通货膨胀的成果是否因此丧失。

## 练习

```{exercise}
:label: csdv2_ex1

{cite:t}`Sims2001comment` 指出，*滤波*得到的漂移系数估计即使在真实系数恒定的情况下也会漂移，这正是 {cite:t}`CogleySargent2005` 报告*平滑*估计的原因。

模拟 $y_t=\rho_t y_{t-1}+w_t$，$w_t\sim N(0,1)$，共 $T=168$ 个季度，分为两种情形：(a) 对所有 $t$，$\rho_t=0.5$；(b) $\rho_t$ 为随机游走，起始值为 $0.5$，新息方差为 $4\times 10^{-4}$。

在每种情形下，运行 {doc}`kalman` 中的标量卡尔曼滤波器，将 $\rho_t$ 视为新息方差为 $q=4\times 10^{-4}$ 的随机游走，起始均值为0，方差为1，然后运行 {ref}`csdv-appendix` 中的平滑器。

比较真实路径、滤波路径和平滑路径各自沿时间维度计算的标准差，忽略前20个季度。

如果滤波器假设 $q=0$，平滑路径会是什么样子？

在样本的最后日期，平滑估计和滤波估计重合。

这对本讲座中涉及2020年代的估计有什么含义？
```

```{solution-start} csdv2_ex1
:class: dropdown
```

以下是一种解法。

```{code-cell} ipython3
def tvp_ar1(T, ρ0, q, rng):
    """Simulate y_t = ρ_t y_{t-1} + w_t with ρ_t a random walk."""
    ρ = ρ0 + np.r_[0, np.cumsum(np.sqrt(q) * rng.standard_normal(T))]
    y = np.zeros(T + 1)
    for t in range(1, T + 1):
        y[t] = ρ[t] * y[t - 1] + rng.standard_normal()
    return y, ρ


def filter_and_smooth(y, q, mean0=0.0, var0=1.0):
    """Scalar Kalman filter and Rauch-Tung-Striebel smoother for ρ_t."""
    T = len(y) - 1
    m, P, P_pred = np.empty(T + 1), np.empty(T + 1), np.empty(T + 1)
    m[0], P[0] = mean0, var0
    for t in range(1, T + 1):
        P_pred[t] = P[t - 1] + q
        K = P_pred[t] * y[t - 1] / (y[t - 1]**2 * P_pred[t] + 1)
        m[t] = m[t - 1] + K * (y[t] - y[t - 1] * m[t - 1])
        P[t] = P_pred[t] - K * y[t - 1] * P_pred[t]
    s = m.copy()
    for t in range(T - 1, -1, -1):
        s[t] = m[t] + P[t] / P_pred[t + 1] * (s[t + 1] - m[t])
    return m, s


rng = np.random.default_rng(3)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
rows = {}
for ax, (q_true, title) in zip(axes, ((0.0, r'constant $\rho$'),
                                      (4e-4, r'drifting $\rho$'))):
    y, ρ = tvp_ar1(168, 0.5, q_true, rng)
    filtered, smoothed = filter_and_smooth(y, q=4e-4)
    _, flat = filter_and_smooth(y, q=0.0)
    for path, label in ((ρ, 'true'), (filtered, 'filtered'),
                        (smoothed, 'smoothed')):
        ax.plot(path[1:], lw=2 if label == 'true' else 1.5, label=label)
    ax.set_title(title)
    ax.set_xlabel('quarter')
    rows[title] = {'true': ρ[20:].std(), 'filtered': filtered[20:].std(),
                   'smoothed': smoothed[20:].std(),
                   'smoothed, q = 0': flat[20:].std()}
axes[0].set_ylabel(r'$\rho_t$')
axes[0].legend()
plt.tight_layout()
plt.show()
```

下表给出了该图背后的数字。

```{code-cell} ipython3
pd.DataFrame(rows).T.round(3)
```

当 $\rho$ 恒定时，滤波估计会漂移，其沿时间维度的标准差是平滑估计标准差的数倍，而平滑估计几乎是平坦的；这正是西姆斯所指出的问题。

当 $\rho$ 漂移时，滤波路径在漂移基础上添加了暂时性噪声，而平滑路径则比真实值更平滑。

当 $q=0$ 时，平滑器会得出一条完全平坦的路径，如科格利与萨金特的脚注16所述：反向传递的 $J_t=1$ 且没有噪声，因此每个日期都得到了样本末期的估计值。

在样本接近末期时，平滑器几乎没有后续观测可供借鉴，因此它的估计表现得更像滤波估计，在最后一个日期它们就是滤波估计本身。

因此，本讲座中关于2020年代的估计携带了一些西姆斯所警告的那种暂时性游移，随着新季度数据的到来，它们将被修订，这也是谨慎看待 {ref}`csdv2_persistence` 中端点区间的又一个理由。

```{solution-end}
```

```{exercise}
:label: csdv2_ex2

对以随机游走漂移的系数运行卡尔曼滤波，其行为类似于恒定增益最小二乘法，本练习要探讨这一隐含增益有多大。

1. 对于局部水平模型 $y_t=\mu_t+w_t$，$\mu_t=\mu_{t-1}+v_t$，其中 $\mathbb{V}[w_t]=1$ 且 $\mathbb{V}[v_t]=q$，证明稳态预测方差为 $p=(q+\sqrt{q^2+4q})/2$，稳态卡尔曼增益为 $K=p/(1+p)\approx\sqrt q$（对较小的 $q$ 而言）。
   对 $q\in\{10^{-4},10^{-3},10^{-2}\}$ 迭代里卡蒂方程，以数值方式验证这一结果。
2. 固定 $Q$ 和 $R_t$ 为其后验均值，对21个系数运行 {ref}`csdv-appendix` 中的卡尔曼滤波器。
   在每个日期计算 $w_t$，即更新后的通货膨胀拟合值赋予最新通货膨胀预测误差的权重，它是 $X_t^\top K_t$ 的 $(3,3)$ 元素。
3. 在恒定增益最小二乘法下，该权重等于增益乘以 $x_t^\top R^{-1}x_t$，其中 $R$ 为回归变量的二阶矩矩阵，而 $x_t^\top R^{-1}x_t$ 的均值为 $k$（回归变量个数）。
   将 $w_t$ 转化为等价增益 $w_t/7$，并按十年比较其均值与本节使用的增益：{doc}`phillips_learning` 中的0.025，{ref}`olg_phillips` 中的0.02，以及 {doc}`phillips_lost_conquest` 中的0.03。
```

```{solution-start} csdv2_ex2
:class: dropdown
```

在稳态下，预测方差满足
$p = p - p^2/(p+1) + q$，因此 $p^2 - qp - q = 0$ 且
$p=(q+\sqrt{q^2+4q})/2\approx\sqrt q$，由此得到 $K=p/(1+p)\approx\sqrt q$。

```{code-cell} ipython3
for q in (1e-4, 1e-3, 1e-2):
    p = 1.0
    for _ in range(10_000):
        p = p - p**2 / (p + 1) + q
    formula = (q + np.sqrt(q**2 + 4 * q)) / 2
    print(f'q = {q:g}: iterated gain {p / (1 + p):.4f}, '
          f'formula {formula / (1 + formula):.4f}, sqrt(q) {np.sqrt(q):.4f}')
```

对于VAR模型，我们使用 $Q$ 和 $R_t$ 的后验均值运行前向递归，并记录对最新通货膨胀意外的权重。

```{code-cell} ipython3
q_bar = posterior['Q'].mean(axis=0)
X = design_matrices(data['x'])
P = prior['θ_covariance'].copy()
weight = np.empty(len(dates))
for t in range(len(dates)):
    predicted = P + q_bar
    px = predicted @ X[t].T
    gain = np.linalg.solve(X[t] @ px + r_mean[t], px.T).T
    weight[t] = (X[t] @ gain)[2, 2]
    P = predicted - gain @ px.T

decades = {f'{d}s': (d, d + 9) for d in (1960, 1970, 1980, 1990, 2000, 2010)}
decades['2020 onward'] = (2020, 2100)
pd.DataFrame({
    'weight on newest surprise': [period_mean(weight, *p) for p in decades.values()],
    'equivalent gain per regressor': [period_mean(weight, *p) / 7
                                      for p in decades.values()],
}, index=decades.keys()).round(3)
```

稳态增益非常接近 $\sqrt q$，正如公式所示。

对于VAR模型，最新通货膨胀意外的权重在2000年之前最大，这时每个回归变量的等价增益大约是 {doc}`phillips_learning` 中0.025的两到五倍；2000年之后，它下降到该值的约一到两倍，接近本节使用的0.02到0.03的增益。

这些增益继承了上文所述关于 $Q$ 的不确定性，因为增益随漂移协方差增长。

```{solution-end}
```

```{exercise}
:label: csdv2_ex3

{doc}`sargent_surico` 将长期斜率解释为零频率下谱密度之比，$h(0)=S_{yz}(0)/S_z(0)$。

计算局部VAR模型在每个日期所隐含的类似的低频通货膨胀对失业率的斜率，

$$
h_{\pi u}(0,t)=\frac{\operatorname{Re} f_{\pi u}(0,t)}{f_{uu}(0,t)},
$$

逐个抽样计算，并使用自然率 $\bar u_t$ 撤销logit变换，将其转化为年通货膨胀百分点相对于失业率百分点的单位。

绘制后验中位数和90%区间。

低频斜率何时为负，即符合长期菲利普斯权衡关系所要求的情形？
```

```{solution-start} csdv2_ex3
:class: dropdown
```

在零频率下，伴随矩阵系统给出
$2\pi f(0,t)=(I-A_t)^{-1}\mathcal R_t(I-A_t)^{-\top}$。

通货膨胀是季度对数变化，因此需乘以400；当 $dU$ 以百分点衡量时，logit满足
$du_t = 10^{-4}\,dU/[\bar u_t(1-\bar u_t)]$。

```{code-cell} ipython3
def low_frequency_slope(θ, covariance):
    """Low-frequency slope of annual inflation on the unemployment rate (pp/pp)."""
    intercept, companion = companion_matrix(θ)
    inverse = np.linalg.inv(np.eye(6) - companion)
    innovation = np.zeros((6, 6))
    innovation[:3, :3] = covariance
    S = inverse @ innovation @ inverse.T
    logit_u = 100 * (inverse @ intercept)[1]
    density = expit(logit_u) * expit(-logit_u)      # u(1 - u) at the natural rate
    if density == 0:                                # natural rate at 0 or 100%
        return np.nan
    return 400 * S[2, 1] / S[1, 1] * 1e-4 / density


slopes = np.array([
    [low_frequency_slope(posterior['θ'][d][:, t],
                         innovation_covariance(posterior['h'][d][t],
                                               posterior['β'][d]))
     for t in annual]
    for d in range(len(posterior['β']))
])
lower, median, upper = np.nanquantile(slopes, (0.05, 0.5, 0.95), axis=0)

fig, ax = plt.subplots()
ax.plot(dates[annual], median, lw=2, label='posterior median')
ax.fill_between(dates[annual], lower, upper, alpha=0.2, label='90 percent band')
ax.axhline(0, color='0.45', lw=1)
ax.axvline(2000.75, color='0.6', ls='--', lw=1)
ax.set_xlabel('year')
ax.set_ylabel(r'$h_{\pi u}(0,t)$, percent per percentage point')
ax.set_ylim(-3, 4)     # a few draws near the unit-root boundary explode
ax.legend()
plt.show()
```

下表给出了该图背后的数字。

```{code-cell} ipython3
pd.DataFrame({'5%': lower, 'median': median, '95%': upper},
             index=annual_years).loc[[1962, 1970, 1975, 1980, 1985, 1990, 2000,
                                      2010, 2020, annual_years[-1]]].round(2)
```

低频斜率在20世纪70年代为正，且区间在该十年的后半段排除了零值：在低频率下，通货膨胀和失业率一同上升，这与可利用的长期权衡关系恰恰相反。

它在20世纪60年代初为负，而在2000年之后接近零且不精确。

纵轴被截断是因为在某些年份，部分抽样落在单位根边界附近，此时斜率会发散。

这些都是简约式统计量：正如 {cite:t}`Sargent1971` 和 {cite:t}`Lucas1972` 所指出的，低频斜率本身并不是政策可以利用的结构性权衡关系。

```{solution-end}
```