---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
translation:
  title: 时间序列模型中的近似误差
  headings:
    Overview: 概览
    Kullback–Leibler divergence between Gaussian processes: 高斯过程之间的 Kullback–Leibler 散度
    Kullback–Leibler divergence between Gaussian processes::Spectral densities: 谱密度
    Kullback–Leibler divergence between Gaussian processes::Divergence rate: 散度率
    Kullback–Leibler divergence between Gaussian processes::Hansen and Sargent's approximation criterion: 汉森和萨金特的近似准则
    Kullback–Leibler divergence between Gaussian processes::Periodogram and likelihood: 周期图与似然
    Misspecified autoregressions: 设定错误的自回归
    Misspecified autoregressions::Projection onto autoregressions: 投影到自回归上
    Misspecified autoregressions::Seasonal example: 季节性示例
    Misspecified autoregressions::Deleting seasonal bands: 删除季节性频带
    Misspecified autoregressions::Filtering: 滤波
    Distributed lags: 分布滞后
    Distributed lags::Least squares as weighted projection: 最小二乘法作为加权投影
    Distributed lags::Sampling continuous-time lags: 对连续时间滞后进行抽样
    Distributed lags::Seasonal noise in regressors: 回归量中的季节性噪声
    Seasonal adjustment in dynamic models: 动态模型中的季节调整
    Seasonal adjustment in dynamic models::Filtering in dynamic systems: 动态系统中的滤波
    Seasonal adjustment in dynamic models::Hansen and Sargent's experiment: 汉森和萨金特的实验
    Seasonal adjustment in dynamic models::Sims's permanent income examples: 辛姆斯的持久收入假说示例
    Garbling and the data processing inequality: 淆化与数据处理不等式
    Garbling and the data processing inequality::Filters, frequency bands, and the data processing inequality: 滤波器、频带与数据处理不等式
    Garbling and the data processing inequality::A Blackwell chain: 一条布莱克韦尔链
    Garbling and the data processing inequality::Two pairs of distributions: 两对分布
    Garbling and the data processing inequality::Divergences, not estimates: 散度，而非估计值
    Garbling and the data processing inequality::Low-frequency filters: 低频滤波器
    Garbling and the data processing inequality::Sampling: 抽样
    Concluding remarks: 结语
    Exercises: 练习
---

(approximation_errors)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 时间序列模型中的近似误差

```{contents} Contents
:depth: 2
```

## 概览

当计量经济学家估计一族不包含生成数据的真实过程的模型时，在正则条件下，最大似然估计量会收敛到该族中在 Kullback–Leibler（KL）散度意义下最接近真实过程的模型。

在 {doc}`information_projections` 中，我们把这个模型称为真实分布到该族的 **m-投影**。

本讲围绕这一事实的一个推论来组织：通过选择模型、数据以及任何对数据进行变换的滤波器，计量经济学家实际上是在选择估计量计算的是哪一种投影。

对于平稳高斯过程，每个观测值对应的 KL 散度收敛于一个对各频率的积分，因此 m-投影在不同频率上的近似误差之间进行权衡。

{cite:t}`Sims1971`、{cite:t}`Sims1974`、{cite:t}`Sims1993` 以及 {cite:t}`HansenSargent1993` 研究了计量经济学家在拟合一个设定错误的时间序列模型时所犯的误差，并说明了抽样、季节性噪声和季节调整如何改变这些误差。

本讲分为五个部分。

* {ref}`ae_kl_section` 将两个平稳高斯过程之间的 KL 散度描述为对各频率的积分。
* {ref}`ae_ar_section` 将设定错误的自回归描述为谱密度的投影，并说明对数据和模型同时滤波、仅对数据滤波、以及删除频带这几种操作如何改变投影。
* {ref}`ae_lag_section` 将分布滞后的最小二乘估计描述为以回归量的谱密度加权的 m-投影，并描述了辛姆斯关于抽样和季节性噪声的结果。
* {ref}`ae_seasonal_section` 描述了动态理性预期模型中的季节调整。
* {ref}`ae_garbling_section` 将滤波、删除频带、去除季节均值以及抽样都视为 {doc}`blackwell_kihlstrom` 意义下的淆化（garbling），并利用数据处理不等式来整理前面各节的结果。

{doc}`specification_tests` 是本讲的延续：它将设定检验描述为两个投影之间的比较。

每一节都使用其所描述的论文的记号，因此有几个符号在不同小节中的含义会发生变化。

具体而言，$A$ 既表示汉森和萨金特的准则，也表示辛姆斯的移动平均算子；$c$ 既表示一个滤波器，也表示辛姆斯的季节性噪声滞后分布，也表示消费；$w$ 既表示有限傅里叶变换，也表示辛姆斯的季节性噪声；$Y$ 既表示抽样序列，也表示收入；$\gamma$ 既表示自协方差，也表示一个生产率参数；$d$ 既表示滞后分布，也表示禀赋冲击；$v$ 既表示季节性新息，也表示辛姆斯在 $z$ 中的噪声。

{doc}`协方差平稳过程讲座 <advanced:arma>` 描述了谱密度。

{doc}`phillips_misspecified` 利用汉森和萨金特的准则 {eq}`ae_hs_criterion` 来计算使用设定错误的模型进行预测的主体所持有的信念。

我们使用以下导入。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.linalg import toeplitz, cho_factor, cho_solve, sqrtm
from scipy.optimize import minimize
```

(ae_kl_section)=
## 高斯过程之间的 Kullback–Leibler 散度

### 谱密度

设 $\{y_t\}$ 为均值为零、自协方差为 $\gamma_k = E[y_t y_{t-k}]$ 的协方差平稳过程。

它的 **谱密度** 为

$$
f(\omega) = \sum_{k=-\infty}^{\infty} \gamma_k e^{-i \omega k} ,
\qquad
\gamma_k = \frac{1}{2\pi} \int_{-\pi}^{\pi} f(\omega) e^{i \omega k} \, d\omega .
$$ (ae_spectral)

我们遵循 {cite:t}`HansenSargent1993` 的约定。

{doc}`sargent_surico` 与 {doc}`phillips_drifts_volatilities` 在求和前面加了一个因子 $1/(2\pi)$；该因子只是对 $f$ 进行重新缩放，而像 $f/g$ 这样的比值不受影响。

在第二个公式中令 $k = 0$ 可以看出，$f$ 将 $y_t$ 的方差 $\gamma_0$ 分配到了各个频率 $\omega \in [-\pi, \pi]$ 上。

满足 $|\rho| < 1$ 且 $\varepsilon_t$ 为单位方差白噪声的一阶自回归 $y_t = \rho y_{t-1} + \sigma \varepsilon_t$ 的谱密度为 $\sigma^2 / |1 - \rho e^{-i\omega}|^2$。

更一般地，自回归 $a(L) y_t = \sigma \varepsilon_t$（其中 $a(L) = 1 - a_1 L - \cdots - a_p L^p$）的谱密度为 $\sigma^2 / |a(e^{-i\omega})|^2$。

我们在 $[0, 2\pi)$ 上一个精细的频率网格上计算谱密度，在该网格上，函数的均值近似于其在一个周期上积分的 $\frac{1}{2\pi}$ 倍。

```{code-cell} ipython3
n_grid = 2**14
ω = 2 * np.pi * (np.arange(n_grid) + 0.5) / n_grid
z = np.exp(-1j * ω)


def ar_poly(a):
    """a(e^{-iω}) = 1 - a_1 e^{-iω} - ... - a_p e^{-ipω} on the grid."""
    return 1 - sum(a_j * z**(j + 1) for j, a_j in enumerate(np.atleast_1d(a)))


def ar_spectrum(a, σ2=1.0):
    return σ2 / np.abs(ar_poly(a))**2


def autocov(f, n_lags):
    """γ_0, ..., γ_{n_lags} from the spectral density f on the grid."""
    return np.array([np.mean(f * np.cos(ω * k)) for k in range(n_lags + 1)])


def kl_rate(f, g, keep=None):
    """(1/4π) ∫ [f/g - 1 - log(f/g)] dω over the frequencies in keep."""
    ratio = f / g
    integrand = ratio - 1 - np.log(ratio)
    if keep is not None:
        integrand = np.where(keep, integrand, 0.0)
    return 0.5 * np.mean(integrand)
```

### 散度率

设 $f$ 和 $g$ 是两个均值为零的平稳高斯过程的谱密度，并假设两者都有界且与零有正的距离。

在第一个过程下，前 $T$ 个观测值的向量 $y^T = (y_1, \ldots, y_T)$ 服从 $N(0, \Gamma_T(f))$，其中 $\Gamma_T(f)$ 是元素为 $\gamma_{j-k}$ 的 $T \times T$ 矩阵；在第二个过程下则服从 $N(0, \Gamma_T(g))$。

这两个多元正态分布之间的 KL 散度为 $\frac{1}{2}[\operatorname{tr}(\Gamma_T(g)^{-1}\Gamma_T(f)) - T - \log\det(\Gamma_T(g)^{-1}\Gamma_T(f))]$，它大致按 $T$ 的比例增长。

除以 $T$ 后，它收敛于

$$
D(f \| g) = \frac{1}{4\pi} \int_{-\pi}^{\pi} \left[ \frac{f(\omega)}{g(\omega)} - 1 - \log \frac{f(\omega)}{g(\omega)} \right] d\omega .
$$ (ae_kl_rate)

我们称 $D(f \| g)$ 为谱密度为 $f$ 的过程相对于谱密度为 $g$ 的过程的 **KL 散度率**。

{doc}`likelihood_ratio_process` 与 {doc}`likelihood_var` 将此率记为 $h_{KL}(f, g)$，并在时间域中对马尔可夫链和高斯向量自回归进行计算；对于两个均值为零的一阶向量自回归，下面的向量公式 {eq}`ae_kl_rate_vector` 等于 {eq}`eq:var_kl_rate`。

*KL 散度率是各频率上正态分布之间 KL 散度的平均值，这些正态分布的方差就是两个谱密度在各频率处的取值。*

在频率 $\omega_j = 2\pi j / T$（$0 < \omega_j < \pi$）处的变换 $w_j = T^{-1/2} \sum_{t=1}^T y_t e^{-i \omega_j t}$，当 $T$ 较大时，近似为方差为 $f(\omega_j)$ 的独立复正态随机变量。

因此，$T$ 个观测值的两个分布之间的 KL 散度，近似等于约 $T/2$ 个频率上 $w_j$ 的两个分布之间散度之和。

在每个频率上，该散度是两个均值为零、方差分别为 $f(\omega_j)$ 和 $g(\omega_j)$ 的正态分布之间的散度，根据 {doc}`exponential_families` 的公式 {eq}`ef_kl_normal`，对于实正态随机变量该散度为 $\frac{1}{2}[f/g - 1 - \log(f/g)]$，对于复正态随机变量则是其两倍。

对这 $T/2$ 个频率求和并除以 $T$，即得 {eq}`ae_kl_rate`。

我们通过计算两个一阶自回归（$\rho = 0.9$ 和 $\rho = 0.5$）各自产生的 $T$ 个观测值的分布之间的精确散度来验证 {eq}`ae_kl_rate`。

```{code-cell} ipython3
def ar1_autocov(ρ, T):
    return ρ**np.arange(T) / (1 - ρ**2)


def kl_normal_vectors(Σ1, Σ2):
    """KL divergence of N(0, Σ1) from N(0, Σ2)."""
    M = cho_solve(cho_factor(Σ2), Σ1)
    return 0.5 * (np.trace(M) - len(M) - np.linalg.slogdet(M)[1])


ρ1, ρ2 = 0.9, 0.5
for T in (25, 100, 400, 1600):
    Σ1 = toeplitz(ar1_autocov(ρ1, T))
    Σ2 = toeplitz(ar1_autocov(ρ2, T))
    print(f"T = {T:5d}:  divergence / T = {kl_normal_vectors(Σ1, Σ2) / T:.5f}")
print(f"divergence rate:       {kl_rate(ar_spectrum(ρ1), ar_spectrum(ρ2)):.5f}")
```

对于谱密度矩阵为 $F$ 和 $G$、均值为 $\nu$ 和 $\mu$ 的向量过程，同样的论证给出了对应的结果：

$$
\frac{1}{4\pi} \int_{-\pi}^{\pi} \left[ \operatorname{tr}\left(G(\omega)^{-1} F(\omega)\right) - n - \log \det \left(G(\omega)^{-1} F(\omega)\right) \right] d\omega
+ \frac{1}{2} (\nu - \mu)^\top G(0)^{-1} (\nu - \mu) ,
$$ (ae_kl_rate_vector)

其中 $n$ 是该过程的维数。

均值通过频率零处的变换 $w_0 = T^{1/2} \bar y$ 进入，该变换在第二个过程下的协方差矩阵近似为 $G(0)$。

{doc}`phillips_misspecified` 描述了一个均值为零的模型，它通过提高 $G(0)$ 来拟合一个非零均值，这会缩小均值项。

### 汉森和萨金特的近似准则

{cite:t}`HansenSargent1993` 写道：

> 我们希望研究计量经济学家在估计设定错误的模型时，在经济解释上所犯的误差。众所周知，似然估计与 Kullback–Leibler（1951）信息准则之间存在重要联系。

他们令 $F(\omega)$ 和 $\nu$ 分别为可观测变量向量的谱密度矩阵和均值，令 $G(\omega, \delta)$ 和 $\mu(\delta)$ 分别为参数向量为 $\delta$ 的近似模型所蕴含的谱密度矩阵和均值。

他们证明，当最小化点唯一时，$\delta$ 的高斯最大似然估计量几乎必然收敛于他们的 **近似准则** 的最小化点：

$$
A(\delta) = \frac{1}{2\pi} \int_{-\pi}^{\pi} \log \det G(\omega, \delta) \, d\omega
+ \frac{1}{2\pi} \int_{-\pi}^{\pi} \operatorname{trace}\left[G(\omega, \delta)^{-1} F(\omega)\right] d\omega
+ [\nu - \mu(\delta)]^\top G(0, \delta)^{-1} [\nu - \mu(\delta)] .
$$ (ae_hs_criterion)

从 $A(\delta)$ 中减去不依赖于 $\delta$ 的量 $\frac{1}{2\pi}\int \log \det F(\omega) \, d\omega + n$，剩下的正是散度率 {eq}`ae_kl_rate_vector` 的两倍。

因此，*设定错误的最大似然估计量的概率极限，是真实过程在该模型上的 m-投影，散度用 KL 散度率度量。*

{cite:t}`HansenSargent1993` 在每个频率 $\omega$ 上都应用了他们所称的"正态分布随机变量的熟知信息不等式"：

$$
\log \det G(\omega, \delta) + \operatorname{trace}\left[G(\omega, \delta)^{-1} F(\omega)\right]
\geq \log \det F(\omega) + n .
$$

对各频率积分表明，$A(\delta)$ 的前两项至少为 $\frac{1}{2\pi}\int \log \det F(\omega) \, d\omega + n$，当 $G(\cdot, \delta) = F$ 时取等；均值项非负，且在 $\mu(\delta) = \nu$ 时为零。

### 周期图与似然

{cite:t}`HanSar1980` 沿袭 {cite:t}`Hannan1970`，使用了 $T$ 个观测样本的高斯对数似然的一个频率域近似，这常被称为 Whittle 似然，以纪念 {cite:t}`Whittle1953`：

$$
- \frac{1}{2} \sum_{j=0}^{T-1} \log \det G(\omega_j, \delta) - \frac{1}{2} \sum_{j=0}^{T-1} \operatorname{tr}\left[ G(\omega_j, \delta)^{-1} I(\omega_j) \right]
$$ (ae_whittle)

再加上一个常数，其中 $\omega_j = 2\pi j / T$，而 $I(\omega_j) = T^{-1} \left(\sum_t y_t e^{-i\omega_j t}\right)\left(\sum_t y_t e^{i\omega_j t}\right)^\top$ 为 **周期图**。

汉森和萨金特用 $S$ 表示模型的谱密度矩阵；我们沿用他们 1993 年论文中的记号 $G(\omega, \delta)$。

{doc}`kalman_filter_var` 从状态空间模型的新息出发计算精确的高斯对数似然；{eq}`ae_whittle` 则逐频率地近似同一个似然。

最大化 {eq}`ae_whittle` 是在以周期图代替真实谱密度 $F$ 的情形下，最小化 {eq}`ae_hs_criterion` 前两项的一个样本版本。

在 {doc}`information_projections` 中，最大似然估计量是经验分布在模型上的 m-投影；在 {eq}`ae_whittle` 中，周期图取代了经验分布的地位。

周期图在任何频率上都不收敛于 $F(\omega)$：对于标量过程，其方差始终接近 $f(\omega)^2$。

但 $\operatorname{tr}[G(\omega_j, \delta)^{-1} I(\omega_j)]$ 在各频率上的平均确实收敛于 $\operatorname{tr}[G(\omega, \delta)^{-1}F(\omega)]$ 相应的平均，而估计量收敛于 {eq}`ae_hs_criterion` 最小化点这一事实，只需要这些平均值的收敛性。

(ae_ar_section)=
## 设定错误的自回归

### 投影到自回归上

假设计量经济学家对一个谱密度为 $f$ 的标量过程拟合自回归 $a(L) y_t = \sigma \varepsilon_t$，这样模型的谱密度为 $g(\omega) = \sigma^2 / |a(e^{-i\omega})|^2$。

对于固定的多项式 $a$，使散度率 {eq}`ae_kl_rate` 最小化的方差 $\sigma^2$ 为

$$
\sigma^2(a) = \frac{1}{2\pi} \int_{-\pi}^{\pi} f(\omega) |a(e^{-i\omega})|^2 \, d\omega = E\left[ \left( a(L) y_t \right)^2 \right] ,
$$

即规则 $\hat y_t = a_1 y_{t-1} + \cdots + a_p y_{t-p}$ 的一步预测误差的均方值。

当 $a$ 的根都在单位圆外时，科尔莫哥罗夫公式给出 $\frac{1}{2\pi}\int \log |a(e^{-i\omega})|^2 \, d\omega = 0$。

将 $\sigma^2(a)$ 代入 {eq}`ae_kl_rate`，则得

$$
D(f \| g) = \frac{1}{2} \left[ \log \sigma^2(a) - \frac{1}{2\pi} \int_{-\pi}^{\pi} \log f(\omega) \, d\omega \right] .
$$

由科尔莫哥罗夫公式，$\frac{1}{2\pi}\int_{-\pi}^{\pi} \log f(\omega) \, d\omega = \log \sigma^2_\infty$，其中 $\sigma^2_\infty$ 是给定 $y_t$ 的无限过去时其一步预测误差的方差，因此 $D(f \| g) = \frac{1}{2} \log [\sigma^2(a)/\sigma^2_\infty]$。

对于向量过程，{doc}`kalman_filter_var` 中的谱分解恒等式 {eq}`eq:sf_identity` 给出了对应的结果：状态空间模型可观测变量的谱密度矩阵的对数行列式在各频率上的平均，等于其新息协方差矩阵的对数行列式，在该讲座的记号中即 $G\Sigma G^\top + R$。

第二项不依赖于 $a$，因此 *平稳过程在 $p$ 阶自回归族上的 m-投影，选择的是使一步预测误差均方最小的系数。*

这些系数满足 Yule–Walker 方程 $\sum_{k=1}^p a_k \gamma_{j-k} = \gamma_j$（$j = 1, \ldots, p$）；当 $p = 1$ 时，$a_1 = \gamma_1 / \gamma_0$。

在频率域似然 {eq}`ae_whittle` 中，$p$ 阶自回归构成一个指数族，其充分统计量是滞后 $0, \ldots, p$ 处的自协方差。

如同 {doc}`information_projections` 中那样，m-投影匹配矩：其在滞后 $0, \ldots, p$ 处的自协方差与 $y_t$ 的相同。

同样的论证适用于任何移动平均算子为首系数为一、根在单位圆外的多项式之比的模型；若均值非零，集中后的方差还要加上预测误差均值的平方。

{doc}`phillips_misspecified` 利用这一点来计算模型设定错误的主体的预测规则。

下面的函数通过直接最小化散度率来计算 m-投影。

它的参数 `keep` 将准则限制在频率的一个子集上。

把 $a$ 的某个根替换为其倒数不会改变谱密度的形状，因此该准则在平稳区域之外也存在最小化点。

我们通过用 $(-1, 1)$ 中的偏自相关系数对自回归进行参数化，将搜索限制在平稳自回归范围内。

```{code-cell} ipython3
def yule_walker(γ, p):
    return np.linalg.solve(toeplitz(γ[:p]), γ[1:p + 1])


def pacf_to_ar(pacf):
    """AR coefficients from partial autocorrelations (Durbin–Levinson)."""
    a = np.zeros(0)
    for φ_kk in pacf:
        a = np.append(a - φ_kk * a[::-1], φ_kk)
    return a


def ar_to_pacf(a):
    a, pacf = np.array(a, dtype=float), []
    while len(a):
        φ_kk = a[-1]
        pacf.append(φ_kk)
        a = (a[:-1] + φ_kk * a[:-1][::-1]) / (1 - φ_kk**2)
    return np.array(pacf[::-1])


def ar_projection(f, p, keep=None):
    """Stationary AR(p) coefficients and innovation variance that minimize
    the divergence rate of f from the AR model, over the frequencies in keep."""
    keep = np.ones(n_grid, bool) if keep is None else keep

    def criterion(θ):
        a2 = np.abs(ar_poly(pacf_to_ar(np.tanh(θ)))[keep])**2
        return np.log(np.mean(f[keep] * a2)) - np.mean(np.log(a2))

    θ0 = np.arctanh(ar_to_pacf(yule_walker(autocov(f, p), p)))
    θ = minimize(criterion, θ0, method="BFGS", options={"gtol": 1e-8}).x
    a = pacf_to_ar(np.tanh(θ))
    σ2 = np.mean((f * np.abs(ar_poly(a))**2)[keep])
    return a, σ2
```

### 季节性示例

设观测到的季度序列是非季节性成分与互相独立的季节性成分之和 $y_t = x_t + s_t$：

$$
x_t = 0.9 \, x_{t-1} + e_t ,
\qquad
(1 + \varphi L + \varphi^2 L^2 + \varphi^3 L^3) \, s_t = v_t ,
\qquad \varphi = 0.98 .
$$

季节性多项式的根恰好位于单位圆外、靠近季节性频率 $\pi/2$ 和 $\pi$ 处，因此 $s_t$ 的谱密度在这些频率处有窄峰。

我们对 $v_t$ 进行缩放，使 $s_t$ 的方差为 $x_t$ 方差的四分之一。

计量经济学家对 $y_t$ 拟合一阶自回归。

```{code-cell} ipython3
ρ_x, φ = 0.9, 0.98
f_x = ar_spectrum(ρ_x)
f_s = ar_spectrum([-φ, -φ**2, -φ**3])
f_s = f_s * 0.25 * np.mean(f_x) / np.mean(f_s)
f_y = f_x + f_s

a_full, σ2_full = ar_projection(f_y, 1)
g_full = ar_spectrum(a_full, σ2_full)
γ_y = autocov(f_y, 1)
print(f"m-projection: ρ* = {a_full[0]:.4f},  γ_1/γ_0 = {γ_y[1] / γ_y[0]:.4f}")
print(f"divergence rate at the projection: {kl_rate(f_y, g_full):.4f}")
print(f"g/f at frequency zero: {g_full[0] / f_y[0]:.2f}")
```

m-投影的 $\rho^* = 0.62$，远低于非季节性成分的系数 $0.9$。

图的左图绘制了 $y_t$、$x_t$ 以及投影的谱密度的对数。

右图绘制了每个频率上的 $\frac{1}{2}[f/g - 1 - \log(f/g)]$；其在各频率上的平均即为散度率。

在右图中，竖线标出了季节性频率 $\pi/2$ 和 $\pi$。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: AR(1) projection of a seasonal series
    name: fig-ae-seasonal-ar1
---
half = ω <= np.pi
π_ticks = (np.arange(5) * np.pi / 4,
           ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(ω[half], np.log(f_y[half]), lw=2, label="$y_t$")
ax.plot(ω[half], np.log(f_x[half]), "--", label="$x_t$")
ax.plot(ω[half], np.log(g_full[half]), lw=2,
        label=rf"AR(1) projection, $\rho^*$ = {a_full[0]:.2f}")
ax.set_xticks(*π_ticks)
ax.set_xlabel(r"$\omega$")
ax.set_ylabel("log spectral density")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9,
          frameon=False)

ax = axes[1]
ratio = f_y / g_full
ax.semilogy(ω[half], 0.5 * (ratio - 1 - np.log(ratio))[half], lw=2)
ax.set_ylim(1e-3, 30)
ax.set_xticks(*π_ticks)
ax.set_xlabel(r"$\omega$")
ax.set_ylabel(r"KL divergence at frequency $\omega$")
for c in (np.pi / 2, np.pi):
    ax.axvline(c, color="0.7", lw=0.8)
plt.tight_layout()
plt.show()
```

一阶自回归不能在 $\pi/2$ 处产生峰值，而且它只有在系数接近 $-1$ 时才能在 $\pi$ 处产生窄峰，但这又会放弃频率零附近的功率。

因此散度在这两个频率处最大。

对于给定的 $\sigma^2$，降低 $\rho$ 会提高模型在高频处的谱密度，并降低其在频率零附近的谱密度。

第一个效应减小了 $\pi/2$ 和 $\pi$ 处的散度；第二个效应提高了频率零附近的散度，而 $x_t$ 的功率主要集中在该处。

令 $r = f/g$，被积函数 $\frac{1}{2}(r - 1 - \log r)$ 对 $r$ 呈线性增长，对 $1/r$ 则只呈对数增长，因此在季节性峰值处低估谱密度的代价，要比在其他地方高估谱密度的代价大；{doc}`likelihood_var` 对冲击方差也有相同的观察。

在 $\rho^* = 0.62$ 处，投影在频率零处的谱密度约为 $y_t$ 谱密度的 28%。

### 删除季节性频带

{cite:t}`HansenSargent1993` 描述了他们所称的理想季节调整。

设 $K$ 为季节性频率周围频带之外的频率集合，令 $1_K(\omega)$ 在 $\omega \in K$ 时为 1，否则为 0；汉森和萨金特用 $C(\omega)$ 表示该指示函数。

他们用以下式子替换 {eq}`ae_hs_criterion`：

$$
A(\delta) = \frac{1}{2\pi} \int_{-\pi}^{\pi} 1_K(\omega) \left\{ \log \det G(\omega, \delta) + \operatorname{trace}\left[ G(\omega, \delta)^{-1} F(\omega) \right] \right\} d\omega
+ [\nu - \mu(\delta)]^\top G(0, \delta)^{-1} [\nu - \mu(\delta)] .
$$ (ae_hs_ideal)

在删除了季节性频带之后，计量经济学家把过程中位于频带之外的部分投影到模型中位于频带之外的部分上。

限制在 $K$ 上的散度率至多等于全频带的散度率，因为信息不等式使每个被删除的项都非负；{ref}`ae_garbling_section` 将此不等式解读为数据处理不等式的一个例子。

如果对于某个 $\delta_0$，模型在季节性频带之外与 $F$ 相匹配，并且均值也匹配，即 $\mu(\delta_0) = \nu$，那么无论模型在频带内的表现如何，$\delta_0$ 都是 {eq}`ae_hs_ideal` 的最小化点之一。

汉森和萨金特补充说，省略频率可能会通过引入额外的最小化点而妨碍识别，而且在模型仍可识别的情况下，除非季节性频率被测量误差所污染，否则省略频率通常会增大估计量的渐近方差。

当模型在所有频率上都设定正确时，使用所有频率的估计量是有效的，根据豪斯曼引理，渐近方差的增量等于两个估计量之差的方差。

{doc}`specification_tests` 将这一差异转化为一个检验。

在我们的例子中，没有任何一阶自回归能在频带之外匹配 $y_t$ 的谱密度，因为季节性成分在每个频率上都有一些功率。

但季节性成分方差的约 94% 都位于季节性频率周围宽度为 $\pi/8$ 的频带中。

```{code-cell} ipython3
def seasonal_keep(Δ):
    """True outside bands of width Δ centered on π/2, π, and 3π/2."""
    def dist(c):
        return np.minimum(np.abs(ω - c), 2 * np.pi - np.abs(ω - c))
    inside = ((dist(np.pi / 2) < Δ / 2) | (dist(np.pi) < Δ / 2)
              | (dist(3 * np.pi / 2) < Δ / 2))
    return ~inside


keep_8 = seasonal_keep(np.pi / 8)
print(f"share of the seasonal variance in bands of width π/8: "
      f"{1 - np.mean(f_s * keep_8) / np.mean(f_s):.2f}")
print(f"divergence rate of the AR(1) projection: all frequencies "
      f"{kl_rate(f_y, g_full):.4f}, outside the bands "
      f"{kl_rate(f_y, g_full, keep_8):.4f}")
for Δ in (np.pi / 16, np.pi / 8, np.pi / 4):
    a_K, _ = ar_projection(f_y, 1, seasonal_keep(Δ))
    print(f"band width {Δ / np.pi:.4f}π:  ρ* = {a_K[0]:.4f}")
```

删除宽度为 $\pi/8$ 的频带，使 $\rho^*$ 从 $0.62$ 提升到 $0.87$。

$0.87$ 与 $0.9$ 之间剩余的差距，来自位于被删除频带之外的季节性功率，并且随着频带加宽而缩小。

### 滤波

设 $c(L)$ 为频率响应 $c(e^{-i\omega})$ 从不为零的滤波器。

对数据用 $c(L)$ 滤波会使 $f$ 乘以 $|c(e^{-i\omega})|^2$，而对模型用 $c(L)$ 滤波会使 $g$ 乘以同一个因子。

每个频率上的比值 $f/g$ 保持不变，因此用同一个可逆滤波器对数据和模型同时滤波，不改变散度率 {eq}`ae_kl_rate` 和投影结果。

另外两种操作会改变投影。

* **删除频率**，如 {eq}`ae_hs_ideal` 所示，把这些频带从准则中剔除，而保留其他频率不变。在回归中，用一个在频带内为零、在其他地方为一的滤波器对两个变量同时滤波，等价于删除这些频带。这种滤波器不可逆，因此不变性论证不适用。
* **只对数据而不对模型滤波**，会将 $f$ 替换为 $|c(e^{-i\omega})|^2 f$，而 $g$ 保持不变，于是计量经济学家把一个不同的过程投影到了同一个模型上。

{ref}`ae_garbling_section` 指出，不变性以及删除频率所产生的效应，分别是数据处理不等式的等号成立情形和严格不等情形，而该不等式对仅对数据滤波的情形并无说明。

下面的代码验证了不变性，并计算了仅用 $c(L) = 1 - 0.5L$ 对数据滤波所产生的效应。

```{code-cell} ipython3
c2 = np.abs(1 - 0.5 * z)**2
print(f"D(f || g) = {kl_rate(f_y, g_full):.6f},  "
      f"D(|c|²f || |c|²g) = {kl_rate(c2 * f_y, c2 * g_full):.6f}")
a_c, _ = ar_projection(c2 * f_y, 1)
print(f"AR(1) projection of the data filtered by 1 - 0.5L: ρ* = {a_c[0]:.4f}")
print(f"share of the filtered variance from the seasonal component: "
      f"{np.mean(c2 * f_s) / np.mean(c2 * f_y):.2f}")
```

该滤波器将 $f$ 乘以 $|1 - 0.5 e^{-i\omega}|^2 = 1.25 - \cos\omega$。

它把 $x_t$ 功率主要集中处的频率零处的谱密度削减到原来的四分之一，而把季节性峰值 $\pi$ 处的谱密度放大了 $2.25$ 倍。

一阶自相关为负的季节性成分，由此在滤波后的序列方差中所占比重超过一半，滤波后序列的 AR(1) 投影的 $\rho^* = -0.08$。

(ae_lag_section)=
## 分布滞后

### 最小二乘法作为加权投影

设

$$
y_t = \sum_{s=-\infty}^{\infty} b_s x_{t-s} + u_t ,
$$ (ae_lag)

其中 $\{x_t\}$ 和 $\{u_t\}$ 都是平稳的，且 $u_t$ 与每个 $s$ 对应的 $x_{t-s}$ 都不相关。

记 $\tilde b(\omega) = \sum_s b_s e^{-i\omega s}$ 为滞后分布的傅里叶变换，记 $S_x$ 为 $x$ 的谱密度。

计量经济学家通过最小二乘法估计滞后分布，并受到诸如有限长度或参数化形式等约束。

在大样本中，受约束的估计量 $\hat b$ 收敛于使以下量最小化的滞后分布 $d$（在满足约束条件的所有滞后分布中）：

$$
E\left[ \left( y_t - \sum_s d_s x_{t-s} \right)^2 \right]
= \frac{1}{2\pi} \int_{-\pi}^{\pi} S_x(\omega) \left| \tilde b(\omega) - \tilde d(\omega) \right|^2 d\omega + E[u_t^2]
$$ (ae_sims_criterion)

最小二乘法是以下高斯模型的最大似然估计量：给定 $x$ 的路径，$y_t$ 的均值为 $\sum_s d_s x_{t-s}$，且偏差序列不相关、方差为 $\sigma^2$。

对 $\sigma^2$ 最小化该高斯模型相对于真实条件分布的 KL 散度率，所剩下的就是均方误差 {eq}`ae_sims_criterion` 对数的一半，再加上一个不依赖于滞后分布 $d$ 的项。

因此，受约束的最小二乘估计量收敛于真实条件分布在受约束模型上的 m-投影。

谱密度 $S_x$ 对投影进行加权：在 $x$ 功率最集中的频率处，$\tilde d$ 的误差代价最大。

### 对连续时间滞后进行抽样

{cite:t}`Sims1971` 研究了一个在整数日期被观测的连续时间分布滞后 $y(t) = \int b(s) x(t - s) \, ds + u(t)$。

他使用傅里叶变换 $\tilde b(\omega) = \int e^{-i\omega t} b(t) \, dt$ 以及连续时间过程 $x$ 的谱密度 $S_x$，两者都定义在整个实数轴上。

在整数日期上抽样会使频率 $\omega, \omega \pm 2\pi, \omega \pm 4\pi, \ldots$ 变得无法区分，这一现象被称为混叠（aliasing）。

对抽样后的 $Y_t = y(t)$ 关于抽样后的 $X_t = x(t)$ 的当期、过去及未来值进行最小二乘回归，得到的离散时间滞后分布 $B$ 的傅里叶变换为

$$
\tilde B(\omega) = \frac{\sum_{k=-\infty}^{\infty} S_x(\omega + 2\pi k) \, \tilde b(\omega + 2\pi k)}{\sum_{k=-\infty}^{\infty} S_x(\omega + 2\pi k)} .
$$ (ae_folding)

用辛姆斯的话说，"$\tilde B(\omega)$ 是 $\tilde b(\omega + 2k\pi)$ 的加权平均"。

根据前一小节的论证，$B$ 是抽样后的 $Y$ 的真实条件分布在离散时间分布滞后模型上的 m-投影，而 {eq}`ae_folding` 中的权重，正是抽样将其折叠到频率 $\omega$ 处的 $S_x$ 的值。

一个计量经济学家如果估计出 $B$，并把它当作连续时间滞后分布 $b$ 来解读，就会犯下近似误差 $B - b$。

辛姆斯的表 I 报告了 $b(t) = e^{-0.5t}$（$t \geq 0$）对应的 $B$。

其第 (1) 列是 $b(t)$，第 (2) 到 (5) 列对应关于 $x$ 的四种假设，我们重现其中三种：

* 第 (2) 列：$x$ 的自协方差函数在整数日期之间是线性的，这使 $B(t) = \int b(s) \max(1 - |t - s|, 0) \, ds$；
* 第 (3) 列：$x$ 具有自协方差函数 $e^{-0.5|t|}$ 和谱密度 $S_x(\omega) = 2 r / (r^2 + \omega^2)$，其中 $r = 0.5$；
* 第 (5) 列：$S_x$ 在 $(-\pi, \pi)$ 上为正，在其外部为零，这使 $\tilde B(\omega) = \tilde b(\omega)$ 在 $(-\pi, \pi)$ 上成立。

在第 (4) 列中，辛姆斯在抽样前先将第 (3) 列的过程在每个单位区间上取平均。

```{code-cell} ipython3
def sampled_lag(b_ft, S_x, t_vals, K=400, n=512):
    """Discrete lag B(t) of formula (ae_folding), by summing over aliases."""
    w = -np.pi + 2 * np.pi * (np.arange(n) + 0.5) / n
    W = w[None, :] + 2 * np.pi * np.arange(-K, K + 1)[:, None]
    B_ft = (S_x(W) * b_ft(W)).sum(axis=0) / S_x(W).sum(axis=0)
    return np.array([np.mean(B_ft * np.exp(1j * w * t)).real for t in t_vals])


def band_limited_lag(b_ft, t_vals, n=512):
    w = -np.pi + 2 * np.pi * (np.arange(n) + 0.5) / n
    return np.array([np.mean(b_ft(w) * np.exp(1j * w * t)).real
                     for t in t_vals])


def triangle_lag(b, t_vals):
    return np.array([integrate.quad(lambda s: b(s) * (1 - abs(t - s)),
                                    max(t - 1, 0), max(t + 1, 0))[0]
                     for t in t_vals])


def print_lag_table(t_vals, *columns):
    print("   t   b(t)   (2)    (3)    (5)")
    for t, *row in zip(t_vals, *columns):
        print(f"{t:4d} " + " ".join(f"{np.round(v, 2) + 0.0:6.2f}" for v in row))


t_vals = np.arange(-4, 9)
b_exp = lambda t: np.where(t >= 0, np.exp(-0.5 * np.maximum(t, 0)), 0.0)
b_exp_ft = lambda w: 1 / (0.5 + 1j * w)
S_ou = lambda w: 2 * 0.5 / (0.5**2 + w**2)

col2 = triangle_lag(b_exp, t_vals)
col3 = sampled_lag(b_exp_ft, S_ou, t_vals)
col5 = band_limited_lag(b_exp_ft, t_vals)
print_lag_table(t_vals, b_exp(t_vals), col2, col3, col5)
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Continuous-time lag and its sampled projections
    name: fig-ae-sampled-lag
---
t_fine = np.linspace(-4, 8, 600)
fig, ax = plt.subplots()
ax.plot(t_fine, b_exp(t_fine), "k", lw=1.5, label="continuous-time $b(t)$")
ax.plot(t_vals, col3, "o-", label=r"$B(t)$, autocovariance $e^{-0.5|t|}$")
ax.plot(t_vals, col5, "s--", label=r"$B(t)$, $S_x$ zero outside $(-\pi, \pi)$")
ax.axhline(0, color="0.7", lw=0.8)
ax.set_xlabel("$t$")
ax.set_ylabel("lag coefficient")
ax.legend()
plt.show()
```

滞后零处的系数 $B(0)$ 介于 $0.42$ 和 $0.45$ 之间，而 $b(0) = 1$，这是因为抽样回归把 $b$ 在附近日期上的平均值归到了日期零。

当 $x$ 在频率 $\pi$ 以上没有功率时，单侧滞后 $b$ 会投影成一个双侧离散滞后，其在负 $t$ 处的系数符号交替。

一个计量经济学家如果检验离散时间滞后分布是否为单侧，或者把 $B(0)$ 解读为瞬时响应，就会从一个被正确估计的 $B$ 中，对 $b$ 得出错误的结论。

{ref}`ae_ex_sampling` 推导了这一符号模式。

### 回归量中的季节性噪声

{cite:t}`Sims1974` 研究了当两个变量都含有季节性噪声时的回归 {eq}`ae_lag`。

他设 $y = x * b + u$ 和 $z = w * c + v$，其中 $*$ 表示卷积，$v$ 与 $w$ 不相关，季节性噪声 $z$ 和 $w$ 与 $x$ 和 $u$ 都不相关，而计量经济学家观测到的是 $y' = y + z$ 和 $x' = x + w$。

对 $y'$ 关于 $x'$ 的所有前导项和滞后项进行最小二乘回归，得到无约束滞后分布 $b'$，满足

$$
\tilde b' = \tilde b \, \frac{S_x}{S_x + S_w} + \tilde c \, \frac{S_w}{S_x + S_w} ,
$$ (ae_sims_bias)

这是 $\tilde b$ 和 $\tilde c$ 的加权平均，其权重随频率变化。

当 $y$ 中的噪声与 $x$ 中的噪声无关、即 $c = 0$ 时，$\tilde b'$ 除了在季节性频率处都接近 $\tilde b$，而在季节性频率处，由于 $S_w$ 很大，$\tilde b'$ 会向零方向回落。

{cite:t}`Sims1974` 在其方程 (2.7) 中给出了受约束最小二乘的大样本性质，并将其归功于 {cite:t}`Sims1972JASA`：当我们"在先验约束下用最小二乘估计滞后分布时，估计量 $\hat b$ 会在满足约束的条件下使以下量最小化"：

$$
\int_{-\pi}^{\pi} S_{x'}(\omega) \left| \tilde{\hat b}(\omega) - \tilde b'(\omega) \right|^2 d\omega ,
$$

除了一个因子 $1/2\pi$ 和一个加性常数外，这正是 {eq}`ae_sims_criterion` 中用 $S_{x'} = S_x + S_w$ 代替 $S_x$、用 $\tilde b'$ 代替 $\tilde b$、用 $\hat b$ 代替 $d$ 的形式。

该准则在季节性频率处赋予很大权重来拟合 $\tilde b'$，而 $\tilde b'$ 恰恰在这些频率处偏误最大。

辛姆斯由此得出结论：

> 由于在准则函数 (2.7) 中，季节性频率处的 $|\tilde{\hat b} - \tilde b'|^2$ 被赋予了特别强的权重，因此防止 $\tilde{\hat b}$ 在季节性频率处出现*尖锐*峰谷的约束，只会导致估计在季节性频率处呈现*宽*峰谷，即以在远离季节性频率处的相对更大误差，换取在季节性频率附近极好的拟合。

辛姆斯考虑了两种真实滞后分布：恒等滞后（$b_0 = 1$，$s \neq 0$ 时 $b_s = 0$），以及 Koyck 滞后 $b_s = 0.9^s$（$s \geq 0$）。

他将 $x$ 的自协方差函数设为 $0.9^{|t|}$。

季节性噪声 $w$ 是白噪声的移动平均，其权重由辛姆斯在脚注 6 中给出。

这些权重是一个对相隔四个季度的五个值取平均的滤波器，与一个从每个值中减去周围十六个季度均值的滤波器的卷积。

辛姆斯对 $w$ 进行缩放，使其方差为 $x$ 方差的四分之一。

该噪声在季节性频率处有峰值，在频率零处没有功率。

```{code-cell} ipython3
# moving average weights of w, lags -16, ..., 16 (Sims 1974, footnote 6)
h1 = np.zeros(17)
h1[8 + 4 * np.arange(-2, 3)] = 1 / 5
h2 = -np.ones(17) / 16
h2[8] = 1.0
h_w = np.convolve(h1, h2)
h_w_ft = sum(h * np.exp(-1j * ω * k) for k, h in zip(range(-16, 17), h_w))

S_x74 = (1 - 0.9**2) * ar_spectrum(0.9)          # unit variance
S_w74 = np.abs(h_w_ft)**2
S_w74 = S_w74 * 0.25 / np.mean(S_w74)            # one-fourth the variance of x
S_xp74 = S_x74 + S_w74


def lag_from_ft(B_ft, t_vals):
    return np.array([np.mean(B_ft * np.exp(1j * ω * t)).real for t in t_vals])


t74 = np.arange(-8, 13)
b_identity_ft = np.ones(n_grid)
b_koyck_ft = 1 / (1 - 0.9 * z)
bp_identity = lag_from_ft(b_identity_ft * S_x74 / S_xp74, t74)
bp_koyck = lag_from_ft(b_koyck_ft * S_x74 / S_xp74, t74)
print(f"unconstrained coefficient at lag zero, identity lag: "
      f"{bp_identity[t74 == 0][0]:.2f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Seasonal noise and estimated lag distributions
    name: fig-ae-sims-1974
---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(ω[half], np.log(S_x74[half]), label="$S_x$")
ax.plot(ω[half], np.log(S_xp74[half]), label="$S_{x'} = S_x + S_w$")
ax.set_xticks(*π_ticks)
ax.set_xlabel(r"$\omega$")
ax.set_ylabel("log spectral density")
ax.legend()

ax = axes[1]
ax.plot([0], [1.0], "kx", ms=8, label="true identity lag at $t = 0$")
ax.plot(t74, bp_identity, "o-", label="estimated, identity lag")
koyck_t = t74[t74 >= 0]
ax.plot(koyck_t, 0.9**koyck_t, "k+", ms=10, label="true Koyck lag $0.9^t$")
ax.plot(t74, bp_koyck, "s-", label="estimated, Koyck lag")
ax.set_xticks(np.arange(-8, 13, 4))
ax.set_xlabel("$t$")
ax.set_ylabel("lag coefficient")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9,
          frameon=False)
plt.tight_layout()
plt.show()
```

季节性噪声使系数之和保持无偏，因为该噪声在频率零处没有功率。

它把恒等滞后在滞后零处的系数降低到约 $0.63$，并且在两种滞后分布中都加入了季节性波纹，包括对 $x'$ 未来值的系数。

{doc}`sargent_surico` 使用了相同的论证：一个在频率零处没有功率的成分，会使滞后系数之和 $h(0) = S_{yz}(0)/S_z(0)$ 保持不变。

下面的函数在频率域中求解对 $x'$ 的一组滞后值对 $y'$ 进行回归的大样本正规方程。

它的可选参数 `weight` 会把 $x'$ 的谱密度和 $y'$ 与 $x'$ 的互谱乘以 $|\tilde k(\omega)|^2$，这正是对 $y'$ 和 $x'$ 同时用滤波器 $k$ 进行滤波的效果；{ref}`ae_ex_filter` 将用到它。

```{code-cell} ipython3
def constrained_lag(b_ft, lags, weight=None):
    """Large-sample least squares coefficients on x'(t - j), j in lags,
    for the true lag with Fourier transform b_ft and c = 0."""
    wt = np.ones(n_grid) if weight is None else weight
    M = np.array([[np.mean(wt * S_xp74 * np.cos(ω * (j - k))) for k in lags]
                  for j in lags])
    m = np.array([np.mean(wt * S_x74 * b_ft * np.exp(1j * ω * j)).real
                  for j in lags])
    return np.linalg.solve(M, m)


print("identity lag, x'(t) only:         ",
      np.round(constrained_lag(b_identity_ft, [0]), 3))
print("identity lag, x'(t) and x'(t - 1):",
      np.round(constrained_lag(b_identity_ft, [0, 1]), 3))
```

仅以 $x'(t)$ 作为回归量时，系数趋近于 $0.80$，即经典变量测量误差模型中的衰减因子 $1/(1 + 1/4)$。

该系数相对于滞后零处无约束系数 $0.63$ 来说偏误更小，但无偏估计的系数之和从 $1$ 降到了 $0.80$（而无约束回归能够无偏地估计这一系数之和）。

加入 $x'(t-1)$ 后，系数趋近于 $0.58$ 和 $0.34$，尽管真实滞后分布把全部权重都放在了日期零上。

{cite:t}`Sims1974` 报告的是 $0.80$，以及 $0.58$ 和 $0.31$。

我们按照他的脚注 6 和公式 (2.6) 进行的计算，对第二个系数得到的是 $0.34$，而我们尝试过的其他变体给出的结果都在 $0.33$ 到 $0.34$ 之间。

他写道：

> 如果这些是对某种短期劳动需求函数的估计，那么"短期规模报酬递增"的证据似乎会非常有力，而通过使滞后分布保持较短，季节性偏误存在的证据就会被掩盖。

他的补救方法是对两个变量都用同一个滤波器 $k$（他写作 $a$）进行滤波，该滤波器去除了季节性频率附近的功率。

对两个变量同时滤波，使无约束滞后分布 $b'$ 保持不变，并把受约束准则中的权重 $S_{x'}$ 替换为 $|\tilde k|^2 S_{x'}$。

这样一来，受约束最小二乘法就会在非季节性频率处拟合 $\tilde b'$，而在这些频率处 $\tilde b'$ 接近于 $\tilde b$。

{doc}`sargent_surico` 描述了相反的滤波器选择。

卢卡斯带参数 $\beta$ 的双边移动平均，把权重 $|\tilde k|^2 S_x$ 集中在频率零附近。

对两个经过滤波的序列进行单系数回归，收敛于以 $|\tilde k|^2 S_x$ 加权的 $\tilde b$ 的平均值，而当 $\beta \to 1$ 时，该平均值趋近于滞后系数之和 $\tilde b(0)$。

(ae_seasonal_section)=
## 动态模型中的季节调整

### 动态系统中的滤波

{cite:t}`Sims1993` 指出，一个完整的动态系统不具备 {ref}`ae_lag_section` 中回归所具有的那种不变性。

如果 $y(t) = A * \varepsilon(t)$ 是一个向量过程的移动平均表示，而计量经济学家使用滤波后的数据 $c * y$，那么移动平均算子就变成了 $c * A$：

> 因此，与回归情形（其中 $b$ 不受滤波影响）相反，在一个完整的动态系统中，所估计的基本参数 $A$ 会因滤波而改变。

在回归中，计量经济学家只对给定 $x$ 时 $y$ 的条件分布建模。

对 $y$ 和 $x$ 同时用同一个滤波器滤波，会把互谱和 $x$ 的谱都乘以 $|\tilde c|^2$，因此 $\tilde b = S_{yx}/S_x$ 不会改变。

而在动态系统中，计量经济学家对所有变量的联合分布建模，其谱密度矩阵为 $\tilde A \tilde A^*$，滤波会把 $\tilde A$ 替换为 $\tilde c \tilde A$。

理性预期模型的跨方程约束，把主体决策规则的系数与主体所预测的过程的参数联系在一起，因而也把偏好和技术的参数与整个算子 $A$ 联系在一起。

因此，将一个未经滤波的模型拟合到经过滤波的数据上，会使这些参数的估计值发生偏移。

如果滤波器的频率响应仅在孤立频率处为零，同时对模型也进行滤波，则可以恢复 {ref}`ae_ar_section` 中所述的不变性，正如 {ref}`ae_ex_invariance` 所示。

辛姆斯笔下的计量经济学家则反其道而行，把经过滤波的数据当作未经调整的数据来处理。

{cite:t}`HansenSargent1993` 用他们的准则 {eq}`ae_hs_criterion` 比较了 {ref}`ae_ar_section` 中的几种操作。

在他们归于辛姆斯的表述中，计量经济学家对数据而非模型进行滤波，于是滤波后数据的谱密度 $F^a(\omega) = c(e^{-i\omega}) F(\omega) c(e^{i\omega})^\top$ 替代了 $F(\omega)$，而 $G(\omega, \delta)$ 保持不变。

在理想季节调整 {eq}`ae_hs_ideal` 中，计量经济学家删除了季节性频带。

汉森和萨金特用 {eq}`ae_hs_criterion` 的第二项来陈述辛姆斯支持使用经调整数据的论证：

> 其论点是：项 $A_2(\delta) = (1/2\pi)\int_{-\pi}^{\pi} \operatorname{trace}[G(\omega, \delta)^{-1} F^a(\omega)] \, d\omega$ 在 $F^a(\omega)$（若用未调整数据则为 $F(\omega)$）较大的频率处赋予近似误差最大的权重。由于 $F(\omega)$ 恰好在 $G(\omega, \delta)$ 设定错误最严重的那些频率处较大，用 $F^a(\omega)$ 而非 $F(\omega)$ 加权，将能减小设定错误对偏好和技术参数估计值的影响。

他们在一个脚注中补充道，季节调整有一个效率上的代价：理性预期模型在各方程及各频率之间施加的过度识别约束，在被调整所抑制的高功率季节性频率处信息量最大。

{cite:t}`Sims1993` 描述了对经过滤波的数据拟合自回归时的极限情况。

极限系数使模型的一步预测滤波器与滤波后数据的一步预测滤波器之间的二次距离最小化，该距离以滤波后数据的谱密度加权。

假设该参数化能够在季节性频带之外很好地匹配滤波后数据的预测滤波器，但不能在像这些频带那么短的区间上剧烈变化，并且这些频带很窄。

那么，当调整将滤波后数据在这些频带内的谱密度推向零时，拟合最好的滤波器会在频带之外拟合得很好，并在频带内进行插值。

辛姆斯证明，用一个在这些频带内任意的滤波器去拟合在该处功率近乎为零的数据，会使一步预测误差膨胀"一加上季节性频带总长度与 $2\pi$ 之比"。

### 汉森和萨金特的实验

{cite:t}`HansenSargent1993` 研究了一个线性二次版本的随机增长模型，其中计划者选择消费、投资和资本。

在真实模型中，生产率参数 $\gamma_{s(t)}$ 随季度 $s(t)$ 周期性变化，取值为 $0.13$、$0.1$、$0.1$、$0.08$；调整成本参数为 $\phi_1 = 0.3$；禀赋冲击 $d_t$ 服从系数为 $0.4$ 的一阶自回归。

计量经济学家拟合的模型在各方面都正确，除了它采用了一个恒定的生产率参数 $\gamma$。

计量经济学家对其他所有参数都施加了真实值，并估计了 $\gamma$、$\phi_1$，以及禀赋冲击自回归中滞后 $1$、$4$、$5$ 的系数 $a_1$、$a_4$、$a_5$。

汉森和萨金特将 {eq}`ae_hs_criterion` 应用于把每年四个观测值堆叠起来的过程，因此均值 $\nu$ 包含了四个季节性均值。

一个具有恒定 $\gamma$ 的模型，在每个季度都蕴含相同的均值。

他们的方程 (4.11) 把均值项写成在频率 $0$、$\pi/2$、$\pi$、$3\pi/2$ 处对季节性均值误差的傅里叶分量求和，每一项再除以模型在该频率处 $y_t$ 的谱密度。

汉森和萨金特比较了三种数据：

* 未经调整的数据，其准则为 {eq}`ae_hs_criterion`；
* 计量经济学家通过对季节性虚拟变量进行回归而去除季节性均值后的数据，其准则去掉了 {eq}`ae_hs_criterion` 的均值项；以及
* 经理想调整的数据，其准则从前两项中删除了季节性频带，并去掉了均值项。

他们的表 1 报告了三种准则的最小化点：

| 参数 | 季节性未调整 | 去除季节均值 | 季节性调整 | 真值 |
|---|---|---|---|---|
| $\gamma$ | 0.0996 | 0.1030 | 0.1025 | $\gamma_{s(t)}$ |
| $\phi_1$ | 0.4132 | 0.2854 | 0.3007 | 0.3000 |
| $a_1$ | 0.931 | 0.3250 | 0.3987 | 0.4000 |
| $a_4$ | 0.4383 | 0.1598 | −0.0003 | 0.000 |
| $a_5$ | −0.4298 | −0.1261 | −0.0005 | 0.000 |

使用未经调整的数据，$a_1$、$a_4$、$a_5$ 的估计把周期性生产率所产生的季节性塞进了禀赋过程，而 $\phi_1$ 的估计高估了调整成本。

去除季节均值后，$a_4$ 和 $a_5$ 的估计仍将一些季节性塞进禀赋过程，而 $\phi_1$ 和 $a_1$ 的估计则低于真值。

汉森和萨金特对去除季节均值后数据的估计结果作了解释，其中 $c_t$ 和 $i_t$ 为消费和投资：

> 为了减小季节性频带处的误差，估计把一些季节性塞入了 $\{c_t, i_t\}$——这是模型所允许的唯一途径，即通过禀赋过程。这样做有助于模型在季节性频率处"匹配"，代价是在非季节性频率处的拟合较差。

汉森和萨金特将未调整数据相对于去除季节均值数据而言更大的误差，归因于均值项。

模型只有通过提高其在季节性频率处的谱密度，才能缩小该项，而 $a_4$、$a_5$ 更大的估计值正是做了这件事。

使用理想调整后的数据，$\phi_1$ 和禀赋过程的估计值接近真值，而 $\gamma$ 的估计值 $0.1025$ 恰好等于季度生产率参数的平均值 $(0.13 + 0.1 + 0.1 + 0.08)/4$。

### 辛姆斯的持久收入假说示例

{cite:t}`Sims1993` 用一个持久收入模型给出了两个例子：一个说明经调整数据降低了误差，另一个说明经调整数据增加了误差。

一个具有二次效用和贴现因子 $\beta$ 的消费者面对的总名义利率为 $\beta^{-1}$，因此消费 $C_t$ 是一个鞅，满足

$$
\Delta C_t = (1 - \beta) \sum_{j=0}^{\infty} \beta^j (E_t - E_{t-1}) Y_{t+j} ,
$$

其中 $Y_t$ 为收入。

收入是非季节性成分

$$
Y^N_t = 1.8 \, Y^N_{t-1} - 0.81 \, Y^N_{t-2} + \varepsilon_t ,
$$

（归一化为单位方差）与一个确定性季节性成分（重复模式 $\sqrt{2}, 0, -\sqrt{2}, 0$）之和 $Y_t = Y^N_t + Y^S_t$。

这个确定性季节性成分是完全可预测的，因此它永远不会修正预期收入，也不影响 $\Delta C_t$。

如果 $Y^N_t = \psi(L) \varepsilon_t$，那么 $\Delta C_t = (1 - \beta)\psi(\beta) \varepsilon_t$，而收入新息 $\varepsilon_t$ 关于 $\Delta C_t$ 的回归系数为 $1/[(1 - \beta)\psi(\beta)]$。

{doc}`lq_permanent_income` 将此公式推导为 {eq}`eq:sprob13`，其中用 $d$ 代替 $\psi$。

辛姆斯没有说明 $\beta$ 的取值；我们使用 $\beta = 0.95$，这是他下面第二个例子中系数 $20$ 所蕴含的取值。

当 $\psi(L) = (1 - 0.9L)^{-2}$ 时，该系数为 $(1 - 0.9\beta)^2 / (1 - \beta) = 0.4205$，这正是辛姆斯所报告的值。

一个对收入拟合自回归 $a(L) Y_t = e_t$、并且相信持久收入模型的计量经济学家，会计算出系数 $a(\beta)/(1 - \beta)$。

辛姆斯首先假设计量经济学家对未经调整的数据（没有季节性虚拟变量）拟合九阶自回归。

该大样本自回归是收入过程在九阶自回归族上的 m-投影，因此它用自协方差 $R^N(s) + R^S(s)$ 求解 Yule–Walker 方程，其中 $R^N$ 是 $Y^N$ 的自协方差函数，$R^S(s) = \cos(\pi s/2)$ 是季节性模式的自协方差函数。

```{code-cell} ipython3
β = 0.95
fN_ar2 = ar_spectrum([1.8, -0.81])
fN_ar2 = fN_ar2 / np.mean(fN_ar2)                    # unit variance


def seasonal_autocov(n_lags, gain2=1.0):
    """R^S(s) = cos(π s / 2), times the squared gain of a filter at π/2."""
    return gain2 * np.cos(np.pi * np.arange(n_lags + 1) / 2)


def implied_coefficient(a):
    """Coefficient of ε on ΔC implied by the autoregression a(L) Y = e."""
    a_β = 1 - sum(a_j * β**(j + 1) for j, a_j in enumerate(a))
    return a_β / (1 - β)


a9 = yule_walker(autocov(fN_ar2, 9) + seasonal_autocov(9), 9)
print("AR(9) coefficients:", np.round(a9, 4))
print(f"true coefficient {(1 - 0.9 * β)**2 / (1 - β):.4f}, "
      f"implied by the AR(9): {implied_coefficient(a9):.4f}")
```

我们的投影给出的系数与辛姆斯方程 (17) 的结果一致，除了 $Y_{t-8}$ 上的系数：我们得到的是 $-0.2084$，而辛姆斯写的是 $+0.2084$。

只有负号能重现他所给出的蕴含系数 $0.4925$，即偏误因子 $1.17$。

九阶自回归预测出了大部分确定性季节性成分，但它把部分收入新息归因于一个随机性季节成分，而持久收入模型随之蕴含消费对收入新息的反应，要比实际反应更小。

辛姆斯观察到，将该自回归的预测误差对数据中的 $\Delta C_t$ 进行回归，仍能恢复出 $0.4205$。

该自回归的预测误差等于真实新息加上一个与之正交的分量，而 $\Delta C_t$ 与真实新息成比例。

因此，一个使用九阶自回归的计量经济学家会错误地得出结论，认为消费对收入的反应比理论所蕴含的要强。

接下来，辛姆斯对 $C$ 和 $Y$ 都减去由滤波器 $\kappa(L)\kappa(L^{-1})$ 所提取的季节性成分，进行调整，其中

$$
\kappa(L) = 0.25 \, \frac{1 - L^{16}}{1 - L^4} - 0.0625 \, \frac{1 - L^{16}}{1 - L}
$$

是他写作 $F(L)$ 的滤波器，他把经调整的序列当作未经调整的数据来处理。

经调整数据的谱密度为未经调整数据谱密度乘以 $(1 - |\kappa(e^{-i\omega})|^2)^2$。

辛姆斯报告说，对经调整收入拟合二阶自回归，只得到 $1.0137$ 的偏误因子。

按我们对滤波器的理解，我们对这一计算得到的偏误因子为 $0.893$，而我们尝试过的其他理解也都未能重现 $1.0137$；同一种理解方式对下面他的第二个例子给出 $17.08$，与他的 $17.06$ 相差在 $0.02$ 以内。

我们补充一个辛姆斯未报告的计算：从准则中删除季节性频带，并拟合二阶自回归，可以恢复真值，因为 $Y^N$ 本身就是一个二阶自回归，而确定性季节性成分的全部功率都集中在频率 $\pi/2$ 处。

```{code-cell} ipython3
κ_ft = (0.25 * sum(z**(4 * k) for k in range(4))
        - 0.0625 * sum(z**k for k in range(16)))
adjust2 = (1 - np.abs(κ_ft)**2)**2                # squared gain of 1 - κκ*
z_q = np.exp(-1j * np.pi / 2)                     # the seasonal frequency π/2
κ_q = (0.25 * sum(z_q**(4 * k) for k in range(4))
       - 0.0625 * sum(z_q**k for k in range(16)))
gain2_q = (1 - np.abs(κ_q)**2)**2                 # zero: the seasonal is removed

a2_adj = yule_walker(autocov(fN_ar2 * adjust2, 2)
                     + seasonal_autocov(2, gain2_q), 2)
print(f"AR(2), adjusted data: implied coefficient "
      f"{implied_coefficient(a2_adj):.4f}, bias factor "
      f"{implied_coefficient(a2_adj) / 0.4205:.3f}")

keep_B = seasonal_keep(np.pi / 8)
a2_B, _ = ar_projection(fN_ar2, 2, keep_B)       # the seasonal lies in a deleted band
print("AR(2), seasonal bands deleted:", np.round(a2_B, 4),
      f" implied coefficient {implied_coefficient(a2_B):.4f}")
```

在辛姆斯的第二个例子中，使用经调整数据的计量经济学家，表现比使用未经调整数据的计量经济学家更差。

辛姆斯把 $Y^N$ 替换为单位方差的白噪声，此时真实系数为 $1/(1 - \beta) = 20$，他报告说对未经调整数据拟合九阶自回归蕴含系数 $20.62$，而经调整数据蕴含 $17.06$。

辛姆斯没有说明在这个例子中对经调整数据拟合的自回归阶数；我们像他的第一个例子那样拟合二阶自回归，同时也报告九阶自回归的结果。

```{code-cell} ipython3
f_white = np.ones(n_grid)
a9_w = yule_walker(autocov(f_white, 9) + seasonal_autocov(9), 9)
a2_adj_w = yule_walker(autocov(f_white * adjust2, 2)
                       + seasonal_autocov(2, gain2_q), 2)
a9_adj_w = yule_walker(autocov(f_white * adjust2, 9)
                       + seasonal_autocov(9, gain2_q), 9)
a2_band_w, _ = ar_projection(f_white, 2, keep_B)
print(f"true coefficient:                   {1 / (1 - β):.2f}")
print(f"AR(9), unadjusted data:             {implied_coefficient(a9_w):.2f}")
print(f"AR(2), data adjusted with κκ*:      {implied_coefficient(a2_adj_w):.2f}")
print(f"AR(9), data adjusted with κκ*:      {implied_coefficient(a9_adj_w):.2f}")
print(f"AR(2), seasonal bands deleted:      {implied_coefficient(a2_band_w):.2f}")
γ_adj = autocov(f_white * adjust2, 4)
print("autocorrelations of adjusted white noise, lags 1 to 4:",
      np.round(γ_adj[1:] / γ_adj[0], 3))
print("AR(2) coefficients, adjusted data:", np.round(a2_adj_w, 3))
```

我们对未经调整数据的计算得出 $20.64$，与辛姆斯的 $20.62$ 接近。

辛姆斯的调整滤波器去除了季节性成分，但它也降低了数据在季节性频率附近区域的谱密度，因此计量经济学家把二阶自回归拟合到了一个其谱密度存在凹陷（而白噪声没有）的过程上。

经调整的白噪声具有正自相关，滞后 1 至 3 处在 $0.08$ 到 $0.10$ 之间，因此二阶自回归具有正系数 $0.076$ 和 $0.082$，且 $a(\beta) = 0.854$。

计量经济学家把实际上并不存在的持续性归因于收入新息，并推断消费对收入新息的反应，比实际情况更强。

从准则中删除季节性频带，让其他频率保持不变，在频带之外拟合的二阶自回归的系数等于零，蕴含真实系数 $20$。

在 {ref}`ae_ex_invariance` 中，计量经济学家对模型和数据都进行了滤波。

辛姆斯总结道：

> 使用未经调整的数据，并配合一个对季节性变动有正确设定的模型，永远是最佳选择。但如果把季节性当作模型中的一种"麻烦"成分而随意处理，可能导致比使用经调整数据所产生的误差更大的误差。

(ae_garbling_section)=
## 淆化与数据处理不等式

{doc}`blackwell_kihlstrom` 把一个实验称为另一个实验的 **淆化（garbling）**，如果它的信号可以通过一个马尔可夫核从另一个实验的信号生成。

{ref}`数据处理不等式 <bk_data_processing>` 指出，对两个分布施加同一个马尔可夫核不会增大它们之间的任何 f-散度（包括 KL 散度），而且当该核是由这对分布的一个充分统计量所导出时，散度不变。

滤波、删除频带、去除季节均值和抽样都是淆化，而该不等式整理了本讲对这些操作所得出的结论。

### 滤波器、频带与数据处理不等式

当计量经济学家用 $c(L)$ 对数据滤波，并以同样方式对模型滤波时，在真实过程下和模型下，滤波后的序列都是未滤波序列的同一个函数。

因此滤波是对两个过程施加同一个（确定性的）马尔可夫核，数据处理不等式表明滤波不会增大它们之间的散度。

当频率响应 $c(e^{-i\omega})$ 至多在孤立频率处为零时，滤波会把 $f$ 和 $g$ 都乘以 $|c(e^{-i\omega})|^2$，在其他所有频率处比值 $f/g$ 保持不变，因此散度率 {eq}`ae_kl_rate` 不发生变化。

*对数据和模型同时施加一个频率响应至多在孤立频率处为零的滤波器，无论该滤波器在这些频率附近多么大幅地压缩谱密度，都不会改变散度率和 m-投影。*

此外，如果数据的谱测度在这些频率处没有质量，那么滤波后的序列在均方意义下决定未滤波序列，于是该滤波器是这对分布的一个充分统计量，{ref}`ae_ar_section` 中的不变性正是数据处理不等式的等号情形。

辛姆斯的滤波器 $1 - \kappa(L)\kappa(L^{-1})$ 在 $\pm\pi/2$、$\pi$ 以及接近 $\pm 0.485\pi$ 的两个频率处为零。

它去除了确定性季节性成分（其谱测度的全部质量都在 $\pm\pi/2$ 处），而等号对剩余的部分成立，正如 {ref}`ae_ex_invariance` 所示。

这种不变性属于 KL 散度，它通过比值 $f / g$ 逐频率地比较两个过程。

一个衡量概率质量需要移动多远的距离度量则不具备这一性质。

{doc}`exponential_families` 中 $N(0, \Sigma_1)$ 和 $N(0, \Sigma_2)$ 之间的平方 2-Wasserstein 距离为 $\operatorname{tr}\left(\Sigma_1 + \Sigma_2 - 2 (\Sigma_1^{1/2} \Sigma_2 \Sigma_1^{1/2})^{1/2}\right)$ {cite}`Gelbrich1990`。

当 $T$ 较大时，两个平稳过程的 $T$ 个连续观测值的协方差矩阵都近似地被同一个傅里叶基所对角化，因此对于两个均值为零的高斯过程，该距离除以 $T$ 后收敛于

$$
\frac{1}{2\pi} \int_{-\pi}^{\pi} \left( \sqrt{f(\omega)} - \sqrt{g(\omega)} \right)^2 d\omega .
$$ (ae_w2_rate)

对两个过程都用 $c(L)$ 进行滤波，会使被积函数乘以 $\lvert c(e^{-i\omega}) \rvert^2$，因此即使滤波不改变散度率，它也会改变该距离。

我们对 $\rho = 0.8$ 的一阶自回归和方差为 $2$ 的白噪声验证 {eq}`ae_w2_rate`，并用 $1 - 0.9 L$ 对两者进行滤波。

```{code-cell} ipython3
def w2_squared_gaussian(S1, S2):
    """Squared 2-Wasserstein distance between N(0, S1) and N(0, S2)."""
    root = sqrtm(S1)
    return np.trace(S1 + S2 - 2 * np.real(sqrtm(root @ S2 @ root)))


def w2_rate(f, g):
    """(1/2π) ∫ (√f - √g)² dω on the grid."""
    return np.mean((np.sqrt(f) - np.sqrt(g))**2)


f_ar, g_wn = ar_spectrum(0.8), ar_spectrum(0.0, 2.0)
for T_w in (100, 400):
    S_f, S_g = toeplitz(autocov(f_ar, T_w - 1)), toeplitz(autocov(g_wn, T_w - 1))
    print(f"T = {T_w}: W2² / T = {w2_squared_gaussian(S_f, S_g) / T_w:.4f}")

gain_sq = np.abs(1 - 0.9 * z)**2
print(f"formula (ae_w2_rate): {w2_rate(f_ar, g_wn):.4f}")
print(f"filtered by 1 - 0.9L: W2 rate {w2_rate(gain_sq * f_ar, gain_sq * g_wn):.4f}, "
      f"KL rate {kl_rate(f_ar, g_wn):.4f} before and "
      f"{kl_rate(gain_sq * f_ar, gain_sq * g_wn):.4f} after")
```

滤波使 KL 散度率保持在原值，却改变了 Wasserstein 率。

{doc}`exponential_families` 对单个随机变量的变换描述了同样的对比。

滤波器无法将一个频带从似然中删除。

一个频率响应在某个频带上为零的滤波器，会使滤波后的过程成为线性确定性的，而假定谱密度与零有正距离的公式 {eq}`ae_kl_rate` 便不再适用。

例如，如果真实过程和模型都是方差分别为 $1$ 和 $2$ 的白噪声，那么滤波后的模型就等于滤波后真实过程的 $\sqrt{2}$ 倍，因此在任意 $T$ 处，$T$ 个滤波后观测值的分布之间的散度，都等于 $T$ 个未滤波观测值的分布之间的散度。

汉森和萨金特则改为在频率域中定义理想季节调整，即从频率域似然中省略季节性频率。

在频率 $\omega_j = 2\pi j / T$（$j = 0, \ldots, T - 1$）处的有限傅里叶变换 $w_j$，是样本的一个可逆线性变换，因此在频带内的频率处丢弃这些变换，在任意样本量下都是一种淆化。

除以 $T$ 后，剩余变换的分布之间的散度，收敛于限制在频带之外的频率集合 $K$ 上的散度率：

$$
D_K(f \| g) = \frac{1}{4\pi} \int_K \left[ \frac{f(\omega)}{g(\omega)} - 1 - \log \frac{f(\omega)}{g(\omega)} \right] d\omega \leq D(f \| g) .
$$ (ae_dpi_bands)

$D_K$ 的两倍，等于 {eq}`ae_hs_ideal` 的第一项减去不依赖于 $\delta$ 的那些项，因此 {eq}`ae_hs_ideal` 之后所述的"受限率至多等于全率"，正是数据处理不等式。

当 $f = g$ 在频带内几乎处处成立时，等号成立：此时在大样本中，频带内的变换在两个过程下具有相同的分布，并且与其余变换相互独立，因此丢弃它们不会损失任何能够区分两个过程的信息。

像辛姆斯笔下的计量经济学家那样只对数据滤波而不对模型滤波，只对两个分布中的一个施加该核，数据处理不等式对此并无说明。

辛姆斯的持久收入示例指向相反的方向，尽管每一组比较同时也改变了自回归的阶数。

在第一个例子中，经调整数据使偏误因子更接近于一：对未经调整数据拟合九阶自回归为 $1.17$，而对经调整数据拟合二阶自回归，按我们的计算为 $0.893$，按辛姆斯的计算为 $1.0137$。

在第二个例子中，经调整数据使蕴含系数从 $20.64$（二阶自回归）移至 $17.08$，或者用九阶自回归则移至 $16.82$，都离真值 $20$ 更远。

### 一条布莱克韦尔链

汉森和萨金特的三种数据按淆化关系排序。

去除季节均值后的数据，是把未调整数据对季节性虚拟变量回归后的残差，因此它是未调整数据的一个函数。

经理想调整的数据是去除季节均值数据的一个函数。

当 $T$ 为 4 的倍数时，季节性虚拟变量所张成的空间，与频率 $0$、$\pi/2$、$\pi$、$3\pi/2$ 处的有限傅里叶向量所张成的空间相同，因此去除季节均值相当于丢弃这四个频率处的变换，而理想调整则额外丢弃了 $\pi/2$、$\pi$、$3\pi/2$ 周围频带内的变换。

这三种数据构成了傅里叶变换的嵌套集合，在任意样本量下，每一种都是前一种的淆化。

对每个 $\delta$，从这三个准则中各自减去不依赖于 $\delta$ 的项，剩下的都是相应淆化之后真实过程与 $\delta$ 处模型之间散度率的两倍。

因此在每个 $\delta$ 处，散度从第一种数据到第二种数据、从第二种数据到第三种数据都是弱递减的。

最小化后的散度也同样递减：如果 $\delta^*$ 使更精细数据的散度最小，那么更粗糙数据对应的最小值至多等于在 $\delta^*$ 处的粗糙散度，而后者又至多等于在 $\delta^*$ 处的精细散度。

在汉森和萨金特的表 1 中，估计量概率极限的误差也在每一步都递减。

我们用季度生产率参数的平均值 $0.1025$ 来衡量 $\gamma$ 的误差。

```{code-cell} ipython3
table_1 = {"γ": (0.0996, 0.1030, 0.1025), "φ_1": (0.4132, 0.2854, 0.3007),
           "a_1": (0.931, 0.3250, 0.3987), "a_4": (0.4383, 0.1598, -0.0003),
           "a_5": (-0.4298, -0.1261, -0.0005)}
true_values = {"γ": np.mean([0.13, 0.1, 0.1, 0.08]), "φ_1": 0.3, "a_1": 0.4,
               "a_4": 0.0, "a_5": 0.0}
print("absolute errors   unadjusted   means removed   ideally adjusted")
for name, estimates in table_1.items():
    errors = np.abs(np.array(estimates) - true_values[name])
    print(f"{name:>15}" + "".join(f"{e:15.4f}" for e in errors))
```

布莱克韦尔定理指出，一个了解某个实验似然的决策者，用该实验所能做到的，至少不会比用它的任何淆化更差，在任何决策问题中皆是如此。

辛姆斯的结论——"使用未经调整的数据，并配合一个对季节性变动有正确设定的模型，永远是最佳选择"——正是该定理在估计问题上的对应版本：在模型设定正确的情况下，删除频率不可能降低最大似然估计量的渐近方差。

汉森和萨金特的表 1 却颠覆了布莱克韦尔的排序。

他们笔下的计量经济学家用一个设定错误模型的似然来评估这三种数据，因此布莱克韦尔定理并不适用，而偏好、技术和禀赋过程参数估计的概率极限，在最粗糙的数据下最接近真值。

汉森和萨金特在引言中描述了他们的颠覆所回应的论点：

> 其他作者曾主张应使用未经季节调整的数据来估计理性预期模型，理由是被建模的主体本身被假定是用未经季节调整的数据来解决预测和信号提取问题的，而他们行为所蕴含的跨方程约束适用于未经季节调整的序列。辛姆斯的回应是，这种论点假定了模型设定正确，并主张一旦承认近似误差存在的可能性，情况就会改变。

这些"其他作者"指 {cite:t}`Sargent1978Seasonal` 和 {cite:t}`Singleton1988`。

模型内部的主体知道真实似然，因此布莱克韦尔定理适用于他们，他们没有理由去淆化自己的数据。

辛姆斯的回应是，该定理不适用于一个模型设定错误的计量经济学家。

{doc}`information_transfer` 描述了决策者可能偏好一个被淆化实验的另一种原因。

### 两对分布

数据处理不等式适用于任意两个分布。

将其应用于真实过程与 $\delta$ 处的模型，它表明淆化不会增大设定错误；汉森和萨金特的理想调整——他们对辛姆斯论证的版本——用的正是这一侧。

将其应用于两个参数值 $\delta$ 和 $\delta'$ 处的模型，它表明淆化不会使它们变得更容易区分。

如果某个淆化把它们映射到同一个分布，它们就变得在观测上等价，这正是汉森和萨金特所说省略频率"可能通过引入额外的最小化点而妨碍识别"的含义。

对于相邻的参数值，散度是费舍尔信息矩阵的一个二次型的二分之一，正如 {doc}`exponential_families` 中所述。

对于在集合 $K$ 中的频率上拟合谱密度为 $g(\omega; \delta)$ 的标量模型，其频率域似然的费舍尔信息矩阵为

$$
\mathcal{I}_K(\delta) = \frac{1}{4\pi} \int_K \nabla_\delta \log g(\omega; \delta) \, \nabla_\delta \log g(\omega; \delta)^\top \, d\omega ,
$$ (ae_info_K)

因此删除频率会在矩阵序的意义下使之减小：$\mathcal{I}_K(\delta) \preceq \mathcal{I}(\delta)$，其中 $\mathcal{I}$ 使用所有频率。

这正是 {doc}`blackwell_kihlstrom` 中数据处理不等式的费舍尔信息形式。

取逆会反转矩阵序，因此在模型设定正确的情况下，$\sqrt{T}$ 倍的估计量误差具有渐近协方差矩阵 $\mathcal{I}_K(\delta)^{-1} \succeq \mathcal{I}(\delta)^{-1}$，这正是汉森和萨金特脚注 11 中所说的效率代价。

当 $\nabla_\delta \log g = 0$ 在被删除频率上几乎处处成立时，两个矩阵相等，此时这些频率不携带任何关于 $\delta$ 的信息。

汉森和萨金特设定正确的例子，即使在删除季节性频率后仍保持可识别，尽管这些参数"在季节性频率处影响最为强烈"：

> 它们以一种方式影响着所有频率，即使在季节性频率被删除后，这种影响也足以保持它们的可识别性。

在这种情形下，删除频带会降低关于参数的信息量，但不会使任何其他参数值与真值在观测上等价。

汉森和萨金特在结论中把这个不等式的两面摆在了一起：

> 第二，当估计一个设定正确的模型时，使用季节调整数据会带来显著的效率损失，而这种损失会随原始数据中季节性重要程度的增加而增大。实践中，估计量的方差与偏误之间可能存在权衡，本文并未探讨这一权衡的各个方面。

他们的脚注 17 补充道："基于导出 (4.2) 的逻辑，关于设定错误模型估计量的渐近分布，也能有所论述。我们计划在后续工作中探讨这一点。"

当数据来自一个谱密度 $f$ 与 $g(\cdot\,; \delta^*_K)$ 不同的高斯过程时（其中 $\delta^*_K$ 是对 $K$ 中频率的 m-投影），$\sqrt{T}(\hat \delta_K - \delta^*_K)$ 具有渐近协方差矩阵 $\mathcal{H}_K^{-1} \mathcal{J}_K \mathcal{H}_K^{-1}$，其中

$$
\mathcal{H}_K = \frac{1}{4\pi} \int_K \left[ \nabla \log g \, \nabla \log g^\top \, \frac{f}{g} + \nabla^2 \log g \left( 1 - \frac{f}{g} \right) \right] d\omega ,
\qquad
\mathcal{J}_K = \frac{1}{4\pi} \int_K \nabla \log g \, \nabla \log g^\top \left( \frac{f}{g} \right)^2 d\omega ,
$$ (ae_sandwich)

其中 $g$ 及其导数都在 $\delta^*_K$ 处取值。

$\mathcal{H}_K$ 是限制在 $K$ 上的散度率的海森矩阵，而 $\mathcal{J}_K$ 是 {eq}`ae_whittle` 的得分除以 $\sqrt{T}$ 后的渐近方差。

因子 $(f/g)^2$ 来自周期图的方差，该方差始终接近 $f^2$。

当 $f = g(\cdot\,; \delta^*_K)$ 时，两个矩阵都等于 $\mathcal{I}_K$，协方差矩阵退化为 $\mathcal{I}_K^{-1}$。

下面的代码对季节性示例计算了删除若干不同宽度频带后的 AR(1) 投影、最小化后的散度，以及 $\hat\rho$ 的渐近方差，分别考虑两种情形：数据仅来自 $x_t$（此时 AR(1) 是正确的），以及数据来自 $y_t = x_t + s_t$。

```{code-cell} ipython3
def ar1_derivatives(ρ, σ2):
    """∇ log g and ∇² log g on the grid for g = σ²/|1 - ρe^{-iω}|², θ = (ρ, σ²)."""
    d1 = np.vstack([2 * np.real(z / (1 - ρ * z)), np.ones(n_grid) / σ2])
    d2 = np.zeros((2, 2, n_grid))
    d2[0, 0] = 2 * np.real(z**2 / (1 - ρ * z)**2)
    d2[1, 1] = -1 / σ2**2
    return d1, d2


def ar1_covariance(f, ρ, σ2, keep):
    """Asymptotic covariance matrix of √T(θ̂ - θ*), formula (ae_sandwich)."""
    d1, d2 = ar1_derivatives(ρ, σ2)
    r = np.where(keep, f / ar_spectrum(ρ, σ2), 0.0)
    H = 0.5 * ((d1 * r) @ d1.T
               + (d2 * np.where(keep, 1 - r, 0.0)).sum(axis=2)) / n_grid
    J = 0.5 * ((d1 * r**2) @ d1.T) / n_grid
    H_inv = np.linalg.inv(H)
    return H_inv @ J @ H_inv


print("band width     ρ*    divergence   Var, x alone   Var, y = x + s")
for Δ in (0, np.pi / 16, np.pi / 8, np.pi / 4, np.pi / 2):
    keep = seasonal_keep(Δ)
    a_K, σ2_K = ar_projection(f_y, 1, keep)
    V_x = ar1_covariance(f_x, ρ_x, 1.0, keep)[0, 0]
    V_y = ar1_covariance(f_y, a_K[0], σ2_K, keep)[0, 0]
    print(f"{Δ / np.pi:9.4f}π {a_K[0]:7.4f} "
          f"{kl_rate(f_y, ar_spectrum(a_K, σ2_K), keep):11.5f} "
          f"{V_x:13.4f} {V_y:15.4f}")
```

当频带宽度为 $\pi/2$ 时，只剩下低于 $\pi/4$ 的频率。

当 AR(1) 设定正确时，删除宽度为 $\pi/8$ 的频带，会使 $\hat\rho$ 的渐近方差从 $0.190$ 升至 $0.194$，约增加 2%，因为关于 $\rho$ 的信息集中在低频处。

汉森和萨金特的脚注 11 对理性预期模型给出了不同的描述：它们的跨方程约束把大量信息放在高功率的季节性频率处，而在这些地方删除频带的代价更高。

在季节性示例中，使用所有频率的估计量渐近方差为 $4.57$，是 AR(1) 正确时方差的 24 倍。

季节性峰值处的周期图纵坐标（此处 $f/g$ 很大）以权重 $(f/g)^2$ 进入 $\mathcal{J}_K$。

删除宽度为 $\pi/8$ 的频带会去掉这些纵坐标，将方差降至 $0.31$，因此在这里删除频带同时降低了偏误和方差。

*删除频率所带来的效率代价，只有在模型设定正确的情况下才有保证。*

{ref}`ae_ex_tradeoff` 在季节性成分较小时寻找权衡偏误与方差的最优频带宽度。

{doc}`specification_tests` 构造了一个检验，比较删除频带后的估计量与全频带估计量，并利用 {eq}`ae_sandwich` 在模型设定错误时计算二者之差的方差。

### 散度，而非估计值

数据处理不等式对散度作出界定，但它并不说明最小化点会移向何处。

删除低频频带而非季节性频带，同样也是一种淆化。

```{code-cell} ipython3
dist_0 = np.minimum(ω, 2 * np.pi - ω)
print(f"all frequencies:                 ρ* = {a_full[0]:.4f},  "
      f"divergence {kl_rate(f_y, g_full):.4f}")
for Δ in (np.pi / 8, np.pi / 4):
    keep_low = dist_0 >= Δ / 2              # delete a band of width Δ around zero
    a_low, σ2_low = ar_projection(f_y, 1, keep_low)
    print(f"low band of width {Δ / np.pi:.3f}π deleted: ρ* = {a_low[0]:.4f},  "
          f"divergence {kl_rate(f_y, ar_spectrum(a_low, σ2_low), keep_low):.4f}")
```

最小化散度从 $0.429$ 降至 $0.366$ 和 $0.330$，这是不等式所要求的，但 $\rho^*$ 却从 $0.62$ 降至 $0.25$ 和 $0.02$，离非季节性成分的系数 $0.9$ 更远。

这种淆化丢弃了季节性成分几乎没有功率、而关于 $\rho$ 的大部分信息所在的那些频率：当 AR(1) 设定正确时，频率零附近宽度为 $\pi/8$ 的频带持有 $s_t$ 方差的 0.03%，以及 $\mathcal{I}(\rho)$ 的 91%。

当一种淆化恰好丢弃了模型出错的那些频率、而保留了携带关于计量经济学家所关心参数信息的那些频率时，它可以改善对这些参数的估计。

汉森和萨金特在结论中的第三点限定正是针对这种情况："设定错误模型估计的特定例子违背辛姆斯的建议，这无疑是可能的。"

他们关于理想调整何时有效的条件，描述的正是一种恰好丢弃设定错误部分的淆化。

如果对于某个 $\delta_0$，模型在季节性频带之外匹配 $F$ 且均值也匹配，那么该淆化会把真实过程和 $\delta_0$ 处的模型映射到同一个分布，因为两个均值相同、谱密度相同的高斯过程就是同一个过程。

此时 $\delta_0$ 处被淆化后的散度为零，是其可能取得的最小值。

汉森和萨金特关于测量误差的脚注 12 也符合这种解读：

> 严格来说，为了借助这种论证——即忽略季节性频率能够保持一致性——我们必须假设测量误差是*纯*季节性的。这样的测量误差过程将是线性确定性的，即能够从其自身的过去线性完全预测。

要使删除频带能够完全消除某个测量误差，该误差的谱密度必须在频带之外为零。

此时该谱密度对数的积分为 $-\infty$，而 {ref}`ae_ar_section` 的科尔莫哥罗夫公式给出一步预测误差方差 $\sigma^2_\infty = 0$。

### 低频滤波器

汉森和萨金特在论文结尾把该论证推广到了其他滤波器：

> 形式上，支持使用季节调整数据的同样论证，也适用于那些被滤波以消除（比如说）低频成分的数据。例如，霍德里克和普雷斯科特（1980）设计出的本质上是一个高通滤波器，它从时间序列中消除了非常低频的成分，同时保留商业周期及更高频率的成分不变。普雷斯科特及许多其他研究者，都曾尝试将用霍德里克-普雷斯科特滤波器滤波后的数据，与他们明确设计用于捕捉商业周期频率、但其低频性质并不信任的理论模型相匹配。这种实证策略大概可以通过恰当地应用我们的近似准则 (4.2) 来合理化。

{cite:t}`HodrickPrescott1997` 的滤波器（平滑参数为 $\lambda$）的周期成分具有频率响应

$$
h(\omega) = \frac{4 \lambda (1 - \cos \omega)^2}{1 + 4 \lambda (1 - \cos \omega)^2} ,
$$

它仅在 $\omega = 0$ 处为零。

由于 $h(0) = 0$，该滤波器去除了均值，于是 {eq}`ae_kl_rate_vector` 中的均值项消失；由于 $h$ 在其他任何频率处都不为零，对数据和模型同时滤波，散度率的其余部分保持不变。

对于本讲所讨论的平稳过程，因此，对经霍德里克-普雷斯科特滤波后的数据拟合模型的高斯最大似然估计（同时以同样方式对模型的谱密度滤波），收敛于与对未滤波数据（去掉均值项）估计相同的 m-投影。

在大样本中，滤波器可以通过三种方式改变计量经济学家所估计的内容：

* 它可以只应用于数据而不应用于模型，正如辛姆斯的表述那样；
* 它可以被替换为从频率域似然中删除一个低频频带，这是一种淆化，当模型主要在低频处出错时（这正是汉森和萨金特所描述的情形），它可以改善估计；或者
* 它可以配合一个并非似然的准则使用，比如经滤波数据与经滤波模型的若干方差和协方差之间的距离，在该准则中滤波器的频率响应对各频率进行加权。

下面的代码使用季度数据常用的平滑参数 $\lambda = 1600$。

```{code-cell} ipython3
λ = 1600
h_hp = 4 * λ * (1 - np.cos(ω))**2 / (1 + 4 * λ * (1 - np.cos(ω))**2)
print(f"D(f || g) = {kl_rate(f_y, g_full):.6f},  "
      f"D(h²f || h²g) = {kl_rate(h_hp**2 * f_y, h_hp**2 * g_full):.6f}")
a_hp, _ = ar_projection(h_hp**2 * f_y, 1)
print(f"AR(1) projection of filtered data, unfiltered model: ρ* = {a_hp[0]:.4f}")
```

在季节性示例中，将未滤波的 AR(1) 拟合到经滤波数据上，给出 $\rho^* = 0.16$，因为该滤波器去除了把投影拉向 $0.9$ 的低频功率。

### 抽样

对连续时间过程在整数日期处进行抽样，同样是一种淆化：无论在真实过程还是模型下，抽样后的序列都是连续时间路径的一个函数。

辛姆斯在其表 I 第 (4) 列中所用的在单位区间上取平均的操作也是如此。

{eq}`ae_folding` 的分母（即抽样回归量的谱密度），在频率域中展示了这种淆化：抽样把频率 $\omega + 2\pi k$ 的贡献都加到了频率 $\omega$ 上。

将数据处理不等式应用于两个连续时间模型，它表明抽样不会使它们变得更容易区分。

两个谱密度折叠后得到相同离散时间谱密度的连续时间过程，从抽样数据来看是在观测上等价的，而在辛姆斯的设定中，不同的连续时间滞后分布可能对应相同的离散时间滞后分布 $B$。

一个把 $B$ 解读为 $b$ 的计量经济学家会面临这一识别问题。

{cite:t}`HansenSargent1983` 对此作了描述：

> 众所周知的一个结论来自连续时间协方差平稳随机过程理论：一般而言，连续时间谱密度函数无法从等间距的离散时间观测中推断出来。这一识别问题通常被称为混叠现象。

他们证明，将连续时间谱密度矩阵限制为有理函数，"在解决混叠问题方面所起的作用，远比此前人们所认识到的要大得多"。

在谱密度为有理函数这一类模型中，一般而言只有有限个连续时间模型在观测上等价；在参数空间的某些区域中"可能根本不存在识别问题"；而对于一阶向量马尔可夫过程，"通常存在一个足够精细的离散抽样间隔，使得连续时间模型可识别"。

抽样在所有连续时间过程的集合上并非一一对应，但它在一个受限的族上却可以是一一对应的。

汉森和萨金特补充道，经济理论所施加的约束，也可以起到识别连续时间模型的作用。

## 结语

设定错误的时间序列模型的最大似然估计量，收敛于真实过程在该模型上的 m-投影。

KL 散度率 {eq}`ae_kl_rate` 按数据谱密度与模型谱密度之比对每个频率收费；在一个分布滞后回归中，回归量的谱密度对每个频率处滞后分布的误差进行加权，正如 {eq}`ae_sims_criterion` 所示。

对一个非季节性成分系数为 $0.9`、季节性成分方差为非季节性成分四分之一的序列拟合一阶自回归，得到 $\rho^* = 0.62$；删除宽度为 $\pi/8$ 的季节性频带，使 $\rho^*$ 升至 $0.87$。

用同一个可逆滤波器对数据和模型同时滤波，不改变投影；删除频带，或仅对数据滤波，则会改变投影。

在 {cite:t}`Sims1971` 的例子中，对抽样数据进行最小二乘法，在滞后零处得到约 $0.43$ 的系数，而连续时间滞后分布在此处为 $1$。

在 {cite:t}`Sims1974` 的例子中，回归量中的季节性噪声，连同一个使估计滞后分布保持较短的约束，会产生这样的系数：若将其解读为短期劳动需求函数，会暗示存在短期规模报酬递增。

在 {cite:t}`Sims1993` 的第一个例子中，一个对未经调整数据设定错误的季节性模型，把消费对收入的反应低估了 $1.17$ 倍；在他的第二个例子中，经调整数据所产生的误差，比未经调整数据更大。

{doc}`phillips_misspecified` 描述了这样一种均衡：主体的信念是 {eq}`ae_hs_criterion` 意义下、对该信念所生成过程的 m-投影；{cite:t}`EspondaPouzo2016` 把这种均衡称为 Berk–Nash 均衡。

{doc}`specification_tests` 描述了比较两个投影的检验，{doc}`divergence_measures` 研究了这些投影所最小化的散度。

滤波、删除频带、去除季节均值和抽样都是淆化，数据处理不等式对它们所留下的散度进行排序；但它并不对估计值进行排序。

汉森和萨金特的三种数据构成了一条淆化链，而他们笔下设定错误的计量经济学家从最粗糙的数据中得到了最好的估计，这颠覆了布莱克韦尔定理为一个了解真实似然的决策者所给出的排序。

在模型设定正确的情况下，删除频率不可能降低估计量的渐近方差；而在设定错误的季节性例子中，删除季节性频带同时降低了偏误和方差。

## 练习

```{exercise}
:label: ae_ex_sampling

{cite:t}`Sims1971` 的表 III 报告了钟形连续时间滞后分布 $b(t) = 4 t e^{-2t}$（$t \geq 0$）对应的离散时间滞后分布 $B$。

1. 证明 $\tilde b(\omega) = 4/(2 + i\omega)^2$。
2. 使用函数 `triangle_lag`、`sampled_lag` 和 `band_limited_lag`，对 $t = -4, \ldots, 8$ 计算该表的第 (2)、(3)、(5) 列，并将 $B(0)$ 和 $B(1)$ 与 $b(0)$ 和 $b(1)$ 作比较。
3. 在第 (5) 列中，$B(t) = \int b(s) \frac{\sin \pi (t - s)}{\pi (t - s)} \, ds$。证明在整数 $t$ 处 $B(t) = (-1)^t \int b(s) \frac{\sin \pi s}{\pi (s - t)} \, ds$，并用这一公式预测负 $t$ 处 $B(t)$ 的符号。
```

```{solution-start} ae_ex_sampling
:class: dropdown
```

以下给出一种解法。

对于第 1 部分，$\tilde b(\omega) = 4 \int_0^\infty t e^{-(2 + i\omega) t} \, dt = 4 / (2 + i\omega)^2$。

```{code-cell} ipython3
b_hump = lambda t: np.where(t >= 0, 4 * t * np.exp(-2 * t), 0.0)
b_hump_ft = lambda w: 4 / (2 + 1j * w)**2

print_lag_table(t_vals, b_hump(t_vals), triangle_lag(b_hump, t_vals),
                sampled_lag(b_hump_ft, S_ou, t_vals),
                band_limited_lag(b_hump_ft, t_vals))
```

计算出的各列与辛姆斯表 III 一致，该表的标题将滞后分布印为 $\exp(-2t)$，而其图形及第 (1) 列对应的是 $4t\exp(-2t)$。

连续时间滞后在 $t = 0$ 处为零，并在两个抽样日期之间的 $t = 0.5$ 处达到峰值。

在第 (2) 和 (3) 列中，尽管 $b(0) = 0$，但 $B(0) \approx 0.27$，而 $B(1) \approx 0.5$ 接近 $b(1) = 0.54$；在第 (5) 列中，$B(0) = 0.29$，$B(1) = 0.60$。

对抽样数据进行最小二乘法，会把日期 $0$ 到 $1$ 之间发生的部分响应归到日期 $0$ 上。

对于第 3 部分，在整数 $t$ 处，$\sin \pi (t - s) = (-1)^{t+1} \sin \pi s$，因此 $B(t) = (-1)^t \int b(s) \frac{\sin \pi s}{\pi (s - t)} \, ds$。

当 $t < 0$ 时，因子 $1/(s - t)$ 对每个 $s \geq 0$ 都为正。

当 $|t|$ 较大时，该积分近似为 $\frac{1}{\pi |t|} \int b(s) \sin \pi s \, ds = \frac{\operatorname{Im} \tilde b(-\pi)}{\pi |t|}$，而 $\operatorname{Im} \tilde b(-\pi) = \operatorname{Im} \, 4/(2 - i\pi)^2 > 0$。

因此在负 $t$ 处，$B(t)$ 的符号与 $(-1)^t$ 相同：在 $t = -2$ 和 $-4$ 处为正，在 $t = -1$ 和 $-3$ 处为负，正如表中所示。

```{code-cell} ipython3
print(f"Im b(-π) = {b_hump_ft(-np.pi).imag:.3f}")
exact = integrate.quad(lambda s: b_hump(s) * np.sin(np.pi * s) / (np.pi * (s + 1)),
                       0, 40, limit=200)[0]
print(f"t = -1: integral {exact:.3f}, "
      f"large-|t| approximation {b_hump_ft(-np.pi).imag / np.pi:.3f}")
```

该近似在 $t = -1$ 处较为粗糙，但那里的符号同样正确。

```{solution-end}
```

```{exercise}
:label: ae_ex_filter

回到辛姆斯 1974 年例子中恒等滞后分布且 $c = 0$ 的情形。

假设计量经济学家对 $y'$ 和 $x'$ 都用一个理想季节调整滤波器 $k$ 滤波，该滤波器的频率响应在 $\pi/2$ 和 $\pi$ 周围宽度为 $\Delta$ 的频带内（以及 $-\pi/2$ 周围的对称频带内）为零，在其他地方为一。设 $y'' = k * y'$ 和 $x'' = k * x'$ 为滤波后的序列。

1. 解释为什么对 $y''$ 关于 $x''$ 的滞后值进行回归所得的大样本最小二乘系数，满足 `constrained_lag` 在其参数 `weight` 取为 $|\tilde k|^2$ 时所求解的正规方程。
2. 对 $\Delta \in \{\pi/16, \pi/8, \pi/4\}$，分别计算仅以 $x''(t)$ 为回归量的大样本系数，以及同时以 $x''(t)$ 和 $x''(t-1)$ 为回归量的系数。将它们与未滤波数据对应的系数 $0.80$ 以及 $(0.58, 0.34)$，以及真值 $1$ 和 $(1, 0)$ 作比较。
```

```{solution-start} ae_ex_filter
:class: dropdown
```

以下给出一种解法。

对于第 1 部分，用 $k$ 对两个变量同时滤波，会使 $x'$ 的谱密度以及 $y'$ 与 $x'$ 的互谱都乘以 $|\tilde k|^2$。

因此，对 $y''$ 关于 $x''$ 滞后值回归的大样本矩矩阵，正是未滤波回归中两个谱都以 $|\tilde k|^2$ 加权后的矩矩阵。

等价地，受约束最小二乘法最小化 {eq}`ae_sims_criterion`，其中用 $\tilde b'$ 代替 $\tilde b$，用权重 $|\tilde k|^2 S_{x'}$ 代替 $S_x$。

```{code-cell} ipython3
for Δ in (np.pi / 16, np.pi / 8, np.pi / 4):
    k2 = seasonal_keep(Δ).astype(float)
    one = constrained_lag(b_identity_ft, [0], k2)
    two = constrained_lag(b_identity_ft, [0, 1], k2)
    share_out = np.mean(S_w74 * seasonal_keep(Δ)) / np.mean(S_w74)
    print(f"Δ = {Δ / np.pi:.4f}π:  x''(t) alone {one.round(3)}, "
          f"with x''(t-1) {two.round(3)};  share of Var(w) outside the bands "
          f"{share_out:.2f}")
```

滤波使系数向真值靠拢，频带越宽，移动幅度越大。

当 $\Delta = \pi/8$（辛姆斯对季度数据所推荐的频带宽度）时，仅以 $x''(t)$ 为回归量的系数为 $0.95$，而两个系数一起为 $(0.80, 0.18)$，相比未滤波数据的 $0.80$ 和 $(0.58, 0.34)$ 有所改善。

该滤波器去除了季节性噪声 $w$ 功率最集中的那些频率，因此 $x''$ 中剩余的变化大部分是 $x$ 的变化，变量测量误差偏误也随之减小。

该偏误并未完全消失，因为辛姆斯例子中的噪声 $w$ 在季节性频带之外也有功率：其方差约有 19% 位于宽度为 $\pi/8$ 的频带之外。

辛姆斯在其脚注 6 中把 $w$ 的季节性峰值宽度定为约 $\pi/5$，他建议使用比 $x'$ 谱密度中最宽季节性峰值还要宽的频带。

当 $\Delta = \pi/4$ 时，$w$ 的方差有 12% 位于频带之外。

```{solution-end}
```

```{exercise}
:label: ae_ex_invariance

在前面计算过的辛姆斯第二个持久收入例子版本中，计量经济学家用 $1 - \kappa(L)\kappa(L^{-1})$ 对数据滤波，却把二阶自回归当作未经调整数据来拟合。

1. 假设计量经济学家改为对模型也应用同样的滤波器，使模型的谱密度为 $(1 - |\kappa|^2)^2 \sigma^2/|a(e^{-i\omega})|^2$。写出滤波后数据与滤波后模型之间的散度率，并解释为什么它在 $(a, \sigma^2)$ 上的最小化点，就是未滤波数据在不含季节性成分时的最小化点。
2. 用数值方法验证该最小化点满足 $a = 0$，并蕴含系数 $20$。
```

```{solution-start} ae_ex_invariance
:class: dropdown
```

以下给出一种解法。

对于第 1 部分，该滤波器去除了确定性季节性成分，因此滤波后数据的谱密度为 $(1 - |\kappa|^2)^2 f$，其中 $f = 1$。

设 $g = \sigma^2/|a(e^{-i\omega})|^2$，则滤波后数据相对于滤波后模型的散度率为

$$
\frac{1}{4\pi} \int_{-\pi}^{\pi} \left[ \frac{(1 - |\kappa|^2)^2 f}{(1 - |\kappa|^2)^2 g} - 1 - \log \frac{(1 - |\kappa|^2)^2 f}{(1 - |\kappa|^2)^2 g} \right] d\omega .
$$

在每个 $1 - |\kappa|^2 \neq 0$ 的频率处，括号内的比值即为 $f/g$，正如 {ref}`ae_ar_section` 中的不变性论证所示。

平方增益 $(1 - |\kappa|^2)^2$ 仅在有限多个频率处为零：季节性频率 $\pm\pi/2$ 和 $\pi$，以及 $|\kappa|$ 穿过一的接近 $\pm 0.485\pi$ 的两个频率。

有限集的测度为零，因此该散度率等于白噪声 $f$ 相对于 $g$ 的 $D(f \| g)$，该值在 $a = 0$、$\sigma^2 = 1$ 处为零。

```{code-cell} ipython3
def filtered_criterion(θ, f, gain2):
    """Divergence rate of the filtered data from the filtered AR(2) model."""
    a, σ2 = pacf_to_ar(np.tanh(θ[:2])), np.exp(θ[2])
    return kl_rate(gain2 * f, gain2 * ar_spectrum(a, σ2))


res = minimize(filtered_criterion, [0.3, -0.2, 0.0], args=(f_white, adjust2),
               method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14})
a_fm = pacf_to_ar(np.tanh(res.x[:2]))
print("AR(2) coefficients:", np.round(a_fm, 6) + 0.0,
      f" implied coefficient {implied_coefficient(a_fm):.3f}")
```

对模型和数据都进行滤波，消除了仅对数据滤波所产生的偏误。

```{solution-end}
```

```{exercise}
:label: ae_ex_tradeoff

汉森和萨金特在结论中提到了"估计量的方差与偏误之间可能存在权衡，本文并未探讨这一权衡的各个方面"。

在季节性示例中，设季节性成分 $s_t$ 的方差为 $x_t$ 方差的 $q$ 倍；本讲例子中 $q = 1/4$。

一个计量经济学家对 $T$ 个观测值用频率域最大似然法拟合 AR(1)，并删除宽度为 $\Delta$ 的季节性频带，希望估计非季节性成分的系数 $0.9$。

用渐近均方根误差 $\sqrt{(\rho^*_K - 0.9)^2 + V_K / T}$ 衡量估计量的误差，其中 $\rho^*_K$ 是对频带之外频率的 AR(1) 投影，$V_K$ 是协方差矩阵 {eq}`ae_sandwich` 的 $(1, 1)$ 元素。

1. 对 $q \in \{0, 0.0005, 0.002, 0.005, 0.01, 0.25\}$ 和 $\Delta \in \{0, \pi/32, \pi/16, \pi/8, \pi/4, \pi/2\}$，计算 $\rho^*_K - 0.9$、$V_K$，以及 $T = 400$ 时的渐近均方根误差，并找出使误差最小的频带宽度。在较窄的那些宽度之间进行选择有多重要？
2. 解释为什么当 $q = 0$ 时 $\Delta = 0$ 最优，以及为什么最优频带宽度随 $q$ 增大而增大。
3. 求出 $T = 1600$ 时的最优频带宽度，并解释为什么它们至少不小于 $T = 400$ 时的最优宽度。
```

```{solution-start} ae_ex_tradeoff
:class: dropdown
```

以下给出一种解法。

```{code-cell} ipython3
f_s_unit = f_s / np.mean(f_s)                     # seasonal shape, unit variance
widths = np.pi * np.array([0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2])
header = "".join(f"{Δ / np.pi:9.4f}π" for Δ in widths)

bias_variance = {}
for q in (0, 0.0005, 0.002, 0.005, 0.01, 0.25):
    f = f_x + q * np.mean(f_x) * f_s_unit
    bias, V = [], []
    for Δ in widths:
        keep = seasonal_keep(Δ)
        a_K, σ2_K = ar_projection(f, 1, keep)
        bias.append(a_K[0] - ρ_x)
        V.append(ar1_covariance(f, a_K[0], σ2_K, keep)[0, 0])
    bias_variance[q] = np.array(bias), np.array(V)

print("     q       " + header)
for q, (bias, V) in bias_variance.items():
    print(f"{q:6.4f} ρ*-0.9" + "".join(f"{np.round(b, 4) + 0.0:10.4f}" for b in bias))
    print(f"{'':6s} V_K   " + "".join(f"{v:10.4f}" for v in V))

for T in (400, 1600):
    print(f"\nT = {T}: asymptotic root mean squared error")
    print("     q" + header + "     best")
    for q, (bias, V) in bias_variance.items():
        rmse = np.sqrt(bias**2 + V / T)
        print(f"{q:6.4f}" + "".join(f"{r:10.4f}" for r in rmse)
              + f"   {widths[rmse.argmin()] / np.pi:.4f}π")
```

当 $q = 0$ 时，AR(1) 设定正确，因此对任何频带宽度，投影都等于 $0.9$，而根据数据处理不等式的费舍尔信息形式，$V_K = \mathcal{I}_K^{-1}$ 随 $\Delta$ 增大而上升。

此时使用所有频率是最优选择。

当 $q > 0$ 时，使用所有频率的估计量存在偏误，其方差包含季节性峰值处以权重 $(f/g)^2$ 加权的周期图纵坐标。

删除一个窄频带，能够去除大部分这两者。

进一步加宽频带会继续减小偏误；在 $q$ 较小时，加宽频带会增大方差，因为新增的频率携带了关于 $\rho$ 的信息，而几乎不存在设定错误。

当 $T = 400$ 时，最优频带宽度从 $q = 0.0005$ 时的 $\pi/32$，增长到 $q = 0.002$ 和 $0.005$ 时的 $\pi/16$，$q = 0.01$ 时的 $\pi/8$，再到 $q = 1/4$ 时网格中最宽的宽度。

当 $q \leq 0.005$ 时，在各个窄频带宽度之间，均方根误差几乎持平：最优宽度相比次优宽度，优势约在 0.2% 或更小。

删除某个频带这件事本身，比频带的具体宽度更重要：在 $q = 0.01$、$T = 400$ 时，使用所有频率的误差为 $0.0287$，而使用最优宽度的误差为 $0.0223$。

对于第 3 部分，随着频带加宽，平方偏误减小且不依赖于 $T$，而方差项 $V_K / T$ 随 $T$ 增大而缩小。

更大的样本会相对更看重平方偏误，因此对 $T = 400$ 而言最优的较窄频带，不可能对 $T = 1600$ 而言仍是最优。

在 $q = 0.005$ 时，最优宽度从 $\pi/16$ 上升到 $\pi/8$，差距约为 0.1%；在其他 $q$ 值下则没有变化。

使用所有频率时，误差下降得比使用最优频带时更慢，因为其平方偏误不会缩小：在 $q = 0.01$ 时，$T = 1600$ 对应的误差为 $0.0187$，而使用最优宽度对应的误差为 $0.0112$。

```{solution-end}
```