---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
translation:
  title: 恶性通货膨胀与信息投影
  headings:
    Overview: 概览
    Cagan's hyperinflation model: 凯根恶性通货膨胀模型
    Jacobs' estimator: 雅各布斯的估计量
    Rational expectations and the money–price process: 理性预期与货币-价格过程
    Information projection via the Wiener–Kolmogorov formula: 通过维纳-科尔莫哥洛夫公式进行信息投影
    Jacobs' constrained parameterization and the approximation criterion: 雅各布斯的约束参数化与近似准则
    Jacobs' hyperinflation estimates: 雅各布斯的恶性通货膨胀估计结果
    'Information projection: a closer look': 信息投影：细看一下
    The approximation criterion in detail: 近似准则详解
    Summary: 小结
    Exercises: 练习
---

(sargent_jacobs_1976_v2)=
```{raw} html
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 恶性通货膨胀与信息投影

```{index} single: Hyperinflation; Cagan model
```

```{contents} Contents
:depth: 2
```

## 概览

本讲座介绍 {cite:t}`sargent1976econometric` 中的分析，该研究考察了在恶性通货膨胀期间，对凯根组合平衡方程 {cite}`Cagan` 的几种竞争性估计量的统计性质。

本主题涉及三种估计量：

- **凯根的估计量**——{cite:t}`Cagan` 将实际余额对过去的通货膨胀率进行回归，当其正交性条件成立时该估计量是一致的。
- **雅各布斯的估计量**——{cite:t}`jacobs1975difficulty` 将方程反转，将实际余额对过去的货币增长率进行回归，仅当货币是外生的时该估计量才是一致的。
- **萨金特的批评**——使用理性预期模型表明，当货币不是外生的时，雅各布斯的估计量是有偏的，并预测了其总体极限 {cite}`sargent1976econometric`。

核心的计算技巧是通过维纳-科尔莫哥洛夫公式进行**信息投影**，该公式计算一个协方差平稳过程对另一个过程当前值和过去值的最优线性最小二乘投影。

```{note}
关于宏观经济学中信息投影的解释，参见 {cite:t}`sargent2025macroeconomics` 的脚注17。

关于库尔贝克-莱布勒散度的背景知识，参见 {doc}`divergence_measures` 和 {doc}`likelihood_bayes`。

如果自然界从 $g_{\delta_0}(x)$ 生成数据，而我们拟合错误设定的族 $\{f_\theta(x)\}_{\theta \in \Theta}$，则总体最大似然估计量求解 $\theta_0 = \operatorname{argmax}_{\theta \in \Theta} E_{g_{\delta_0}} \log f_\theta(x)$。

等价地，$f_{\theta_0}(x)$ 是 $\{f_\theta(x)\}_{\theta \in \Theta}$ 中在库尔贝克-莱布勒散度意义下最接近 $g_{\delta_0}(x)$ 的元素，即 {doc}`information_projections` 意义下的 m-投影。
```

```{note}
关于维纳-科尔莫哥洛夫公式及其在宏观经济学中的应用讨论，参见 {cite:t}`Sargent1987` 的第十一章，以及相关线性预测理论，参见 {doc}`linear_models`。
```

这给出了普通最小二乘法（OLS）无论回归是否被正确设定都会收敛到的*总体回归*。

我们先导入所需的包：

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
```

## 凯根恶性通货膨胀模型

关于凯根模型的背景知识，参见入门讲座 {doc}`intro:cagan_ree` 和 {doc}`intro:cagan_adaptive`。

凯根关于恶性通货膨胀期间组合平衡的模型 {cite}`Cagan` 包含两个方程。

第一个是组合平衡方程：

$$
m_t - p_t = \alpha \pi_t + u_t, \qquad \alpha < 0
$$ (eq:portfolio_balance)

这里 $m_t$ 是对数货币供给，$p_t$ 是对数价格水平，$\pi_t$ 是预期通货膨胀率，$u_t$ 是一个扰动项。

第二个是适应性预期方程：

$$
\pi_t = \frac{1-\lambda}{1 - \lambda L} (p_t - p_{t-1}), \qquad 0 < \lambda < 1
$$ (eq:adaptive_exp)

其中 $L$ 是滞后算子，$L^k x_t = x_{t-k}$。

将 {eq}`eq:adaptive_exp` 代入 {eq}`eq:portfolio_balance` 可得凯根的回归方程：

$$
m_t - p_t = \alpha(1-\lambda) \sum_{i=0}^{\infty} \lambda^i (p_{t-i} - p_{t-i-1}) + u_t^*
$$ (eq:cagan_regression)

凯根用非线性最小二乘法估计了该方程。

当且仅当 $u_t^*$ 与当前及过去的 $(p_t - p_{t-1})$ 正交时，即

$$
E[u_t^* (p_{t-j} - p_{t-j-1})] = 0, \qquad \text{for all } j \geq 0.
$$ (eq:orthogonality_cond)

该估计量才是*一致的*。

{eq}`eq:orthogonality_cond` 的一个充分条件是价格水平是外生的。

在这种情况下，货币会适应组合扰动，使得 $\Delta p_t$ 不受 $u_t$ 的影响。

{cite:t}`jacobs1975difficulty` 指出，如果货币反而是外生的，即满足

$$
E[m_s u_t] = 0, \qquad \text{for all } s, t,
$$ (eq:exogeneity_cond)

那么 {eq}`eq:orthogonality_cond`
通常*不成立*。

当货币不对扰动 $u_t$ 做出反应时，价格水平
必须吸收这些扰动——这在 $p_t$ 与 $u_t$ 之间产生了相关性，
从而使凯根的正交性条件失效。

## 雅各布斯的估计量

当货币是外生的时，雅各布斯的论证是将 {eq}`eq:cagan_regression` *反转*，
求解一个以货币为回归变量的关系式。

将 {eq}`eq:cagan_regression` 求解为 $p$ 关于当前及滞后的 $m$ 和 $u$ 的函数，然后整理，可得：

$$
m_t - p_t = \frac{\alpha(1-\lambda)}{1 + \alpha(1-\lambda)} \sum_{i=0}^{\infty} \delta^i (m_{t-i} - m_{t-i-1}) + u_t'
$$ (eq:jacobs_eqn)

**稳定性参数**为

$$
\delta = \frac{\lambda + \alpha(1-\lambda)}{1 + \alpha(1-\lambda)},
$$

且扰动项 $u_t'$（在外生性假设下）与所有当前及滞后的 $m$ 正交。

雅各布斯用非线性最小二乘法估计了 {eq}`eq:jacobs_eqn`，得到了与凯根截然不同的 $\alpha$、$\lambda$ 和 $\delta$ 的估计值。

在他样本中六次恶性通货膨胀的五次中，雅各布斯发现 $\delta \approx 1$，这接近爆炸式增长的边界。

这在经济学上具有重要意义，因为需要 $\delta < 1$ 恶性
通货膨胀才能纯粹由货币增长驱动，而非自我维持的
爆炸式动态。

```{note}
{cite:t}`sargent1973rational` 中的计量经济学外生性检验发现，强有力的证据*反对*了恶性通货膨胀数据中 $m$ 相对于 $p$ 是外生的这一假设。

"实物票据"制度中，货币当局会适应通货膨胀，这必然会造成从价格到货币创造的反馈，从而使雅各布斯的识别假设失效。
```

## 理性预期与货币-价格过程

为了评估在货币外生性失败情况下雅各布斯估计量的表现，{cite:t}`sargent1976econometric` 假设凯根的适应性预期方案等价于理性预期。

通货膨胀-货币创造过程由下式支配：

$$
x_t = \phi (1-\lambda L)(\varepsilon_t - \eta_t)
$$ (eq:inflation_process)

$$
M_t = \phi(1-\lambda)(\varepsilon_t - \eta_t) + (1-L)\varepsilon_t
$$ (eq:money_supply_process)

其中

$$
x_t = (1-L)^2 p_t, \qquad M_t = (1-L)^2 m_t, \qquad \phi = \frac{1}{\lambda + \alpha(1 - \lambda)},
$$ (eq:process_definitions)

且

$$
\eta_t = u_t - u_{t-1}.
$$

这里 $\eta_t$ 和 $\varepsilon_t$ 是均值为零、方差有限的串行独立随机变量，
$E[\eta_t^2] = \sigma_\eta^2$ 且 $E[\varepsilon_t^2] = \sigma_\varepsilon^2$。

我们还允许存在同期协方差

$$
E[\varepsilon_t \eta_t] = \sigma_{\varepsilon\eta},
$$

而 $E[\varepsilon_{t-1}\eta_t] = E[\varepsilon_t \eta_{t-1}] = 0$。

在 {eq}`eq:inflation_process` 和 {eq}`eq:money_supply_process` 下，通货膨胀的一阶差分 $x_t$ 与货币创造百分比的一阶差分 $M_t$ 是平稳的、相关的 MA(1) 过程。

$M$ 的协方差图为

$$
c(\tau) = E[M_t M_{t-\tau}].
$$

为简化记号，设

$$
A = \phi(1-\lambda) + 1, \qquad B = \phi(1-\lambda).
$$

则可直接计算得

$$
c(0) = (A^2 + 1)\sigma_\varepsilon^2 + B^2 \sigma_\eta^2 - 2AB \sigma_{\varepsilon\eta},
$$

$$
c(1) = c(-1) = -A \sigma_\varepsilon^2,
$$

$$
c(\tau) = 0, \qquad |\tau| > 1.
$$

$x$ 和 $M$ 的互协方差图为

$$
r(\tau) = E[x_t M_{t-\tau}].
$$

同样，直接计算可得

$$
r(0) = \phi(A + \lambda)\sigma_\varepsilon^2 + \phi B \sigma_\eta^2
       - \phi(A + B + \lambda)\sigma_{\varepsilon\eta},
$$

$$
r(1) = -\phi \lambda A \sigma_\varepsilon^2 - \phi \lambda B \sigma_\eta^2
       + \phi \lambda (A + B)\sigma_{\varepsilon\eta},
$$

$$
r(-1) = -\phi(\sigma_\varepsilon^2 - \sigma_{\varepsilon\eta}),
$$

$$
r(\tau) = 0, \qquad |\tau| > 1.
$$

```{code-cell} ipython3
def structural_to_ma1(α, λ, σ_η2=1.0, σ_ε2=0.5, σ_εη=0.0):
    """Return c(0), c(1), r(-1), r(0), and r(1) for the MA(1) reduced form."""
    denom = λ + α * (1.0 - λ)
    if np.isclose(denom, 0.0):
        raise ValueError("λ + α(1 - λ) must be nonzero.")

    φ = 1.0 / denom
    A = φ * (1.0 - λ) + 1.0
    B = φ * (1.0 - λ)

    c0 = (A**2 + 1.0) * σ_ε2 + B**2 * σ_η2 - 2.0 * A * B * σ_εη
    c1 = -A * σ_ε2

    r_m1 = -φ * (σ_ε2 - σ_εη)
    r0 = φ * (A + λ) * σ_ε2 + φ * B * σ_η2 - φ * (A + B + λ) * σ_εη
    r1 = -φ * λ * A * σ_ε2 - φ * λ * B * σ_η2 + φ * λ * (A + B) * σ_εη

    return c0, c1, r_m1, r0, r1
```

## 通过维纳-科尔莫哥洛夫公式进行信息投影

现在我们使用维纳-科尔莫哥洛夫公式来计算一个过程对另一个过程当前值和过去值的总体回归。

给定联合协方差平稳的过程 $\{x_t\}$ 和 $\{M_t\}$，$x_t$ 对 $\{M_t, M_{t-1}, M_{t-2}, \ldots\}$ 的单边投影是使均方预测误差 $E[(x_t - \hat{x}_t)^2]$ 最小化的线性组合

$$
\hat{x}_t = \Theta(L) M_t = \sum_{j=0}^{\infty} \theta_j M_{t-j}
$$

序列 $\{\theta_j\}$，等价地其生成函数 $\Theta(z) = \sum_{j=0}^{\infty} \theta_j z^j$，即为该总体回归的滞后生成函数。

该滤波器满足维纳-霍普夫方程：

$$
\sum_{k=0}^{\infty} \theta_k c(j-k) = r(j), \qquad j = 0, 1, 2, \ldots
$$

$M$ 的协方差生成函数为

$$
c(z) = \sum_{\tau=-1}^{1} c(\tau) z^\tau
$$

互协方差生成函数为

$$
r(z) = \sum_{\tau=-1}^{1} r(\tau) z^\tau.
$$

由于 $M_t$ 是一个 MA(1) 过程，我们可以分解

$$
c(z) = c(1)z^{-1} + c(0) + c(1)z = (b_0 + b_1 z)(b_0 + b_1 z^{-1})
$$

或者等价地，

$$
c(z) = b_0^2(1 + bz)(1 + bz^{-1}), \qquad b = \frac{b_1}{b_0}.
$$

在基本分解下，$|b| < 1$。

匹配系数可得 $b_0 b_1 = c(1)$ 和 $b_0^2 + b_1^2 = c(0)$，因此 $b$ 满足

$$
b + \frac{1}{b} = \frac{c(0)}{c(1)}.
$$

```{code-cell} ipython3
def spectral_factor(c0, c1):
    """Return the fundamental spectral factor of an MA(1) spectrum."""
    if c0 <= 0:
        raise ValueError("c(0) must be positive.")

    if abs(c1) < 1e-14:
        return np.sqrt(c0), 0.0

    ratio = c0 / c1
    disc = ratio**2 - 4.0
    if disc < 0:
        raise ValueError("Spectral density not non-negative definite.")

    roots = [(ratio + np.sqrt(disc)) / 2.0, (ratio - np.sqrt(disc)) / 2.0]
    b = min(roots, key=abs)
    b0_sq = c1 / b

    return np.sqrt(abs(b0_sq)), b
```

维纳-科尔莫哥洛夫公式随后给出

$$
\Theta(z) = \frac{1}{b_0^2(1+bz)} \left[\frac{r(-1)z^{-1} + r(0) + r(1)z}{1 + bz^{-1}}\right]_+
$$

其中 $[\cdot]_+$ 表示*忽略所有 $z$ 的负次幂项*。

由于 $|b| < 1$，我们可以展开

$$
\frac{1}{1 + b z^{-1}} = \sum_{j=0}^{\infty} (-b)^j z^{-j}
$$

并忽略所有 $z$ 的负次幂项。

因此 $r(-1)z^{-1}$ 这一项会消失，剩下

$$
\left[ \frac{r(-1)z^{-1} + r(0) + r(1)z}{1+bz^{-1}} \right]_+ = (r(0) - r(1)b) + r(1)z
$$

因此，

$$
\Theta(z) = \frac{(r(0) - r(1)b) + r(1)z}{b_0^2(1 + bz)}
$$ (eq:theta_formula)

这就是 $x_t$ 对 $M_t$ 当前值和过去值的总体回归。

```{code-cell} ipython3
def wiener_kolmogorov_projection(c0, c1, r0, r1):
    """Return the projection filter coefficients."""
    b0, b = spectral_factor(c0, c1)
    b0_sq = b0**2

    A = r0 - r1 * b
    B = r1

    return A, B, b0, b
```

我们在两方面使用该投影：

1. 计算 $x_t$ 对 $M_t$ 当前值和过去值的无约束总体回归，然后将其转换为 $M_t - x_t$ 的相应回归。
2. 研究 {eq}`eq:jacobs_constrained` 中的约束回归，该回归最小化一个加权近似准则。

货币供给的非平稳性——其频谱在 $\omega = 0$ 处无界——意味着该近似准则由零频率附近的行为所主导。

这使得雅各布斯估计的稳定性参数 $\hat{\delta}$ 在总体意义上收敛于 1。

为了研究雅各布斯的回归，我们需要 $M_t - x_t$ 对 $M_t$ 当前值和过去值的投影。

相应的滞后生成函数为：

$$
H(z) = 1 - \Theta(z)
$$

这可以简化为

$$
H(z) = \frac{h_0 + h_1 z}{1 - h_2 z}
$$ (eq:H_formula)

系数为：

$$
h_0 = 1 - \frac{A}{b_0^2}, \qquad
h_1 = b - \frac{B}{b_0^2}, \qquad
h_2 = -b.
$$

```{code-cell} ipython3
def compute_h_coefficients(c0, c1, r0, r1):
    """Return the coefficients in the filter H(z)."""
    A, B, b0, b = wiener_kolmogorov_projection(c0, c1, r0, r1)
    b0_sq = b0**2

    h0 = (b0_sq - A) / b0_sq
    h1 = (b0_sq * b - B) / b0_sq
    h2 = -b

    return h0, h1, h2
```

## 雅各布斯的约束参数化与近似准则

雅各布斯估计了总体回归的约束版本：

$$
m_t - p_t = \frac{y_0}{1 - y_1 L}(1-L)m_t + \text{residual} .
$$ (eq:jacobs_constrained)

他将 $y_0 = \alpha (1 - \lambda) / [1 + \alpha (1 - \lambda)]$ 和 $y_1 = \delta$ 作了相应解释。

当理性预期模型正确时，无约束的总体回归具有 {eq}`eq:H_formula` 的形式，因此雅各布斯的参数化是一个具有约束力的限制。

设 $S_m(\omega)$ 表示 $m_t$ 的谱密度。

由于 $m_t$ 是积分（单位根）过程，$S_m(\omega)$ 在 $\omega = 0$ 处无界。

因此，近似准则由 $\omega = 0$ 处的行为主导。

注意最小二乘估计量使准则在 $\omega = 0$ 附近*发散的速率*最小化，这给出

$$
y_1 = 1, \qquad y_0 = \frac{h_0 + h_1}{1 - h_2}
$$ (eq:jacobs_result)

因此，雅各布斯方法估计的稳定性参数对所有可允许的 $\alpha$、$\lambda$ 及冲击矩值，在总体上都收敛到 1。

这为雅各布斯在六次恶性通货膨胀中有五次得到 $\hat{\delta} \approx 1$ 的实证发现提供了完整的解释。

```{code-cell} ipython3
def jacobs_population_params(α, λ, σ_η2=1.0, σ_ε2=0.5, σ_εη=0.0):
    """Return Jacobs' population coefficients and the unrestricted filter."""
    c0, c1, _, r0, r1 = structural_to_ma1(α, λ, σ_η2, σ_ε2, σ_εη)
    h0, h1, h2 = compute_h_coefficients(c0, c1, r0, r1)
    y1 = 1.0
    y0 = (h0 + h1) / (1.0 - h2)

    return y0, y1, h0, h1, h2
```

我们遍历一组可允许的结构参数网格，确认每种情况下 $y_1 = 1$。

除非另有说明，下面的计算中我们设 $\sigma_\eta^2 = 1$，$\sigma_\varepsilon^2 = 0.5$，$\sigma_{\varepsilon\eta} = 0$。

```{code-cell} ipython3
α_vals = np.linspace(-0.9, -0.05, 18)
λ_vals = np.linspace(0.2, 0.9, 15)

y1_vals = []
for λ in λ_vals:
    for α in α_vals:
        try:
            _, y1, _, _, _ = jacobs_population_params(α, λ)
        except ValueError:
            continue
        y1_vals.append(y1)

print(f"Parameter combinations tested: {len(y1_vals)}")
print(f"Range of y1 across all combinations: "
      f"[{min(y1_vals):.8f}, {max(y1_vals):.8f}]")
print(f"Max deviation from 1: {max(abs(v - 1) for v in y1_vals):.2e}")
```

真实回归 $H(z) = (h_0 + h_1 z) / (1 - h_2 z)$ 有三个自由参数。

下图展示了在固定 $\lambda$ 的情况下，$h_0$、$h_1$ 和 $h_2$ 如何随 $\alpha$ 变化。

这里我们仅关注 $\lambda + \alpha(1-\lambda) > 0$ 的分支，以确保 $\phi$ 有良好定义。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Regression coefficients
    name: fig-regression-coefficients
---
α_grid = np.linspace(-0.95, -0.05, 200)
λ = 0.5

h0_vals, h1_vals, h2_vals = [], [], []
for α in α_grid:
    c0, c1, _, r0, r1 = structural_to_ma1(α, λ)
    h0, h1, h2 = compute_h_coefficients(c0, c1, r0, r1)
    h0_vals.append(h0)
    h1_vals.append(h1)
    h2_vals.append(h2)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
labels = [r'$h_0$', r'$h_1$', r'$h_2$  (= $-b$)']
data = [h0_vals, h1_vals, h2_vals]
for ax, values, label in zip(axes, data, labels):
    ax.plot(α_grid, values, lw=2)
    ax.axhline(0, color='k', lw=0.7, ls='--')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(label)
    ax.set_xlim(α_grid[0], α_grid[-1])

plt.tight_layout()
plt.show()
```

$y_1 \to 1$ 这一结果的根源在于 $S_m(\omega)$ 的形状。

当 $\omega \to 0$ 时，由于 $m_t$ 是单位根过程，其水平的谱密度发散。

因此，该近似准则对 $\omega = 0$ 处的拟合极为敏感。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Spectrum of log money supply
    name: fig-spectral-density-money
---
def spectral_density_M(c0, c1, ω):
    """Return the spectrum of M_t at frequency ω."""
    return c1 * np.exp(1j * ω) + c0 + c1 * np.exp(-1j * ω)

def spectral_density_m(c0, c1, ω, eps=0.0):
    """Return the spectrum of m_t."""
    denom = np.abs(1.0 - np.exp(-1j * (ω + eps)))**4

    return np.real(spectral_density_M(c0, c1, ω + eps)) / denom

α, λ = -0.5, 0.5
c0, c1, _, r0, r1 = structural_to_ma1(α, λ)

ω_grid = np.linspace(0.01, np.pi, 500)
S_m = [spectral_density_m(c0, c1, ω) for ω in ω_grid]

fig, ax = plt.subplots()
ax.semilogy(ω_grid, S_m, lw=2)
ax.set_xlabel(r'frequency $\omega$')
ax.set_ylabel(r'$S_m(\omega)$ (log scale)')
ax.axvline(0, color='r', ls='--', lw=0.8, label=r'$\omega=0$ (singularity)')
ax.legend()
plt.tight_layout()
plt.show()
```

雅各布斯想要估计的结构稳定性参数为

$$
\delta_{\text{true}} = \frac{\lambda + \alpha(1-\lambda)}{1 + \alpha(1-\lambda)}.
$$

下图将真实的 $\delta$ 与雅各布斯的总体值 $y_1 = 1$ 进行对比。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: True and Jacobs' stability parameters
    name: fig-delta-true-vs-jacobs
---
λ_vals = [0.3, 0.5, 0.7]

fig, ax = plt.subplots()
for λ in λ_vals:
    α_grid = np.linspace(-λ / (1.0 - λ) + 0.02, -0.01, 500)
    δ_true = (λ + α_grid * (1.0 - λ)) / (1.0 + α_grid * (1.0 - λ))
    ax.plot(α_grid, δ_true, lw=2, label=rf'$\lambda={λ}$')

ax.axhline(1.0, color='k', lw=1.5, ls='--',
           label=r"Jacobs' population $y_1=1$")
ax.axhline(0.0, color='gray', lw=0.5, ls=':')
ax.set_xlabel(r'$\alpha$ (demand semi-elasticity)')
ax.set_ylabel(r'stability parameter $\delta$')
ax.set_ylim(-0.5, 1.5)
ax.legend()
plt.tight_layout()
plt.show()
```

$y_1 = 1$ 处的虚线在所示范围内始终高于 $\delta$ 的真实值。

随着 $\alpha$ 从右侧趋近边界 $\lambda + \alpha(1-\lambda) = 0$，差距会越来越大。

## 雅各布斯的恶性通货膨胀估计结果

下表复现了 {cite:t}`jacobs1975difficulty` 中的估计结果，转引自 {cite:t}`sargent1976econometric`。

| 国家      | $k$（雅各布斯） | $\hat{\delta}$ |
|-----------|:-----------:|:-------------------:|
| 奥地利    | 0.143       | 0.87                |
| 德国      | -0.131      | 1.14                |
| 希腊      | -0.262      | 1.30                |
| 匈牙利    | -0.199      | 1.22                |
| 波兰      | 0.139       | 0.87                |
| 俄罗斯    | 0.857       | 0.43                |

六个估计结果中有五个聚集在 1 附近。

俄罗斯是例外。

理论预测所有国家均应有 $\hat{\delta} \to 1$，这与六个国家中的五个相吻合。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Jacobs estimates
    name: fig-jacobs-estimates
---
countries = ['Austria', 'Germany', 'Greece', 'Hungary', 'Poland', 'Russia']
δ_hat = [0.87, 1.14, 1.30, 1.22, 0.87, 0.43]
pop_value = [1.0] * len(countries)

x = np.arange(len(countries))
width = 0.35

fig, ax = plt.subplots()
ax.bar(x - width / 2, δ_hat, width, label=r"Jacobs' $\hat{\delta}$",
       color='steelblue', edgecolor='k')
ax.bar(x + width / 2, pop_value, width, label='Theory: $y_1 = 1$',
       color='tomato', edgecolor='k', alpha=0.7)
ax.axhline(1.0, color='k', lw=0.8, ls='--')
ax.set_xticks(x)
ax.set_xticklabels(countries)
ax.set_ylabel(r'stability parameter $\hat\delta$')
ax.legend()
plt.tight_layout()
plt.show()
```

## 信息投影：细看一下

维纳-科尔莫哥洛夫公式最好理解为在平方可积随机变量的希尔伯特空间 $L^2$ 中的正交投影。

对于 MA($q$) 协方差结构，该公式可简化为一个简单的递归式。

对于 {eq}`eq:theta_formula` 中的滤波器，系数匹配可得如下递归：

$$
\theta_0 = \frac{A}{b_0^2}, \qquad
\theta_1 = \frac{B}{b_0^2} - b \theta_0, \qquad
\theta_j = -b \theta_{j-1} \quad \text{for } j \geq 2
$$

其中 $A = r(0) - r(1) b$ 且 $B = r(1)$。

下图展示了相应的脉冲响应。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Projection filter response
    name: fig-projection-impulse-response
---
def projection_impulse_response(c0, c1, r0, r1, n_lags=20):
    """Return the first n_lags coefficients of Θ(L)."""
    A, B, b0, b = wiener_kolmogorov_projection(c0, c1, r0, r1)
    b0_sq = b0**2

    thetas = np.zeros(n_lags)
    thetas[0] = A / b0_sq
    if n_lags > 1:
        thetas[1] = B / b0_sq - b * thetas[0]
    for j in range(2, n_lags):
        thetas[j] = -b * thetas[j-1]
    return thetas


α, λ = -0.5, 0.5
c0, c1, _, r0, r1 = structural_to_ma1(α, λ)
thetas = projection_impulse_response(c0, c1, r0, r1, n_lags=15)

fig, ax = plt.subplots()
ax.stem(range(len(thetas)), thetas, basefmt='k-')
ax.set_xlabel('lag $j$')
ax.set_ylabel(r'$\theta_j$')
ax.axhline(0, color='k', lw=0.5)
plt.tight_layout()
plt.show()
```

由于 $|b| < 1$，脉冲响应呈几何衰减。

在预测通货膨胀的加速度时，该投影对滞后的货币增长率赋予了指数递减的权重。

## 近似准则详解

当雅各布斯用普通最小二乘法估计 {eq}`eq:jacobs_constrained` 时，最小二乘法最小化

$$
\int_{-\pi}^{\pi} \left| \frac{y_0 (1 - e^{-i \omega})}{1 - y_1 e^{-i \omega}}
  - \frac{h_0 + h_1 e^{-i \omega}}{1 - h_2 e^{-i \omega}} \right|^2 S_m(\omega)\, d\omega
$$ (eq:approx_criterion)

由于当 $\omega \to 0$ 时 $S_m(\omega) = c(e^{-i\omega}) / |1 - e^{-i \omega}|^4 \to \infty$，该准则由 $\omega = 0$ 附近的行为主导。

将被积函数中的两个频率响应函数写为

$$
H_J(e^{-i\omega}) = \frac{y_0 (1 - e^{-i\omega})}{1 - y_1 e^{-i\omega}}, \qquad
H(e^{-i\omega}) = \frac{h_0 + h_1 e^{-i\omega}}{1 - h_2 e^{-i\omega}}.
$$

下图左侧面板绘制了几个候选 $y_1$ 值下未加权的平方误差 $|H_J - H|^2$。

只有 $y_1 = 1$ 才能使误差在 $\omega = 0$ 处消失，从而部分抵消 $S_m(\omega)$ 的 $|1 - e^{-i\omega}|^{-4}$ 发散性。

右侧面板展示了完整的被积函数（误差乘以 $S_m$）：所有曲线均发散，但 $y_1 = 1$ 以 $\omega^{-2}$ 的速率发散，而其他所有情形均以更快的 $\omega^{-4}$ 速率发散。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Approximation criterion
    name: fig-approximation-criterion
---
α, λ = -0.5, 0.5
c0, c1, _, r0, r1 = structural_to_ma1(α, λ)
h0, h1, h2 = compute_h_coefficients(c0, c1, r0, r1)

ω_grid = np.linspace(1e-3, np.pi, 2000)

def filter_error(y1, ω, h0, h1, h2):
    """Return the squared filter approximation error at frequency ω."""
    z = np.exp(-1j * ω)
    y0 = (h0 + h1) / (1.0 - h2)
    H_J = y0 * (1 - z) / (1 - y1 * z)
    H = (h0 + h1 * z) / (1 - h2 * z)
    return np.abs(H_J - H)**2

y1_candidates = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Store data for the inset
err_data = {}
for y1_value in y1_candidates:
    err = [filter_error(y1_value, ω, h0, h1, h2) for ω in ω_grid]
    wt = [spectral_density_m(c0, c1, ω) for ω in ω_grid]
    integrand = [e * w for e, w in zip(err, wt)]
    err_data[y1_value] = err
    axes[0].semilogy(ω_grid, err, lw=2, label=rf'$y_1 = {y1_value}$')
    axes[1].semilogy(ω_grid, integrand, lw=2, label=rf'$y_1 = {y1_value}$')

axes[0].set_xlabel(r'frequency $\omega$')
axes[0].set_ylabel(r'$|H_J - H|^2$')
axes[0].legend(ncol=2, fontsize=8)
axes[0].set_xlim(0, np.pi)

# Inset: zoom near ω = 0 (right-bottom, slightly outside)
ax_inset = axes[0].inset_axes([0.55, -0.05, 0.50, 0.50])
ω_zoom = ω_grid[ω_grid < 0.15]
for y1_value in y1_candidates:
    err_zoom = err_data[y1_value][:len(ω_zoom)]
    ax_inset.semilogy(ω_zoom, err_zoom, lw=2)
ax_inset.set_xlim(0, 0.15)
ax_inset.tick_params(labelsize=7)
axes[0].indicate_inset_zoom(ax_inset, edgecolor='black')

axes[1].set_xlabel(r'frequency $\omega$')
axes[1].set_ylabel(r'integrand (error $\times\, S_m$)')
axes[1].legend(ncol=2, fontsize=8)
axes[1].set_xlim(0, np.pi)

plt.tight_layout()
plt.show()
```

只有 $y_1 = 1$ 才能使 $|H_J - H|^2$ 在 $\omega = 0$ 处消失（左侧面板），这部分抵消了 $S_m(\omega)$ 的发散性，并产生了发散速度最慢的被积函数（右侧面板）。

## 小结

主要结果如下：

- 当凯根估计量的正交性条件成立时，它是一致的；一个充分条件是价格外生性。
- 当货币相对于组合平衡扰动是外生的时，雅各布斯的反转回归是适当的回归方程。
- 一般而言，当外生性不成立时，凯根方程和雅各布斯方程中最多只有一个（通常一个也没有）能被最小二乘法一致地估计。
- 凯根模型的理性预期版本意味着货币不是外生的 {cite}`sargent1973rational,Sargent77hyper`。
- 通过维纳-科尔莫哥洛夫公式进行的信息投影，给出了在模型误设情况下普通最小二乘法所收敛到的总体回归。
- 在理性预期模型下，雅各布斯的稳定性参数的总体值为 1，因为近似准则由 $\omega = 0$ 处的行为所主导。
- 这一预测与雅各布斯在六次恶性通货膨胀中有五次发现 $\hat{\delta} \approx 1$ 的实证结果相符。

## 练习

```{exercise-start}
:label: sj76_ex1
```

使用 `structural_to_ma1`，计算当 $\alpha = -0.5$、$\lambda = 0.7$、$\sigma_\eta^2 = 1$、$\sigma_\varepsilon^2 = 0.5$、$\sigma_{\varepsilon\eta} = 0$ 时的协方差图 $c(\tau)$ 和互协方差图 $r(\tau)$。

通过数值方法验证 $C(e^{-i \omega}) = c(-1) e^{i \omega} + c(0) + c(1) e^{-i \omega}$ 对所有 $\omega$ 均非负。

```{exercise-end}
```

```{solution-start} sj76_ex1
:class: dropdown
```

```{code-cell} ipython3
α, λ = -0.5, 0.7

c0, c1, r_m1, r0, r1 = structural_to_ma1(α, λ, σ_η2=1.0, σ_ε2=0.5, σ_εη=0.0)
print(f"c(0) = {c0:.4f},  c(1) = {c1:.4f}")
print(f"r(-1) = {r_m1:.4f},  r(0) = {r0:.4f},  r(1) = {r1:.4f}")

ω_check = np.linspace(0, np.pi, 1000)
Cw = c1 * np.exp(1j * ω_check) + c0 + c1 * np.exp(-1j * ω_check)
print(f"\nMin spectral density C(e^{{-iw}}): {np.min(np.real(Cw)):.6f}")
print("Non-negative:", np.all(np.real(Cw) >= -1e-10))
```

```{solution-end}
```

````{exercise-start}
:label: sj76_ex2
````

修改 `jacobs_population_params` 函数，使其同时返回*真实的*
结构稳定性参数 $\delta = (\lambda + \alpha(1-\lambda))/(1+\alpha(1-\lambda))$，
并针对 $\lambda \in \{0.3, 0.5, 0.7\}$ 这三个取值，绘制偏差
$y_1 - \delta_{\text{true}}$ 关于 $\alpha$ 的函数图像。

评述该偏差是如何依赖于 $\alpha$ 的。

````{exercise-end}
````

```{solution-start} sj76_ex2
:class: dropdown
```

以下是一种解法。

```{code-cell} ipython3
def jacobs_population_params_ex2(α, λ, σ_η2=1.0, σ_ε2=0.5, σ_εη=0.0):
    """Return Jacobs' coefficients and the true value of δ."""
    c0, c1, _, r0, r1 = structural_to_ma1(α, λ, σ_η2, σ_ε2, σ_εη)
    h0, h1, h2 = compute_h_coefficients(c0, c1, r0, r1)
    y1 = 1.0
    y0 = (h0 + h1) / (1.0 - h2)
    δ_true = (λ + α * (1.0 - λ)) / (1.0 + α * (1.0 - λ))

    return y0, y1, h0, h1, h2, δ_true
```

下图展示了雅各布斯总体稳定性参数 $y_1$ 相对于真实值 $\delta_{\text{true}}$ 的偏差。

```{code-cell} ipython3
λ_vals = [0.3, 0.5, 0.7]

fig, ax = plt.subplots()
for λ in λ_vals:
    α_grid = np.linspace(-λ / (1.0 - λ) + 0.02, -0.01, 500)
    bias = []
    for α in α_grid:
        _, y1, _, _, _, δ_true = jacobs_population_params_ex2(α, λ)
        bias.append(y1 - δ_true)
    ax.plot(α_grid, bias, lw=2, label=rf'$\lambda={λ}$')

ax.axhline(0, color='k', lw=0.5, ls='--')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'bias $y_1 - \delta_{\mathrm{true}}$')
ax.legend()
plt.tight_layout()
plt.show()
```

在所示范围内，偏差 $y_1 - \delta_{\text{true}} = 1 - \delta_{\text{true}}$ 为正。

随着 $\alpha$ 从右侧趋近边界 $\lambda + \alpha(1-\lambda) = 0$，这一偏差会变得更大，因为此时 $\delta_{\text{true}}$ 会进一步跌破 1。

```{solution-end}
```

````{exercise-start}
:label: sj76_ex3
````

对于德国的恶性通货膨胀，雅各布斯发现 $\hat{\delta} \approx 1.14$。

固定 $\lambda = 0.5$，$\sigma_\eta^2 = 1$，并保持在 $\lambda + \alpha(1-\lambda) > 0$ 的分支上。

在可允许的 $\alpha$、$\sigma_\varepsilon^2$ 和 $\sigma_{\varepsilon\eta}$ 取值范围内进行搜索，使 $y_0$ 尽可能接近 $-0.13 / (1 + 0.13)$。

这对 $\sigma_{\varepsilon\eta}$ 的符号以及 $\alpha$ 的大小有何启示？

````{exercise-end}
````

```{solution-start} sj76_ex3
:class: dropdown
```

```{code-cell} ipython3
y0_target = -0.13 / (1 + 0.13)
print(f"Target y0: {y0_target:.4f}")

λ = 0.5
σ_η2 = 1.0

best = None

for α in np.linspace(-0.95, -0.01, 80):
    for σ_ε2 in np.linspace(0.05, 1.0, 80):
        σ_εη_vals = np.linspace(-np.sqrt(σ_η2 * σ_ε2), np.sqrt(σ_η2 * σ_ε2), 81)
        for σ_εη in σ_εη_vals:
            try:
                y0, y1, h0, h1, h2 = jacobs_population_params(
                    α, λ, σ_η2=σ_η2, σ_ε2=σ_ε2, σ_εη=σ_εη
                )
            except ValueError:
                continue

            err = abs(y0 - y0_target)
            candidate = (err, α, σ_ε2, σ_εη, y0, y1)
            if best is None or candidate[0] < best[0]:
                best = candidate

err, α_best, σ_ε2_best, σ_εη_best, y0_best, y1_best = best
δ_true = (λ + α_best * (1.0 - λ)) / (1.0 + α_best * (1.0 - λ))

print(f"α = {α_best:.4f}")
print(f"σ_ε^2 = {σ_ε2_best:.4f}")
print(f"σ_εη = {σ_εη_best:.4f}")
print(f"y0 = {y0_best:.4f} (target: {y0_target:.4f})")
print(f"y1 = {y1_best:.4f}")
print(f"True δ = {δ_true:.4f}")
print(f"Absolute error = {err:.2e}")
```

一种可允许的拟合使用了正的 $\sigma_{\varepsilon\eta}$ 值。

这也表明，$\alpha$ 的取值相对较小且为负值，而不是绝对值很大的负值。

```{solution-end}
```

````{exercise-start}
:label: sj76_ex4
````

从第一性原理出发推导近似准则 {eq}`eq:approx_criterion`。

从时域的普通最小二乘法目标函数出发：雅各布斯的回归 {eq}`eq:jacobs_constrained` 选择 $(y_0, y_1)$ 以最小化总体均方误差

$$
E\left[\left(m_t - p_t - \frac{y_0(1-L)}{1 - y_1 L} m_t\right)^2\right].
$$

遵循以下步骤：

1. 定义残差 $e_t = (m_t - p_t) - \frac{y_0(1-L)}{1 - y_1 L} m_t$；根据总体投影 {eq}`eq:H_formula`，真实回归满足 $m_t - p_t = H(L) m_t$，因此将残差改写为 $m_t$ 的一个滤波后的版本。

2. 利用帕塞瓦尔定理将 $E[e_t^2]$ 表达为频域积分：

$$
E[e_t^2] = \frac{1}{2\pi} \int_{-\pi}^{\pi} S_e(\omega)\, d\omega
$$

其中 $S_e(\omega)$ 是 $e_t$ 的谱密度。

3. 将谱密度 $S_e(\omega)$ 用传递函数 $H(e^{-i\omega})$、$H_J(e^{-i\omega})$ 以及 $m_t$ 的谱密度 $S_m(\omega)$ 表示出来。

4. 证明最终结果即为方程 {eq}`eq:approx_criterion`。

````{exercise-end}
````

```{solution-start} sj76_ex4
:class: dropdown
```

**第一步。** 真实的总体回归为 $m_t - p_t = H(L) m_t$，因此残差为

$$
e_t = H(L) m_t - \frac{y_0(1 - L)}{1 - y_1 L} m_t = \left[ H(L) - H_J(L) \right] m_t
$$

其中 $H_J(L) = \frac{y_0(1-L)}{1 - y_1 L}$ 是雅各布斯的约束滤波器。

**第二步。** 由于 $e_t$ 是一个协方差平稳的线性过程，帕塞瓦尔定理给出

$$
E[e_t^2] = \frac{1}{2\pi} \int_{-\pi}^{\pi} S_e(\omega)\, d\omega.
$$

**第三步。** 由于 $e_t = [H(L) - H_J(L)] m_t$，$e_t$ 的谱密度等于组合传递函数模的平方乘以 $m_t$ 的谱密度：

$$
S_e(\omega) = \left| H(e^{-i\omega}) - H_J(e^{-i\omega}) \right|^2 S_m(\omega).
$$

**第四步。** 代入帕塞瓦尔积分，

$$
E[e_t^2] = \frac{1}{2\pi} \int_{-\pi}^{\pi}
  \left| H(e^{-i\omega}) - H_J(e^{-i\omega}) \right|^2 S_m(\omega)\, d\omega.
$$

将 $H(e^{-i\omega})$ 和 $H_J(e^{-i\omega})$ 替换为其定义表达式，可得

$$
E[e_t^2] = \frac{1}{2\pi} \int_{-\pi}^{\pi}
  \left| \frac{h_0 + h_1 e^{-i\omega}}{1 - h_2 e^{-i\omega}}
       - \frac{y_0(1 - e^{-i\omega})}{1 - y_1 e^{-i\omega}} \right|^2
  S_m(\omega)\, d\omega
$$

这（除去常数因子 $\frac{1}{2\pi}$）即为方程 {eq}`eq:approx_criterion`。

由于普通最小二乘法最小化 $E[e_t^2]$，使其最小化的 $(y_0, y_1)$ 也会使 {eq}`eq:approx_criterion` 中的积分最小化。$\blacksquare$

```{solution-end}
```