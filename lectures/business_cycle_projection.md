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
  title: 测量误差与一个设定错误的商业周期模型
  headings:
    Overview: 概述
    Hansen and Sargent's model: 汉森和萨金特的模型
    Hansen and Sargent's model::Planning problem: 规划问题
    Hansen and Sargent's model::Linear-quadratic approximation: 线性二次近似
    Hansen and Sargent's model::One shock and many series: 单一冲击与多个序列
    Measurement errors: 测量误差
    Measurement errors::Hansen and Sargent's specification: 汉森和萨金特的设定
    Measurement errors::Divergence between models with one shock: 具有单一冲击的模型之间的散度
    Misspecified adjustment costs: 设定错误的调整成本
    Misspecified adjustment costs::Projections: 投影
    Misspecified adjustment costs::Serially correlated errors: 序列相关的误差
    Means and spectral densities: 均值与谱密度
    Means and spectral densities::What each part identifies: 每一部分各自能识别出什么
    Means and spectral densities::Projections with and without means: 有均值和无均值的投影
    Means and spectral densities::Precision: 精度
    Vector autoregressions: 向量自回归
    Vector autoregressions::Projection onto autoregressions: 对自回归模型的投影
    Vector autoregressions::Responses to output innovations: 对产出创新的响应
    Vector autoregressions::An apparent accelerator: 一个表面上的加速数现象
    Filtered data: 经过过滤的数据
    Concluding remarks: 总结性评论
    Exercises: 练习
---

(business_cycle_projection)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 测量误差与一个设定错误的商业周期模型

```{contents} Contents
:depth: 2
```

除了 Anaconda 中已有的库之外，本讲座还需要以下库：

```{code-cell} ipython3
:tags: [hide-output]

!pip install --upgrade quantecon
```

## 概述

{cite:t}`HansenSargent1988` 构建了一个关于正常工时和加班工时的均衡模型，其中一个技术冲击驱动了所有变量。

他们把模型参数设定为"有根据的'猜测'"，并描述了他们计划如何估计这些参数：

> 以后，我们计划通过设定一个度量标准（例如由似然函数导出的度量标准），并通过寻找使该度量标准达到最小的参数值来进行估计，从而更严格地进行这种调整。

有了由似然函数导出的度量标准，在大样本中的最小化解即为一个信息投影。

本讲座计算这样的投影。

我们把汉森和萨金特（Hansen and Sargent）带有测量误差的模型视为生成数据的过程，因此我们知道真实情况。

我们用该模型的总体均值和谱密度进行计算，因此不存在抽样误差，然后将其投影到各种错误设定了调整正常工时就业成本的模型版本上。

我们发现以下结果。

* 一个只有一个冲击、且若干序列被精确测量的模型，会将这些序列之间的精确线性关系赋予概率一。几乎任何其他过程与它的KL散度都是无穷大的。
* 测量误差使散度变为有限。随着测量误差方差的缩小，散度与其成反比地增大，其系数与真实响应对模型响应做加权最小二乘回归后各频率上残差平方的平均值成正比。
* 省略调整成本的投影会把设定错误归咎于测量误差。它把正常工时就业误差的方差放大了近八倍，并把技术冲击的标准差减小了三分之一以上。
* 序列的均值对调整成本保持沉默。谱密度只能识别调整成本与一个偏好参数的比率。两者结合起来才能识别调整成本本身。
* 用设定错误的投影生成的数据拟合出的向量自回归模型，使加班就业和正常工时就业以固定比例对产出做出反应，这与用真实模型生成的数据拟合出的向量自回归模型不同。
* 当一个统计机构在报告数据之前用正确的模型对其数据进行过滤时，不同经济体报告之间的散度可能远大于该机构所收集数据之间的散度。

本讲座的结构如下。

* {ref}`bcp_model` 描述了汉森和萨金特的模型及其线性二次近似。
* {ref}`bcp_errors` 描述了测量误差以及具有单一冲击的两个模型之间的散度。
* {ref}`bcp_omit` 描述了对调整成本设定错误的模型的投影。
* {ref}`bcp_means` 描述了均值和谱密度各自能识别出什么，以及 {cite:t}`Hall1996` 所做的一项比较。
* {ref}`bcp_var` 描述了对向量自回归模型的投影。
* {ref}`bcp_filtered` 描述了经统计机构过滤后的数据。

本讲座建立在 {doc}`information_projections`（该讲座定义了m-投影）和 {doc}`approximation_errors`（该讲座描述了高斯过程之间的KL散度率）的基础之上。

{doc}`capacity_overtime` 描述了 {cite:t}`Lucas1970` 关于加班的理论，汉森和萨金特将其纳入他们的模型，该讲座的 {ref}`co_hansen_sargent` 部分描述了模型稳态下的加班溢价。

{doc}`measurement_models` 描述了 {cite:t}`Sargent1989` 在一个具有单一冲击的经济体中提出的两种测量模型，而 {doc}`ramsey_projection` 将一个增长模型投影到一个描述性统计模型上。

我们使用以下的导入。

```{code-cell} ipython3
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from collections import namedtuple
from scipy.linalg import block_diag, solve_discrete_lyapunov
from scipy.optimize import minimize
from quantecon import LQ

np.set_printoptions(precision=4, suppress=True, linewidth=110)
```

(bcp_model)=
## 汉森和萨金特的模型

### 规划问题

一个家庭被赋予一单位的时间。

它可以不工作，可以上一段长度为 $h_1$ 的正常工时班次，或者在正常工时班次之后再加上一段长度为 $h_2$ 的加班班次。

设 $n_{1t}$ 为上正常工时班次的家庭比例，$n_{2t} \leq n_{1t}$ 为同时也上加班班次的家庭比例。

借助 {cite:t}`Rogerson1988` 和 {cite:t}`Hansen1985` 所提出的就业彩票机制，规划者最大化

$$
E_0 \sum_{t=0}^\infty \beta^t \left[ \log c_t - a_1 (n_{1t} - n_{2t}) - a_2 n_{2t} \right] ,
\quad
a_1 = -A \log(1 - h_1) , \quad a_2 = -A \log(1 - h_1 - h_2) ,
$$ (bcp_preferences)

约束条件为

$$
\begin{aligned}
c_t + x_t &= y_t = z_t k_t^\theta \left\{ h_1 \left[ n_{1t} - \tfrac{d}{2} (n_{1t} - n_{1,t-1})^2 \right]^{1 - \theta} + h_2 n_{2t}^{1 - \theta} \right\} , \\
k_{t+1} &= (1 - \delta) k_t + x_t , \\
z_{t+1} &= 1 - \rho + \rho z_t + \sigma \varepsilon_{t+1} ,
\end{aligned}
$$ (bcp_technology)

以及 $n_{2t} \leq n_{1t} \leq 1$。

这里 $c_t$ 是消费，$x_t$ 是投资，$k_t$ 是资本，$y_t$ 是产出，$z_t$ 是技术状态。

参数 $A > 0$ 是闲暇对数的权重，$\beta$ 是贴现因子，$\theta$ 是资本的指数，$\delta$ 是折旧率，$\rho$ 和 $\sigma$ 分别决定技术的持续性和波动性。

技术冲击 $\varepsilon_{t+1}$ 是独立同分布的，均值为零、方差为一。

汉森和萨金特假设冲击服从对数正态分布；我们假设冲击服从正态分布，因为我们使用的是高斯过程之间的散度率。

在我们所研究的稳态附近，关于 $n_{1t}$ 和 $n_{2t}$ 的约束条件都不是约束性的（不会取等）。

参数 $d \geq 0$ 决定调整正常工时就业的成本。

加班工人本已上过正常工时的班，因此规划者可以无需支付该成本而调整加班工时。

当 $d = 0$ 时，关于 $n_{1t}$ 和 $n_{2t}$ 的一阶条件意味着

$$
\frac{n_{2t}}{n_{1t}} = r \equiv \left( \frac{h_2 a_1}{h_1 (a_2 - a_1)} \right)^{1/\theta} ,
$$ (bcp_ratio)

这是一个常数。

汉森和萨金特设定 $d > 0$，因为在美国的数据中，加班就业的波动比正常工时就业更大，而且对产出的创新反应更快。

他们选择 $d = 15$，"以使模型模仿"某向量自回归的脉冲响应函数的"某些特征"。

在该取值下，加班工时的响应比正常工时更快，但汉森和萨金特报告说，在模型中加班就业的波动仍比数据中的波动要小。

稳态不依赖于 $d$，因为当 $n_{1t} = n_{1,t-1}$ 时，调整成本及其导数都为零。

```{code-cell} ipython3
Economy = namedtuple("Economy", "h1 h2 θ d A ρ β δ σ")

hs = Economy(h1=0.46, h2=0.13, θ=0.36, d=15.0, A=2.0,
             ρ=0.95, β=0.99, δ=0.025, σ=0.0075)

names = ["k", "n1", "n2", "y", "c", "x"]


def leisure_costs(e):
    return -e.A * np.log(1 - e.h1), -e.A * np.log(1 - e.h1 - e.h2)


def steady_state(e):
    "Steady-state values of (k, n1, n2, y, c, x)."
    a1, a2 = leisure_costs(e)
    r = (e.h2 * a1 / (e.h1 * (a2 - a1)))**(1 / e.θ)
    yk = (1 / e.β - 1 + e.δ) / e.θ                      # y / k
    B = e.h1 + e.h2 * r**(1 - e.θ)
    n1 = (1 - e.θ) * e.h1 * yk / (a1 * (yk - e.δ) * B)
    k = n1 * (B / yk)**(1 / (1 - e.θ))
    return np.array([k, n1, r * n1, yk * k, (yk - e.δ) * k, e.δ * k])


for name, value in zip(names, steady_state(hs)):
    print(f"{name:>2} = {value:.4f}")
```

$k$、$n_1$ 和 $n_2$ 的值与汉森和萨金特论文第297页上的值相符，误差在 $0.0002$ 以内。

### 线性二次近似

按照 {cite:t}`KydlandPrescott1982` 的做法，汉森和萨金特用一个线性二次问题来代替规划者的问题。

他们利用约束条件把 $c_t$ 从单期收益函数中消去，并对结果在稳态附近做了二阶泰勒展开。

状态是 $(z_t, k_t, n_{1,t-1})$，控制变量是 $(n_{1t}, n_{2t}, x_t)$，运动规律是线性的。

我们把所有变量都度量为与稳态的偏离量。

展开式中的线性项不影响决策规则，因为当我们围绕一个满足一阶条件的稳态展开时，在任何可行方案下，这些线性项的期望贴现和都是相同的。

该线性二次问题的解，以及对 $y_t$ 和 $c_t$ 的线性近似，给出如下表示

$$
\begin{aligned}
s_{t+1} &= \Phi s_t + g \sigma \varepsilon_{t+1} , \qquad g = (1, 0, 0)^\top , \\
Y_t &= C s_t ,
\end{aligned}
$$ (bcp_state_space)

其中 $s_t$ 是 $(z_t, k_t, n_{1,t-1})$ 偏离稳态的向量，$Y_t$ 是 $(k_t, n_{1t}, n_{2t}, y_t, c_t, x_t)$ 偏离稳态的向量。

下面的代码用符号方法计算导数，并用 {doc}`lqcontrol` 中的 `LQ` 类求解该线性二次问题。

```{code-cell} ipython3
symbols = sp.symbols("z k m n1 n2 x h1 h2 θ d a1 a2", positive=True)
z_, k_, m_, n1_, n2_, x_, h1_, h2_, θ_, d_, a1_, a2_ = symbols

y_ = z_ * k_**θ_ * (h1_ * (n1_ - d_ / 2 * (n1_ - m_)**2)**(1 - θ_)
                    + h2_ * n2_**(1 - θ_))
return_ = sp.log(y_ - x_) - a1_ * (n1_ - n2_) - a2_ * n2_
args_ = (z_, k_, m_, n1_, n2_, x_)

hess_return = sp.lambdify(symbols, sp.hessian(return_, args_))
grad_output = sp.lambdify(symbols, [sp.diff(y_, v) for v in args_])

g = np.array([1.0, 0.0, 0.0])


def solve_model(e):
    "Matrices Φ and C of the state-space representation, and the decision rule."
    k, n1, n2, y, c, x = steady_state(e)
    point = (1.0, k, n1, n1, n2, x, e.h1, e.h2, e.θ, e.d, *leisure_costs(e))
    H = np.array(hess_return(*point), dtype=float)
    Dy = np.array(grad_output(*point), dtype=float)
    a = np.diag([e.ρ, 1 - e.δ, 0.0])
    b = np.array([[0.0, 0, 0], [0, 0, 1], [1, 0, 0]])
    lq = LQ(-H[3:, 3:], -H[:3, :3], a, b, N=-H[3:, :3], beta=e.β)
    _, F, _ = lq.stationary_values()
    U = -F                                         # (n1, n2, x) = U s
    y_row = Dy[:3] + Dy[3:] @ U
    C = np.vstack([[0, 1, 0], U[0], U[1], y_row, y_row - U[2], U[2]])
    return a - b @ F, C, U


Φ0, C0, U0 = solve_model(hs)
print("decision rule for (n1, n2, x) as a function of (z, k, lagged n1):")
print(U0)
print("eigenvalues of Φ:", np.sort(np.linalg.eigvals(Φ0).real)[::-1])
```

这些系数与汉森和萨金特论文第296页上的矩阵 $-f$ 相符，精确到小数点后四位，而特征值也与他们报告的三个特征值（除了与常数项相关的那个单位特征值以外）相符。

下图展示了两种就业类型对一个标准差的技术冲击的响应，分别在有调整成本和没有调整成本的情况下。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Employment responses to a technology shock
    name: fig-bcp-irf
---
def impulse_responses(e, H):
    Φ, C, _ = solve_model(e)
    return np.array([C @ np.linalg.matrix_power(Φ, j) @ g * e.σ
                     for j in range(H)])


fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, d in zip(axes, (15.0, 0.0)):
    irf = impulse_responses(hs._replace(d=d), 40)
    ax.plot(irf[:, 1], lw=2, label="straight time $n_1$")
    ax.plot(irf[:, 2], lw=2, ls="--", label="overtime $n_2$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(f"quarters after the shock, $d = {d:.0f}$")
axes[0].set_ylabel("deviation from steady state")
axes[0].legend()
plt.tight_layout()
plt.show()
```

当 $d = 15$ 时，加班就业立即跳升，而正常工时就业在大约五个季度内持续上升。

当 $d = 0$ 时，两者都立即跳升，并且加班就业始终是正常工时就业的 $r = 0.28$ 倍。

### 单一冲击与多个序列

写出 $s_t = (I - \Phi L)^{-1} g \sigma \varepsilon_t$，并定义**响应向量**

$$
a(\omega) = C \left( I - \Phi e^{-i\omega} \right)^{-1} g .
$$ (bcp_response)

它的元素 $a_i(\omega)$ 与 {eq}`bcp_preferences` 中的常数 $a_1$ 和 $a_2$ 没有关系。

$Y_t$ 的谱密度矩阵是 $\sigma^2 a(\omega) a(\omega)^*$，其中 $*$ 表示共轭转置。

它在每个频率上都是一个秩为一的 $6 \times 6$ 矩阵。

汉森和萨金特推断，每个变量都是"其他任一变量的过去、现在和未来值的*精确*（$\bar R^2 = 1$）线性函数"，并称之为"站不住脚的"。

{eq}`ae_kl_rate_vector` 中的KL散度率包含了模型谱密度矩阵的逆和对数行列式，而这里该矩阵是奇异的。

该模型将概率一赋予了一组线性关系，因此如果数据违反了其中任何一个关系，散度就会是无穷大的，无论违反的程度多么微小。

无穷大的散度无法对参数值进行排序，而且六个序列中任取两个，其谱密度矩阵就已经是奇异的了，因此高斯最大似然法只能使用其中一个序列。

(bcp_errors)=
## 测量误差

### 汉森和萨金特的设定

汉森和萨金特假设计量经济学家观测到的是

$$
\bar Y_t = Y_t + v_t ,
\qquad
v_t = D v_{t-1} + \eta_t ,
$$ (bcp_measured)

其中 $\bar Y_t$ 表示测得的数据，$D$ 是一个对角矩阵，$\eta_t$ 是一个向量白噪声，对所有 $s$ 都与 $\varepsilon_s$ 正交，且协方差矩阵为对角矩阵。

他们把 $D$ 的第一个对角元素（对应资本）设为 $0.95$，其余设为零。

他们把六个测量误差的方差设为真实的 $k, n_1, n_2, y, c, x$ 方差的 $0.15$、$0.05$、$0.05$、$0.01$、$0.07$ 和 $0.07$ 倍。

产出是测量最准确的序列。

设 $\varsigma_i^2$ 和 $D_i$ 为测量误差 $i$ 的方差和自回归系数。

$v_t$ 的谱密度矩阵是对角矩阵 $V(\omega)$，其元素为 $\varsigma_i^2 (1 - D_i^2) / |1 - D_i e^{-i\omega}|^2$，而 $\bar Y_t$ 的谱密度矩阵是

$$
\sigma^2 a(\omega) a(\omega)^* + V(\omega) ,
$$ (bcp_index)

它是非奇异的。

正如汉森和萨金特所指出的，{eq}`bcp_index` 描述了一个类似于 {cite:t}`SargentSims1977` 的单指数模型；该经济模型限制了该指数对所有六个序列的影响。

在代码中，`v` 是方差 $\varsigma_i^2$ 构成的向量。

```{code-cell} ipython3
n_grid = 256
ω = np.pi * (np.arange(n_grid) + 0.5) / n_grid     # integrands are even in ω
lag = np.exp(-1j * ω)

error_shares = np.array([0.15, 0.05, 0.05, 0.01, 0.07, 0.07])
D_hs = np.array([0.95, 0, 0, 0, 0, 0])


def response(e):
    "The vector a(ω) at each frequency, an n_grid × 6 array."
    Φ, C, _ = solve_model(e)
    rhs = np.broadcast_to(g[:, None], (n_grid, 3, 1))
    return np.linalg.solve(np.eye(3) - lag[:, None, None] * Φ,
                           rhs)[:, :, 0] @ C.T


def error_spectrum(v, D=D_hs):
    "Diagonal of V(ω) for measurement errors with variances v."
    return v * (1 - D**2) / np.abs(1 - D * lag[:, None])**2


def index_spectrum(a, σ2, V):
    "Spectral density of a one-index model."
    G = σ2 * a[:, :, None] * a[:, None, :].conj()
    i = np.arange(a.shape[1])
    G[:, i, i] += V
    return G


def kl_rate(F, G):
    "Divergence rate of the process with spectral density F from G."
    M = np.linalg.solve(G, F)
    trace = np.trace(M, axis1=1, axis2=2).real
    return 0.5 * np.mean(trace - F.shape[1] - np.linalg.slogdet(M)[1])


def true_variances(e):
    Φ, C, _ = solve_model(e)
    return np.diag(C @ solve_discrete_lyapunov(
        Φ, e.σ**2 * np.outer(g, g)) @ C.T)


v0 = error_shares * true_variances(hs)             # error variances
a0 = response(hs)
F0 = index_spectrum(a0, hs.σ**2, error_spectrum(v0))  # the data
```

```{note}
汉森和萨金特报告了这六个测得序列一步超前预测误差的标准差，其中产出的标准差为 $0.0051$。
我们的计算在 $\sigma = 0.0075$ 下并没有重现这些数字。
在没有任何测量误差的情况下，该 $\sigma$ 值下产出一步超前预测误差的标准差为 $0.0076$，而测量误差只会把它进一步抬高。
当 $\sigma = 0.005$ 时，并且把上述份额应用到起始于稳态的150个季度模拟序列的标准差中位数的平方上，从而设定测量误差的方差，我们能将这六个数字全部逼近到十个百分点以内。
我们使用 $\sigma = 0.0075$ 和总体方差。
```

### 具有单一冲击的模型之间的散度

我们把 {doc}`approximation_errors` 中记为 $D(F \| G)$ 的散度率写作 $\operatorname{KL}(F \| G)$，因为 $D$ 在这里表示 {eq}`bcp_measured` 中的矩阵。

设数据的谱密度矩阵为 $F = \sigma_0^2 a a^* + \lambda V$，设某模型的谱密度矩阵为 $G = \sigma_1^2 b b^* + \lambda V$。

这里 $a$ 和 $b$ 分别是真实模型和近似经济模型的响应向量，标量 $\lambda > 0$ 对所有测量误差的方差做缩放，而 $V$ 在数据和模型中是相同的。

假设 $\sigma_0^2$ 和 $\sigma_1^2$ 为正，$a$ 和 $b$ 连续，且几乎在每个 $\omega$ 处 $b(\omega) \neq 0$。

定义内积 $\langle b, a \rangle = b^* V^{-1} a$ 和范数 $\|a\|^2 = \langle a, a \rangle$，两者都依赖于 $\omega$。

由谢尔曼-莫里森公式（Sherman-Morrison formula）得到

$$
G^{-1} = \frac{1}{\lambda} \left[ V^{-1} - \frac{\sigma_1^2 V^{-1} b b^* V^{-1}}{\lambda + \sigma_1^2 \|b\|^2} \right] ,
$$

由矩阵行列式引理得到

$$
\frac{\det F}{\det G} = \frac{\lambda + \sigma_0^2 \|a\|^2}{\lambda + \sigma_1^2 \|b\|^2} .
$$

当 $\lambda \to 0$ 时，行列式之比有一个有限的极限。

$G^{-1} F$ 的迹是

$$
\operatorname{tr}(G^{-1} F) = 6 - \frac{\sigma_1^2 \|b\|^2}{\lambda + \sigma_1^2 \|b\|^2}
+ \frac{\sigma_0^2}{\lambda} \left[ \|a\|^2 - \frac{\sigma_1^2 |\langle b, a \rangle|^2}{\lambda + \sigma_1^2 \|b\|^2} \right] .
$$

把散度率乘以 $\lambda$ 并令 $\lambda \to 0$，剩下

$$
\lim_{\lambda \to 0} \lambda \operatorname{KL}(F \| G)
= \frac{\sigma_0^2}{4\pi} \int_{-\pi}^{\pi} \left[ \|a(\omega)\|^2 - \frac{|\langle b(\omega), a(\omega) \rangle|^2}{\|b(\omega)\|^2} \right] d\omega .
$$ (bcp_limit)

括号中的项是从 $a(\omega)$ 到由 $b(\omega)$ 张成的直线的平方距离：

$$
\min_{\kappa \in \mathbb{C}} \; \sum_{i=1}^6 \frac{|a_i(\omega) - \kappa\, b_i(\omega)|^2}{V_i(\omega)} .
$$ (bcp_gls)

*在测量误差较小时，具有单一冲击的两个模型之间的KL散度率近似等于 $\sigma_0^2 / (2\lambda)$ 乘以各频率上，真实响应对模型响应做加权最小二乘回归后残差平方和的平均值。权重是测量误差谱密度的倒数。*

极限 {eq}`bcp_limit` 有三个含义。

* 除非几乎在每个频率上 $a(\omega)$ 都正比于 $b(\omega)$，否则散度的阶数是 $1/\lambda$。随着测量误差趋于零，它会变为无穷大。
* 模型冲击的方差 $\sigma_1^2$ 会被消去：对 $\sigma_1^2$ 的任何选择都不会改变该极限。
* 给定响应 $a$ 和 $b$，减小 $V_i$ 不能减小 {eq}`bcp_gls`。因此，对任何序列进行更精确的测量都不会降低该极限。

我们用两种设定错误的调整成本，将 {eq}`bcp_limit` 与精确散度率进行比较。

```{code-cell} ipython3
def gls_residuals(a, b, V):
    "Weighted squared residuals at each frequency, by series."
    κ = np.sum(b.conj() * a / V, axis=1) / np.sum(np.abs(b)**2 / V, axis=1)
    return np.abs(a - κ[:, None] * b)**2 / V


V0 = error_spectrum(v0)
for d in (0.0, 10.0):
    b = response(hs._replace(d=d))
    limit = 0.5 * hs.σ**2 * np.mean(gls_residuals(a0, b, V0).sum(axis=1))
    print(f"d = {d:.0f}:  limit = {limit:.4f}")
    for λ in (1, 0.1, 0.01, 0.001):
        kl = kl_rate(index_spectrum(a0, hs.σ**2, λ * V0),
                     index_spectrum(b, hs.σ**2, λ * V0))
        print(f"   λ = {λ:<6} divergence = {kl:10.4f},  λ × divergence = {λ * kl:.4f}")
```

在汉森和萨金特的测量误差方差、$\lambda = 1$ 的情形下，对于 $d = 0$，该极限与精确散度之差在百分之三以内；对于 $d = 10$，差距在百分之一以内。

下面的计算按序列分解了 $d = 0$ 情形下的该极限。

```{code-cell} ipython3
residuals = gls_residuals(a0, response(hs._replace(d=0.0)), V0)
by_series = 0.5 * hs.σ**2 * residuals.mean(axis=0)
for name, share in zip(names, by_series / by_series.sum()):
    print(f"{name:>2}: {share:.3f}")
```

两个就业序列占据了大部分的散度。

在没有调整成本时，模型使 $n_{2t}$ 与 $n_{1t}$ 成正比，而对技术冲击施加任何共同的滤波器 $\kappa(\omega)$ 都无法使两个本不成正比的响应匹配成比例关系。

下图绘出了三个 $d$ 值下 {eq}`bcp_limit` 的被积函数。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Divergence by frequency, small measurement errors
    name: fig-bcp-frequency
---
fig, ax = plt.subplots()
for d, ls in ((0.0, "-"), (5.0, "--"), (30.0, ":")):
    resid = gls_residuals(a0, response(hs._replace(d=d)), V0).sum(axis=1)
    ax.plot(ω, 0.5 * hs.σ**2 * resid, ls=ls, lw=2, label=f"$d = {d:.0f}$")
ax.set_xlim(0, np.pi)
ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
              ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax.set_xlabel(r"frequency $\omega$")
ax.set_ylabel("contribution to divergence rate")
ax.legend()
plt.tight_layout()
plt.show()
```

散度主要来自低于 $\pi/4$ 的频率，这对应于长于八个季度的周期。

所有六个序列对持续性技术冲击的响应在那里最大，因此响应误差相对于测量误差而言也较大。

(bcp_omit)=
## 设定错误的调整成本

### 投影

现在让计量经济学家去估计技术冲击的方差以及六个测量误差的方差。

对于每一个 $d$，我们计算数据在调整成本为 $d$ 的模型族上的m-投影：

$$
\min_{\sigma^2, \, \varsigma_1^2, \ldots, \varsigma_6^2} \; \operatorname{KL}\left( F_0 \,\|\, \sigma^2 b_d b_d^* + V \right) ,
$$ (bcp_projection)

其中 $F_0$ 是数据的谱密度矩阵，$V$ 依赖于方差 $\varsigma_i^2$，$b_d$ 是调整成本为 $d$ 时的响应向量，而其余经济参数以及 $D$ 都设定为它们的真实值。

根据 {doc}`approximation_errors` 所描述的 {cite:t}`HansenSargent1993` 的结果，这些最小化解就是由把 $d$ 固定在错误值上的计量经济学家所计算出的高斯最大似然估计量的概率极限。

```{code-cell} ipython3
def project(d, F=F0, free_D=False):
    "Project F onto models with adjustment cost d; return divergence, σ, v, D."
    b = response(hs._replace(d=d))

    def unpack(p):
        D = np.tanh(p[7:]) if free_D else D_hs
        return hs.σ**2 * np.exp(p[0]), v0 * np.exp(p[1:7]), D

    def objective(p):
        σ2, v, D = unpack(p)
        return kl_rate(F, index_spectrum(b, σ2, error_spectrum(v, D)))

    p0 = np.zeros(7)
    if free_D:
        p0 = np.concatenate([p0, np.arctanh([0.95] + [0.3] * 5)])
    res = minimize(objective, p0, method="BFGS", options={"gtol": 1e-7})
    σ2, v, D = unpack(res.x)
    return abs(res.fun), np.sqrt(σ2), v, D


d_grid = np.array([0.0, 2, 5, 10, 15, 20, 30, 60])
fixed = [abs(kl_rate(F0, index_spectrum(response(hs._replace(d=d)), hs.σ**2, V0)))
         for d in d_grid]
projections = [project(d) for d in d_grid]

print("                          ratios of error variances to true values")
print("  d   fixed  projected    σ      " + "     ".join(names))
for d, kl_fixed, (kl_proj, σ, v, _) in zip(d_grid, fixed, projections):
    print(f"{d:3.0f} {kl_fixed:7.3f} {kl_proj:8.3f}   {σ:.5f} "
          + " ".join(f"{ratio:6.2f}" for ratio in v / v0))
```

"fixed"这一列把所有方差都固定在真实值上；"projected"这一列报告了 {eq}`bcp_projection` 中的最小值。

当 $d = 0$ 时，调整方差可以把每季度的散度从 $4.03$ 降低到 $1.48$。

投影之所以能做到这一点，是通过把正常工时就业误差的方差放大 $7.7$ 倍、把加班就业误差的方差放大 $3.6$ 倍，以及把技术冲击的标准差从 $0.0075$ 降低到 $0.0047$。

一个省略了调整成本的计量经济学家会错误地得出结论，认为就业测量得很糟糕，而且技术冲击很小。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Projections by adjustment cost $d$
    name: fig-bcp-profile
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(d_grid, fixed, "o-", lw=2, label="variances fixed at true values")
axes[0].plot(d_grid, [p[0] for p in projections], "s--", lw=2,
             label="variances chosen by the projection")
axes[0].set_ylabel("divergence per quarter")
ratios = np.array([p[2] / v0 for p in projections])
for i, marker in ((1, "o-"), (2, "s--"), (3, "^:")):
    axes[1].plot(d_grid, ratios[:, i], marker, lw=2,
                 label=["", "$n_1$", "$n_2$", "$y$"][i])
axes[1].set_ylabel("error variance / true error variance")
for ax in axes:
    ax.axvline(hs.d, color="k", lw=0.5)
    ax.set_xlabel("adjustment cost $d$")
    ax.legend()
plt.tight_layout()
plt.show()
```

竖直的线标出了真实值 $d = 15$。

无论 $d$ 过大还是过小，投影都会提高两个就业序列中误差的方差。

### 序列相关的误差

一个怀疑测量误差并非序列不相关的计量经济学家，也可以估计 $D$ 的对角元素。

```{code-cell} ipython3
serial = {d: project(d, free_D=True) for d in (0.0, 5.0, 60.0)}
for d, (kl, σ, v, D) in serial.items():
    print(f"d = {d:2.0f}: divergence = {kl:.3f}, σ = {σ:.5f}")
    print("        variance ratios", v / v0)
    print("        D              ", D)
```

更大的模型族更接近数据。

对于 $d = 0$，散度从 $1.48$ 降到 $0.97$，因为序列相关的误差可以模仿模型所省略的正常工时就业的缓慢调整。

该投影给出 $n_1$ 误差的自回归系数为 $0.79$，而真实系数为零。

一个较大且序列相关的测量误差，可能是设定错误的一个表现。

在 $d = 0$ 处的估计本身并不能区分设定错误与真实的测量误差；接下来的各节将描述能够做到这一点的比较方法。

(bcp_means)=
## 均值与谱密度

{cite:t}`Hall1996` 在汉森和萨金特的模型中加入了政府采购，并用一个时间限制代替了他们的调整成本：企业在观测到第 $t$ 季度的冲击之前就选择 $n_{1t}$。

他用美国数据通过最大似然法估计了该模型。

他在频域中把对数似然近似为一个常数、模型谱密度矩阵的对数行列式、涉及周期图的若干迹，以及如下这一项之和：

$$
- \frac{T}{2} \left[ m_T - \mu(\vartheta) \right]^\top G(\vartheta, 0)^{-1} \left[ m_T - \mu(\vartheta) \right] ,
$$ (bcp_hall)

其中 $m_T$ 是样本均值向量，$\vartheta$ 是模型所有参数构成的向量，$\mu(\vartheta)$ 是模型所隐含的均值向量，$G(\vartheta, 0)$ 是模型在频率零处的谱密度矩阵。

霍尔（Hall）指出，{eq}`bcp_hall` 是广义矩方法（generalized method of moments）准则的 $-T/2$ 倍，以样本均值作为矩，以 $G(\vartheta, 0)^{-1}$ 作为加权矩阵。

它是散度率 {eq}`ae_kl_rate_vector` 中均值项的样本对应量。

因此我们可以考虑三种投影：一种使用整个散度率，一种仅使用均值项，一种仅使用谱密度。

我们计算第一种和第三种，并对第二种做解析刻画。

第三种描述的是一个在估计之前先从数据中去除均值的计量经济学家，这与去除趋势的计量经济学家做法相似。

### 每一部分各自能识别出什么

均值对 $d$ 只字未提，因为稳态不依赖于它。

单靠谱密度本身也无法识别 $d$。

设 $\zeta$ 为一个正数。

首先，把 $A$ 和 $d$ 都乘以 $\zeta$。

生产对资本和就业是一次齐次的，消费的效用是对数形式的，而 $\zeta d$ 乘以就业变化量平方，当就业以相同方式缩放时会按 $1/\zeta$ 缩放。

如果初始条件也按相同方式缩放，那么在 $n_{1t} \leq 1$ 不构成约束的前提下，最优数量在每一个 $z_t$ 的历史路径下，都将是原来数量的 $1/\zeta$ 倍。

其次，把 $\sigma$ 乘以 $\zeta$。

在线性近似中，所有偏离均值的量随之都乘以 $\zeta$，这抵消了第一步的影响。

因此，参数为 $(A, d, \sigma)$ 的经济体与参数为 $(\zeta A, \zeta d, \zeta \sigma)$ 的经济体具有相同的谱密度矩阵，而它们的均值相差 $1 / \zeta$ 倍。

```{code-cell} ipython3
for ζ in (2 / 3, 2.0):
    e = hs._replace(A=ζ * hs.A, d=ζ * hs.d, σ=ζ * hs.σ)
    kl = kl_rate(F0, index_spectrum(response(e), e.σ**2, V0))
    print(f"ζ = {ζ:.3f}: A = {e.A:.3f}, d = {e.d:.0f}, σ = {e.σ:.4f}, "
          f"divergence = {abs(kl):.1e}, "
          f"ratio of means = {(steady_state(e) / steady_state(hs))[0]:.2f}, "
          f"n1 = {steady_state(e)[1]:.2f}")
```

一个对去均值后数据做拟合、并设定 $d = 10$ 的计量经济学家，可以用 $A = 4/3$ 和 $\sigma = 0.005$ 完美匹配其谱密度。

约束条件 $n_{1t} \leq 1$ 限制了 $\zeta$ 能有多小：只有当 $\zeta > 0.62$ 时，稳态才满足 $n_1 < 1$。

谱密度识别的是比率 $d / A$；均值识别 $A$；两者结合才能识别 $d$。

### 有均值和无均值的投影

再次假设计量经济学家设定了 $d = 0$，无论 $A$ 如何选择都无法消除这一设定错误。

我们让该投影选择 $\theta$、$\delta$、$\rho$、$\sigma$ 以及测量误差的方差。

当准则中包含均值时，我们也让它选择 $A$；当不包含均值时，在 $d = 0$ 处 $A$ 和 $\sigma$ 不能被单独识别，因此我们设定 $A = 2$。

```{code-cell} ipython3
μ0 = steady_state(hs)


def zero_frequency(e, v):
    "Spectral density matrix at frequency zero."
    Φ, C, _ = solve_model(e)
    a = C @ np.linalg.solve(np.eye(3) - Φ, g)
    return (e.σ**2 * np.outer(a, a)
            + np.diag(v * (1 - D_hs**2) / (1 - D_hs)**2))


def means_term(e, v):
    gap = μ0 - steady_state(e)
    return 0.5 * gap @ np.linalg.solve(zero_frequency(e, v), gap)


def economy_from(p, d):
    "Economy and error variances from log deviations p; p[3] is logit ρ."
    e = hs._replace(d=d, A=hs.A * np.exp(p[0]), θ=hs.θ * np.exp(p[1]),
                    δ=hs.δ * np.exp(p[2]), ρ=1 / (1 + np.exp(-p[3])),
                    σ=hs.σ * np.exp(p[4]))
    return e, v0 * np.exp(p[5:])


def project_economy(d, use_means):
    def objective(p):
        e, v = economy_from(p, d)
        value = kl_rate(F0, index_spectrum(response(e), e.σ**2,
                                           error_spectrum(v)))
        return value + means_term(e, v) if use_means else value

    p0 = np.zeros(11)
    p0[3] = np.log(hs.ρ / (1 - hs.ρ))
    p0[6:8] = 1.0          # start with large errors in n1 and n2
    A_bound = 0.5 if use_means else 0.0
    bounds = ([(-A_bound, A_bound), (-0.5, 0.5), (-0.5, 0.5), (0, 6)]
              + [(-3, 3)] + [(-4, 4)] * 6)
    res = minimize(objective, p0, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-12, "maxiter": 3000, "maxfun": 100_000})
    return res.fun, *economy_from(res.x, d)


for use_means in (True, False):
    kl, e, v = project_economy(0.0, use_means)
    print("with means" if use_means else "without means")
    print(f"   divergence = {kl:.3f}, A = {e.A:.4f}, θ = {e.θ:.4f}, "
          f"δ = {e.δ:.5f}, ρ = {e.ρ:.4f}, σ = {e.σ:.5f}")
    print("   variance ratios", v / v0)
```

把均值纳入准则后，投影使 $A$、$\theta$ 和 $\delta$ 与真实值相差不超过百分之0.2，并且再次提高了两个就业误差的方差。

不包含均值时，投影把 $\theta$ 从 $0.36$ 提高到 $0.39$，把 $\delta$ 从 $0.025$ 降低到 $0.021$。

如果只对 {eq}`bcp_hall` 中的均值项做投影，同时像霍尔那样把矩阵 $G(\vartheta, 0)$ 固定不变，就能精确恢复 $A$、$\theta$ 和 $\delta$，因为在这些参数的相同取值下，设定错误的模型所隐含的均值与真实模型相同。

忽略均值的投影仅从二阶矩中选择 $\theta$ 和 $\delta$，因此 $d$ 的误差同时扭曲了这两者。

### 精度

霍尔通过比较标准误来比较这两类信息。

对于一个用努力程度代替加班的模型，他用最大似然法估计了模型的参数，然后又仅从均值中重新估计了其中六个参数。

当他只用均值时，他把加权矩阵和其他参数固定在最大似然估计值上。

他在正文中报告说，对于他计算了标准误的五个参数而言，仅从均值得到的渐近标准误是最大似然法的 $1$ 到约 $2.3$ 倍之间，并据此得出结论：忽略高阶矩只损失很少的效率。

```{note}
霍尔的表3为其中两个参数打印出的标准误，所暗示的比率比正文中所报告的要大，劳动份额为 $15.3$，贴现因子为 $2.7$。
正文中的比率与同一张表中的豪斯曼（Hausman）统计量更为吻合，因此我们怀疑该表存在印刷错误。
```

我们在汉森和萨金特的模型中对 $A$、$\theta$ 和 $\delta$ 做了类似的计算。

每季度的费希尔信息矩阵（Fisher information matrix）是来自谱密度的部分与来自均值的部分之和，其 $(i, j)$ 元素为

$$
\frac{1}{4\pi} \int_{-\pi}^{\pi} \operatorname{tr}\left[ G^{-1} \frac{\partial G}{\partial \vartheta_i} G^{-1} \frac{\partial G}{\partial \vartheta_j} \right] d\omega
\quad \text{和} \quad
\frac{\partial \mu}{\partial \vartheta_i}^\top G(0)^{-1} \frac{\partial \mu}{\partial \vartheta_j} .
$$ (bcp_information)

这里 $G$ 是模型的谱密度矩阵，$G(0)$ 是它在频率零处的取值，所有项都在真实参数处求值。

我们取 $T = 154$ 个季度，即汉森和萨金特样本的长度，并把 $h_1$、$h_2$、$\beta$、$d$ 和矩阵 $D$ 视为已知。

当我们使用谱密度时，我们把 $\rho$、$\sigma$ 和误差方差与 $A$、$\theta$ 和 $\delta$ 一起估计；均值不依赖于那些额外的参数。

函数 `exact_means_covariance` 计算样本均值的精确协方差矩阵，它由 $G(0)/T$ 来近似。

```{code-cell} ipython3
def information(step=1e-5):
    "Information matrices at the true model, and derivatives of the means."
    p0 = np.zeros(11)
    p0[3] = np.log(hs.ρ / (1 - hs.ρ))

    def objects(p):
        e, v = economy_from(p, hs.d)
        return (index_spectrum(response(e), e.σ**2, error_spectrum(v)),
                steady_state(e))

    GinvdG, dμ = [], []
    for i in range(len(p0)):
        up, down = p0.copy(), p0.copy()
        up[i] += step
        down[i] -= step
        (G1, μ1), (G2, μ2) = objects(up), objects(down)
        GinvdG.append(np.linalg.solve(F0, (G1 - G2) / (2 * step)))
        dμ.append((μ1 - μ2) / (2 * step))
    I_spectral = np.array([[0.5 * np.mean(np.einsum("tij,tji->t", M, N).real)
                            for N in GinvdG] for M in GinvdG])
    dμ = np.array(dμ)
    I_means = dμ @ np.linalg.solve(zero_frequency(hs, v0), dμ.T)
    return I_spectral, I_means, dμ[:3]


def measured_system(e, v):
    "State-space matrices with the capital error added to the state."
    Φ, C, _ = solve_model(e)
    a = block_diag(Φ, [[D_hs[0]]])
    Q = np.diag([e.σ**2, 0, 0, v[0] * (1 - D_hs[0]**2)])
    c = np.hstack([C, np.eye(6)[:, :1]])
    R = np.diag(np.concatenate([[0.0], v[1:]]))
    return a, Q, c, R


def exact_means_covariance(e, v, T):
    a, Q, c, R = measured_system(e, v)
    P = solve_discrete_lyapunov(a, Q)
    total = T * P
    for j in range(1, T):
        P = a @ P                                   # autocovariance at lag j
        total = total + (T - j) * (P + P.T)
    return (c @ total @ c.T + T * R) / T**2


T_hs = 154
I_spectral, I_means, dμ = information()
cov_exact = exact_means_covariance(hs, v0, T_hs)


def percent_se(I):
    "Standard errors of A, θ, δ, in percent, from an information matrix."
    return 100 * np.sqrt(np.diag(np.linalg.inv(I)))[:3]


print("standard errors, in percent, of A, θ, δ")
print("asymptotic, means only:             ", percent_se(T_hs * I_means[:3, :3]))
print("asymptotic, spectral densities only:", percent_se(T_hs * I_spectral))
print("asymptotic, both:                   ",
      percent_se(T_hs * (I_spectral + I_means)))
print("means only, exact covariance matrix of the means")
print("   efficient weights:               ",
      percent_se(dμ @ np.linalg.solve(cov_exact, dμ.T)))
H = np.linalg.solve(I_means[:3, :3],
                    np.linalg.solve(zero_frequency(hs, v0), dμ.T).T)
print("   weights G(0)⁻¹:                  ",
      100 * np.sqrt(np.diag(H @ cov_exact @ H.T)))
print("\nstandard errors, in percent, of the sample means of", ", ".join(names))
print("asymptotic:", 100 * np.sqrt(np.diag(zero_frequency(hs, v0)) / T_hs) / μ0)
print("exact:     ", 100 * np.sqrt(np.diag(cov_exact)) / μ0)
```

根据渐近公式，仅用均值估计这三个参数的精度几乎与均值和谱密度联合使用时一样高，而仅用谱密度的效果则差得多。

技术冲击具有持续性，因此资本、产出、消费和投资的样本均值，当单独考察时，是不精确的；它们的标准误在百分之二到百分之三之间。

该单一冲击除了阶为 $1/T$ 的项之外，沿着同一个方向移动所有六个序列的样本均值。

因此，样本均值的五个线性组合仅通过这些阶为 $1/T$ 的项才对该冲击做出响应。

在足够长的样本中，主要是测量误差影响这些组合，因此它们是精确的，并使均值变得具有信息量。

在154个季度的样本中，阶为 $1/T$ 的项是重要的。

例如，$x_t - \delta k_t$ 的样本均值是 $(k_{T+1} - k_1) / T$，它依赖于技术冲击。

用样本均值的精确协方差矩阵和有效权重，$\delta$ 的标准误约为其渐近值的四倍，$\theta$ 的标准误约为其渐近值的一点五倍。

用霍尔的权重 $G(0)^{-1}$，$\delta$ 的标准误几乎是其渐近值的七倍。

所有这些标准误都仍然低于仅用谱密度得到的渐近标准误。

{doc}`specification_tests` 描述了 {cite:t}`Hausman1978` 如何通过比较那些在模型正确时应当一致的估计量来检验一个模型。

霍尔把该检验逐个参数地应用于仅由均值得到的估计量和由完整似然得到的估计量，对于五个参数中的任何一个，都没有在百分之五的显著性水平上拒绝该模型。

他指出，尽管折旧率的估计非常精确，他用这两种方法得到的两个折旧率估计值在小数点后第四位就有所不同，并由此推断，要么资本的运动规律、要么他所用的资本测量误差模型存在设定错误。

当 $d = 0$ 时，仅由均值得到的 $\theta$ 估计值和仅由谱密度得到的 $\theta$ 估计值分别收敛到 $0.36$ 和 $0.39$。

这一差异大约是我们在上文所计算的、在真实模型处、对于154个季度的样本、仅由谱密度得到的标准误的八倍，所以这样一种比较很可能会发现调整成本被省略的问题。

(bcp_var)=
## 向量自回归

### 对自回归模型的投影

汉森和萨金特用一个向量自回归来概括美国数据，并将其脉冲响应与他们模型的脉冲响应进行了比较。

他们写道，估计出的向量自回归会收敛到带有测量误差的模型所隐含的向量自回归。

一个滞后阶数有限为 $p$ 的向量自回归，会收敛到该过程在 $p$ 阶高斯自回归模型族上的m-投影。

设 $\Gamma_j = E \bar Y_{t+j} \bar Y_t^\top$，其中 $\bar Y_t$ 被度量为与其均值的偏离量。

正如 {doc}`approximation_errors` 的 {ref}`ae_ar_section` 部分对标量过程所展示的那样，该投影求解总体最小二乘正规方程，并且

$$
\operatorname{KL}(F \| G_p) = \tfrac{1}{2} \left( \log \det \Sigma_p - \log \det \Sigma_\infty \right) ,
$$ (bcp_var_rate)

其中 $\Sigma_p$ 是在 $p$ 阶滞后上投影的残差的协方差矩阵，$\Sigma_\infty$ 是 $\bar Y_t$ 的创新项的协方差矩阵，我们用 {doc}`kalman` 所描述的卡尔曼滤波来计算它。

```{code-cell} ipython3
def kalman(a, Q, c, R, n_iter=2_000):
    "Steady-state gain for E[s_t | Y^t] and innovation covariance matrix."
    P = solve_discrete_lyapunov(a, Q)
    for _ in range(n_iter):
        Σ = c @ P @ c.T + R
        K = np.linalg.solve(Σ, c @ P).T
        P = a @ (P - K @ Σ @ K.T) @ a.T + Q
    return K, Σ


def var_projection(e, v, p, D=D_hs):
    "Coefficients (stacked) and residual covariance of the VAR(p) projection."
    Φ, C, _ = solve_model(e)
    P = solve_discrete_lyapunov(Φ, e.σ**2 * np.outer(g, g))
    Γ = [C @ np.linalg.matrix_power(Φ, j) @ P @ C.T + np.diag(v * D**j)
         for j in range(p + 1)]
    S = np.block([[Γ[j - i] if j >= i else Γ[i - j].T for j in range(p)]
                  for i in range(p)])
    cross = np.hstack(Γ[1:])
    B = np.linalg.solve(S, cross.T).T
    return B, Γ[0] - B @ cross.T


_, Σ_inf = kalman(*measured_system(hs, v0))
logdet = lambda M: np.linalg.slogdet(M)[1]
for p in (1, 2, 4, 8, 16):
    _, Σ_p = var_projection(hs, v0, p)
    print(f"p = {p:2d}: divergence = {0.5 * (logdet(Σ_p) - logdet(Σ_inf)):.4f}")
```

该过程没有有限阶的自回归表示。

在存在测量误差的情况下，最优预测要从较长的历史中提取状态。

汉森和萨金特使用了八个滞后阶；把历史截断到八个滞后阶，每季度的代价是 $0.04$。

### 对产出创新的响应

我们遵循 {cite:t}`Sims1980` 和汉森和萨金特的做法，首先正交化产出的创新。

下面这个函数计算响应。

我们把它用于真实过程在八阶自回归模型上的投影。

我们还计算了由在 $d = 0$ 处求解 {eq}`bcp_projection` 所得模型所隐含的八阶自回归模型。

```{code-cell} ipython3
def var_responses(e, v, p=8, H=20, order=(3, 1, 2, 0, 4, 5), D=D_hs):
    "Responses[h, i, j] of series i to orthogonalized innovation j in order."
    B, Σ = var_projection(e, v, p, D)
    order = list(order)
    impact = np.zeros((6, 6))
    impact[order] = np.linalg.cholesky(Σ[np.ix_(order, order)])
    Ψ = [np.eye(6)]
    for h in range(1, H):
        Ψ.append(sum(B[:, 6 * i:6 * i + 6] @ Ψ[h - 1 - i]
                     for i in range(min(h, p))))
    return np.array(Ψ) @ impact


_, σ_proj, v_proj, _ = projections[0]            # projection with d = 0
resp_true = var_responses(hs, v0)
resp_proj = var_responses(hs._replace(d=0.0, σ=σ_proj), v_proj)
_, σ_ser, v_ser, D_ser = serial[0.0]             # serially correlated errors
resp_ser = var_responses(hs._replace(d=0.0, σ=σ_ser), v_ser, D=D_ser)
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Measured employment after an output innovation
    name: fig-bcp-var
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, resp, label in ((axes[0], resp_true, "data, $d = 15$"),
                        (axes[1], resp_proj, "projection with $d = 0$")):
    ax.plot(resp[:, 1, 0], lw=2, label="straight time $n_1$")
    ax.plot(resp[:, 2, 0], lw=2, ls="--", label="overtime $n_2$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(0, 20, 4))
    ax.set_xlabel(f"quarters after the innovation, {label}")
axes[0].set_ylabel("response to one standard deviation")
axes[0].legend()
plt.tight_layout()
plt.show()

print("ratio of the n2 response to the n1 response, quarters 0 to 7")
print("data:      ", resp_true[:8, 2, 0] / resp_true[:8, 1, 0])
print("projection:", resp_proj[:8, 2, 0] / resp_proj[:8, 1, 0])
print("projection, serially correlated errors:")
print("           ", resp_ser[:8, 2, 0] / resp_ser[:8, 1, 0])
```

在数据中，加班工时在冲击发生的当期反应超过正常工时的两倍以上，而在五个季度后反应则不到正常工时的一半。

在投影中，这两个响应之比在每个时间跨度上都是 $r = 0.28$。

当 $d = 0$ 时，$n_{2t} = r n_{1t}$，且就业的测量误差都是白噪声且与产出正交，因此无论测量误差的方差如何，这两个响应之比都是 $r$。

无论选择什么样的方差，$d = 0$ 的模型都无法再现数据中的响应比。

序列相关的误差帮助不大：即使在也选择 $D$ 的投影下，比率在第0到第7季度之间仍保持在约 $0.29$ 到 $0.30$ 之间。

因此，向量自回归的脉冲响应揭示出一种设定错误，而估计出的测量误差方差则把这种设定错误给吸收掉了。

汉森和萨金特之所以选择 $d = 15$，是通过在没有测量误差的情况下，把美国数据的向量自回归对产出创新的响应与他们模型对技术冲击的响应进行比较而得到的。

我们则是把向量自回归与向量自回归进行比较。

### 一个表面上的加速数现象

汉森和萨金特考察了未经正交化处理的创新对测得序列的响应。

他们观察到，测量最准确的序列——产出——"对其他序列表现出最强的反馈"，并且测得数据"会虚假地显得符合一种投资加速数模型"。

他们写道，更强的反馈"是测量误差假设取值的结果"。

我们用另一种方式来检验这一点：我们对20个季度之后预测产出和投资误差的方差做分解，先把产出排第一位，再把投资排第一位。

```{code-cell} ipython3
orders = {"output first": (3, 1, 2, 0, 4, 5),
          "investment first": (5, 3, 1, 2, 0, 4)}
for label, order in orders.items():
    variance = np.sum(var_responses(hs, v0, order=order)**2, axis=0)
    shares = variance / variance.sum(axis=1, keepdims=True)
    print(f"{label}:")
    print(f"   share of investment due to output innovations: "
          f"{shares[5, order.index(3)]:.2f}")
    print(f"   share of output due to investment innovations: "
          f"{shares[3, order.index(5)]:.2f}")
```

当产出排在第一位时，产出的创新占了投资预测误差方差的 $83$ 个百分点，而排在最后的投资的创新，只占了产出预测误差方差的约 $1$ 个百分点。

两个序列的创新是相关的，无论哪个序列被排在第一位，都会获得它们共同部分的"功劳"。

当投资排在第一位时，其创新占了产出预测误差方差的 $61$ 个百分点。

产出排第一位时解释投资的份额（$83$ 个百分点），比投资排第一位时解释产出的份额（$61$ 个百分点）要大。

在该模型中，产出并不引起投资；是同一个技术冲击驱动了两者。

产出的创新之所以比投资的创新更能预测另一方，是因为产出相对于其方差而言具有最小的测量误差，因而最能揭示技术状态。

{doc}`measurement_models` 在一个永久收入经济体中描述了这一机制，该讲座的一道练习计算了由 {cite:t}`Geweke1982` 提出的一种不依赖于排序的格兰杰因果关系度量。

(bcp_filtered)=
## 经过过滤的数据

{cite:t}`Sargent1989` 描述了第二种测量模型。

一个统计机构收集带有误差的 $\bar Y_t$，知道该经济模型和测量误差过程，并报告

$$
\hat Y_t = E\left[ Y_t \mid \bar Y_t, \bar Y_{t-1}, \ldots \right] = C \hat s_t ,
\qquad
\hat s_t = E\left[ s_t \mid \bar Y_t, \bar Y_{t-1}, \ldots \right] .
$$ (bcp_reports)

这些报告比该机构所收集的数据更准确。

它们也是奇异的。

$\hat Y_t$ 的六个元素是 $\hat s_t$ 三个元素的线性函数，因此它们满足三个精确的线性关系。

其中一个是国民收入恒等式 $\hat y_t = \hat c_t + \hat x_t$，而收集到的数据则不满足这一关系。

第二个来自加班的一阶条件，它不涉及调整成本；它把 $\hat y_t / y - \hat c_t / c$（其中 $y$ 和 $c$ 是稳态值）与 $\hat n_{1t}$ 和 $\hat n_{2t}$ 联系起来，其系数不依赖于 $d$。

第三个关系的系数依赖于规划者的决策规则，因而依赖于 $d$。

一个知道该机构报告 {eq}`bcp_reports`、并知道其他参数的计量经济学家，可以仅从少量观测值中精确地找出 $d$。

萨金特（Sargent）为了更具一般性而在报告中加入了"笔误"；在这里，这些笔误使报告的谱密度矩阵变为非奇异的。

我们加入方差为 $\lambda \varsigma_i^2$ 的白噪声笔误，并在两种情形下计算 $d = 15$ 与 $d = 10$ 时报告之间的散度。

* 在第一种情形下，该机构使用的滤波器是适合于它所观测的经济体的滤波器，因此该滤波器也依赖于 $d$。
* 在第二种情形下，该机构使用的是适合于 $d = 15$ 的滤波器，无论经济体实际如何。

```{code-cell} ipython3
def report_filter(e, v):
    "Transfer function from the collected data to the reports."
    a, Q, c, R = measured_system(e, v)
    K, _ = kalman(a, Q, c, R)
    M = (np.eye(4) - K @ c) @ a
    C_s = np.hstack([c[:, :3], np.zeros((6, 1))])      # drop the error in k
    rhs = np.broadcast_to(K.astype(complex), (n_grid, 4, 6))
    return C_s @ np.linalg.solve(np.eye(4) - lag[:, None, None] * M, rhs)


def report_spectrum(H, F, λ):
    G = H @ F @ H.conj().transpose(0, 2, 1)
    i = np.arange(6)
    G[:, i, i] += λ * v0
    return G


alt = hs._replace(d=10.0)
F_alt = index_spectrum(response(alt), alt.σ**2, V0)
H0, H_alt = report_filter(hs, v0), report_filter(alt, v0)

print(f"collected data: {kl_rate(F0, F_alt):.4f}")
for λ in (1, 0.1, 0.01, 0.001):
    R0 = report_spectrum(H0, F0, λ)
    own = kl_rate(R0, report_spectrum(H_alt, F_alt, λ))
    same = kl_rate(R0, report_spectrum(H0, F_alt, λ))
    print(f"λ = {λ:<6} filter depends on d: {own:8.4f},   same filter: {same:.4f}")
```

当把同一个滤波器应用于来自两个经济体的数据时，报告是对所收集数据的一种遮蔽（garbling）。

根据 {doc}`approximation_errors` 的 {ref}`ae_garbling_section` 部分所描述的数据处理不等式，过滤操作不会增大散度；在 $\lambda = 1$ 时，它把散度从 $0.104$ 降低到 $0.001$。

当滤波器依赖于 $d$ 时，报告中包含了该机构关于 $d$ 的知识，该不等式就不再适用。

随着笔误趋于消失，散度将无界增大。

## 总结性评论

汉森和萨金特的模型有九个经济参数，我们对其中一个做了设定错误的处理。

投影对此的反应是提高就业测量误差的方差，并降低技术冲击的标准差。

在没有均值的情况下，它还会移动 $\theta$ 和 $\delta$。

一个把所估计出的较大测量误差解释为数据采集事实的计量经济学家，会忽视调整成本的存在。

各频率上的加权最小二乘回归显示出该模型无法拟合哪些序列，而就业序列占据了大部分的散度。

当 $d = 0$ 时，谱密度和均值隐含出不同的 $\theta$ 和 $\delta$ 值。

当 $d = 0$ 且就业的测量误差序列不相关时，无论如何选择其方差，都无法再现数据中加班与正常工时之间的相对响应关系。

{doc}`approximation_errors` 描述了删除计量经济学家不信任的模型所涉及频段的投影，{doc}`specification_tests` 描述了比较各种投影的检验方法。

{doc}`gallant_tauchen` 描述了一些估计量，它们使一个模型在某个辅助模型（例如本讲座中的向量自回归）上的投影，与数据在该辅助模型上相应的投影相匹配。

## 练习

```{exercise-start}
:label: bcp_ex1
```

假设一个计量经济学家只观测到 $n_{1t}$ 和 $n_{2t}$，二者都带有方差为 $\lambda \varsigma_{n_1}^2$ 和 $\lambda \varsigma_{n_2}^2$ 的白噪声测量误差，并且该计量经济学家所用的模型中 $d = 0$。

1. 利用 {eq}`bcp_ratio` 和 {eq}`bcp_limit` 证明

   $$
   \lim_{\lambda \to 0} \lambda \operatorname{KL}(F \| G) = \frac{\sigma_0^2}{4\pi} \int_{-\pi}^{\pi} \frac{|a_{n_2}(\omega) - r a_{n_1}(\omega)|^2}{\varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2} \, d\omega ,
   $$

   其中 $a_{n_1}$ 和 $a_{n_2}$ 是 $n_1$ 和 $n_2$ 的真实响应。

2. 解释为什么该积分正比于真实经济体中 $n_{2t} - r n_{1t}$ 的方差。

3. 在本讲座的参数值下，用数值方法验证该公式。

```{exercise-end}
```

```{solution-start} bcp_ex1
:class: dropdown
```

*第1部分。* 由 {eq}`bcp_ratio`，模型的响应向量是 $b(\omega) = b_1(\omega) (1, r)^\top$，因此它所张成的直线在每个频率上都是由 $(1, r)^\top$ 张成的直线。

在 $V = \operatorname{diag}(\varsigma_{n_1}^2, \varsigma_{n_2}^2)$ 的情况下，我们有 $\|(1, r)\|^2 = 1/\varsigma_{n_1}^2 + r^2/\varsigma_{n_2}^2$ 以及 $\langle (1, r), a \rangle = a_{n_1}/\varsigma_{n_1}^2 + r a_{n_2} / \varsigma_{n_2}^2$。

从 $a$ 到该直线的平方距离是

$$
\frac{|a_{n_1}|^2}{\varsigma_{n_1}^2} + \frac{|a_{n_2}|^2}{\varsigma_{n_2}^2} - \frac{|a_{n_1} / \varsigma_{n_1}^2 + r a_{n_2} / \varsigma_{n_2}^2|^2}{1/\varsigma_{n_1}^2 + r^2/\varsigma_{n_2}^2}
= \frac{|a_{n_2} - r a_{n_1}|^2}{\varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2} ,
$$

其中该等式是通过把左边置于公分母 $\varsigma_{n_1}^2 \varsigma_{n_2}^2 (1/\varsigma_{n_1}^2 + r^2/\varsigma_{n_2}^2) = \varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2$ 之上而得到的。

*第2部分。* $n_{2t} - r n_{1t}$ 的谱密度是 $\sigma_0^2 |a_{n_2} - r a_{n_1}|^2$，而 $\frac{1}{2\pi}$ 乘以它的积分就是其方差。

所以该极限是 $n_{2t} - r n_{1t}$ 的方差的一半，除以 $\varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2$，即当 $\lambda = 1$ 时其测量误差的方差。

该模型意味着 $n_{2t} - r n_{1t}$ 除了测量误差之外什么都不是；该散度比较的是它在数据中的方差与该误差的方差。

*第3部分。*

```{code-cell} ipython3
pair = [1, 2]
r = μ0[2] / μ0[1]
a_pair = a0[:, pair]
b_pair = response(hs._replace(d=0.0))[:, pair]
V_pair = V0[:, pair]

Φ, C, _ = solve_model(hs)
S = C @ solve_discrete_lyapunov(Φ, hs.σ**2 * np.outer(g, g)) @ C.T
w = np.array([-r, 1.0])
formula = 0.5 * (w @ S[np.ix_(pair, pair)] @ w) / (v0[2] + r**2 * v0[1])
print(f"formula: {formula:.4f}")
for λ in (1, 0.1, 0.01, 0.001):
    kl = kl_rate(index_spectrum(a_pair, hs.σ**2, λ * V_pair),
                 index_spectrum(b_pair, hs.σ**2, λ * V_pair))
    print(f"λ = {λ:<6} λ × divergence = {λ * kl:.4f}")
```

```{solution-end}
```

```{exercise-start}
:label: bcp_ex2
```

{doc}`capacity_overtime` 描述了 {cite:t}`Lucas1970` 估计产出对工时人数弹性接近于一的回归。

汉森和萨金特报告说，在美国的年度数据中，这类回归得到的结果是"对工时人数而言是不变或略微递增的规模报酬，而对资本而言则是略微负的报酬"。

设工时人数为 $h_t = h_1 n_{1t} + h_2 n_{2t}$。

1. 对 $d \in \{0, 15, 60\}$，计算 $\log y_t$ 对 $\log h_t$ 和 $\log k_t$ 做最小二乘回归的总体系数，以及 $\log y_t$ 单独对 $\log h_t$ 做回归的总体系数。对对数使用一阶近似。分别在有测量误差和没有测量误差的情况下做这些计算，并根据测得的 $n_{1t}$ 和 $n_{2t}$ 计算测得的工时人数。

2. 在什么意义上，每个回归都是一个信息投影？

3. 沿着技术 {eq}`bcp_technology`，固定 $z_t$ 并按比例改变两种就业时，产出对工时人数的弹性是 $1 - \theta = 0.64$。为什么回归系数会大得多？

```{exercise-end}
```

```{solution-start} bcp_ex2
:class: dropdown
```

*第1部分。* 在一阶近似下，$\log y_t$、$\log h_t$ 和 $\log k_t$ 都是 $\bar Y_t$ 的线性函数，因此回归系数可由 $\bar Y_t$ 的协方差矩阵得出。

```{code-cell} ipython3
def hours_regressions(e, v):
    Φ, C, _ = solve_model(e)
    S = (C @ solve_discrete_lyapunov(Φ, e.σ**2 * np.outer(g, g)) @ C.T
         + np.diag(v))
    μ = steady_state(e)
    hours = np.array([0, e.h1, e.h2, 0, 0, 0])
    J = np.array([np.eye(6)[3] / μ[3], hours / (hours @ μ),
                  np.eye(6)[0] / μ[0]])            # log y, log h, log k
    M = J @ S @ J.T
    return np.linalg.solve(M[1:, 1:], M[0, 1:]), M[0, 1] / M[1, 1]


for d in (0.0, 15.0, 60.0):
    for label, v in (("no errors", 0 * v0), ("errors   ", v0)):
        both, alone = hours_regressions(hs._replace(d=d), v)
        print(f"d = {d:2.0f}, {label}: on h and k: {both[0]:.2f}, "
              f"{both[1]:.2f};  on h alone: {alone:.2f}")
```

*第2部分。* 最小二乘回归是联合分布在这样一个高斯模型族上的m-投影：在该模型族中，$\log y_t$ 是回归元的一个线性函数加上一个与回归元独立、且序列不相关的扰动；该模型族对回归元的分布不加限制。

这些系数使真实条件分布与该模型族中某个模型之间的KL散度最小化；它们并不是技术的参数。

*第3部分。* 这些回归省略了 $z_t$，而当 $z_t$ 较高时，规划者会选择更多的工时人数。

因此工时人数成了技术冲击的替代变量。

调整成本进一步提高了这些系数，因为在给定 $z_t$ 变动的情况下，调整成本使工时人数的变动变小了。

这些估计值超过了一，而且它们对工时人数的报酬没有任何说明。

对 $\log k_t$ 的系数约为 $0.6$ 到 $0.7$，因此该模型无法解释汉森和萨金特报告的美国数据中略为负的系数。

这一机制不同于 {doc}`capacity_overtime` 中的机制，在那里，接近于一的系数来自于资本被使用的时长的变化，而不涉及技术冲击。

```{solution-end}
```

```{exercise-start}
:label: bcp_ex3
```

本练习把本讲座中的散度与某一样本的对数似然进行比较。

1. 从本讲座中 $d = 15$ 的经济体中，用正态分布的冲击，模拟 $T = 154$ 个季度的测得数据。把均值视为已知。

2. 对每一个 $d \in \{0, 5, 10, 15, 20, 30\}$，就 $\sigma$ 和六个测量误差的方差，用卡尔曼滤波计算的精确高斯对数似然进行最大化。

3. 把这些对数似然中最大者与其他各个之差的两倍，与本讲座中投影散度的 $2T$ 倍进行比较。

```{exercise-end}
```

```{solution-start} bcp_ex3
:class: dropdown
```

```{code-cell} ipython3
def simulate(e, v, T, rng, burn=500):
    a, Q, c, R = measured_system(e, v)
    s, Y = np.zeros(4), np.empty((T + burn, 6))
    for t in range(T + burn):
        s = a @ s + np.sqrt(np.diag(Q)) * rng.standard_normal(4)
        Y[t] = c @ s + np.sqrt(np.diag(R)) * rng.standard_normal(6)
    return Y[burn:]


def log_likelihood(e, v, Y):
    "Gaussian log likelihood, omitting the constant that involves 2π."
    a, Q, c, R = measured_system(e, v)
    P, s, value = solve_discrete_lyapunov(a, Q), np.zeros(4), 0.0
    for y in Y:
        Σ = c @ P @ c.T + R
        u = y - c @ s
        K = np.linalg.solve(Σ, c @ P).T
        value -= 0.5 * (np.linalg.slogdet(Σ)[1] + u @ np.linalg.solve(Σ, u))
        s = a @ (s + K @ u)
        P = a @ (P - K @ Σ @ K.T) @ a.T + Q
    return value


Y_sim = simulate(hs, v0, T_hs, np.random.default_rng(1988))

ds, best = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0), []
for d in ds:
    def objective(p):
        e = hs._replace(d=d, σ=hs.σ * np.exp(p[0]))
        return -log_likelihood(e, v0 * np.exp(p[1:]), Y_sim) / T_hs
    res = minimize(objective, np.zeros(7), method="L-BFGS-B")
    best.append((-T_hs * res.fun, np.exp(res.x[2])))

top = max(L for L, _ in best)
print("  d   2 × log likelihood gap   2T × divergence   n1 variance ratio")
for d, (L, ratio) in zip(ds, best):
    kl = projections[list(d_grid).index(d)][0]
    print(f"{d:3.0f} {2 * (top - L):18.1f} {2 * T_hs * kl:20.1f} {ratio:16.2f}")
```

除抽样误差之外，表格的第二列应该与第三列相匹配。

对于154个季度的样本，在方差固定于其投影值的情况下，真实模型相对于设定错误模型的对数似然比的两倍，在 $d = 10$ 处的标准差约为 $13$，在 $d = 0$ 处约为 $61$。

在 $d = 10$ 处，该差距为 $43$；$\chi^2_1$ 随机变量的百分之五临界值为 $3.84$。

在 $d = 0$ 处，$n_1$ 误差的估计方差约为其真实值的九倍，这正是我们根据该投影所预期的结果。

```{solution-end}
```