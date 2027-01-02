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
  title: 加班、轮班与总生产函数
  headings:
    Overview: 概述
    Two theories and two observations: 两种理论与两个观测现象
    Lucas's model: 卢卡斯的模型
    Lucas's model::The day: 一天
    Lucas's model::Fixed proportions: 固定比例
    Lucas's model::Hours as production cells: 作为生产单元的各个小时
    Lucas's model::Smooth substitution: 平滑替代
    The elasticity of substitution: 替代弹性
    The elasticity of substitution::Cobb–Douglas production: 科布-道格拉斯生产函数
    The elasticity of substitution::Daily elasticities: 日度弹性
    The elasticity of substitution::CES production: CES 生产函数
    The elasticity of substitution::Two shifts: 两班制
    The elasticity of substitution::The critical elasticity one-half: 临界弹性二分之一
    The elasticity of substitution::The range of straight-time wages: 正常时段工资的范围
    The premium schedule: 溢价表
    Applications: 应用
    Applications::An equilibrium premium: 一种均衡溢价
    Applications::Overtime and the propagation of shocks: 加班与冲击的传播
    Concluding remarks: 结语
    Exercises: 练习
---

(capacity_overtime)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 加班、轮班与总生产函数

```{contents} Contents
:depth: 2
```

## 概述

{doc}`houthakker_aggregation` 描述了 {cite:t}`Houthakker1955` 和 {cite:t}`Levhari1968` 如何对具有不同技术的生产单元进行加总。

本讲座描述 {cite:t}`Lucas1970` 如何对一天中的各个小时进行加总。

卢卡斯想要调和劳动的边际报酬递减与美国时间序列的两个特征：

* 产出在商业周期中大致与工时成比例地上升，因此产出对工时的估计弹性接近一，且超过劳动份额；
* 工时上升时，平均小时实际收入不会下降。

在卢卡斯的模型中，企业为夜间、周末和加班的工作支付额外报酬（premium）。

因此企业在这些时段关闭，或每台机器雇佣更少的工人，劳动的边际产量在一天中的不同时段各不相同。

只观察到日产出、日工时和日工资总额的经济学家，所看到的是这些时段上的平均值，而这些平均值未必遵循每一时刻成立的边际条件。

{cite:t}`SargentWallace1974` 探讨了哪些瞬时生产函数能使卢卡斯的模型解释上述两个观测现象。

他们发现科布-道格拉斯函数做不到这一点，而资本与劳动之间的替代弹性显然必须远低于一。

在本讲座中，我们将：

* 描述这两个观测现象，以及未能解释它们的两种标准理论；
* 在固定比例和平滑替代两种设定下求解卢卡斯模型，并将其固定比例版本与豪特哈克（Houthakker）的构造联系起来；
* 推导萨金特与华莱士关于科布-道格拉斯与 CES 生产函数的结果，重新计算他们的表格，并解释其中的不连续性；
* 说明这些结果也依赖于加班溢价表的形状；
* 描述 {cite:t}`HansenSargent1988` 和 {cite:t}`Hall1996` 如何将卢卡斯技术的不同版本纳入均衡商业周期模型。

我们使用以下导入。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
```

## 两种理论与两个观测现象

一个竞争性行业使用资本（在一个周期内固定不变）和劳动来生产产出。

设 $x$ 为单位资本的工时，$y$ 为单位资本的产出，且 $y = f(x)$。

卢卡斯首先提出了两种关于该行业如何应对需求波动的理论。

* **新古典理论。** $f$ 是光滑的，且 $f' > 0$，$f'' < 0$。
* **固定比例。** $f(x) = \min\{x, 1\}$，其中单位的选取使满负荷产出为一。

这两种理论对将工资和产出价格视为给定的企业具有不同的含义。

| | 新古典 | 固定比例 |
|:---|:---|:---|
| 边际成本 | 随产出平滑上升 | 在达到产能之前保持不变 |
| 产出对工时的弹性 | 劳动份额 | 一 |
| 工时上升时的实际工资 | 下降 | 未达产能时不变，达到产能时下降 |
| 资本 | 始终被充分利用 | 仅当 $y = 1$ 时才获得回报 |

卢卡斯用带指数趋势的科布-道格拉斯函数对美国 1891 年至 1965 年间的多个时段进行了六次估计。

他估计的、在资本固定时产出对工时的弹性分别为 1.14、1.04、0.97、1.04、0.99 和 0.97，他认为这些数值均与一无显著差异。

劳动份额大约为三分之二，因此这些估计更支持固定比例理论，而非新古典理论。

关于实际工资的证据与这两种理论都相矛盾。

{cite:t}`Bodkin1969` 得出结论：大多数对美国数据的分析发现，实际工资与劳动力的周期性利用率呈正相关。

卢卡斯还有另一个理由拒绝固定比例理论。

在该理论下，资本仅在满负荷时才获得回报，因此在历次周期性高峰时，去趋势化的单位资本产出应达到大致相同的上限。

而在 1944 至 1946 年的每一年中，它都超出趋势逾 20%，而在 1890 年至 1954 年间的其他任何一年都未出现这种情况。

## 卢卡斯的模型

{cite:t}`Marris1964` 将资本利用率定义为一天或一周中设备运转的小时数所占的比例。

卢卡斯沿用了马里斯（Marris）的思路，并对企业如何选择这些小时数进行了建模。

### 一天

将一个周期（我们称之为一天）划分为若干时刻 $s \in [0, 1]$，按对工人的吸引力从最高到最低排序。

资本在一天内固定，我们将其设为一。

如果企业在时刻 $s$ 雇佣 $n(s)$ 名工人，其产出速率为 $f(n(s))$。

时刻 $s$ 的实际工资为

$$
w(s) = w_0 \phi(s) ,
$$ (co_wage)

其中 $w_0$ 是**正常时段实际工资（straight-time real wage）**，$\phi$ 是一个非递减的**溢价表（premium schedule）**，满足 $\phi(0) \geq 0$。

正常时段工资 $w_0$ 逐日变化；而溢价表 $\phi$ 不变。

卢卡斯使用的是货币工资和产出的货币价格；我们沿用萨金特与华莱士的方法，以产出单位衡量工资。

经济学家观察到的是日产出 $Y$、日工时 $H$ 和日工资总额 $B$：

$$
Y = \int_0^1 f(n(s)) \, ds,
\qquad
H = \int_0^1 n(s) \, ds,
\qquad
B = \int_0^1 w(s) n(s) \, ds .
$$ (co_day)

由此经济学家可以计算出**平均小时收入（average hourly earnings）** $\bar w$ 和**劳动份额（labor's share）** $\xi$：

$$
\bar w = \frac{B}{H},
\qquad
\xi = \frac{B}{Y} = \frac{\bar w H}{Y} .
$$ (co_averages)

$w_0$ 的波动描绘出一条将 $Y$ 与 $H$ 联系起来的曲线。

卢卡斯将这条曲线称为**经验生产函数（empirical production function）**。

这里企业将 $w_0$ 视为给定，并选择 $n(s)$ 以最大化 $Y - B$。

当 $w_0$ 上升时工时下降，因此在此模型中，随 $w_0$ 上升的变量是**逆周期的（countercyclical）**，随 $w_0$ 下降的变量是**顺周期的（procyclical）**。

### 固定比例

设 $f(n) = \min\{n, 1\}$，并设 $\phi$ 可微且严格递增。

企业在每个满足 $w_0 \phi(s) < 1$ 的时刻雇佣一名工人对应一台机器，在其余时刻不雇佣工人。

如果最后一个运转时刻 $u$ 是内点解，则它满足

$$
w_0 \phi(u) = 1 .
$$ (co_margin)

设

$$
c(u) = \int_0^u \phi(s) \, ds .
$$

则

$$
Y = u, \qquad H = u, \qquad B = w_0 c(u) .
$$ (co_fixed)

产出的边际成本为 $w_0 c'(u) = w_0 \phi(u)$。

它随产出上升，因为企业必须将生产延伸到工人不喜欢的时段，尽管每台机器始终只使用一名工人。

产出对工时的弹性为一。

平均收入等于劳动份额，由 {eq}`co_margin` 可得

$$
\bar w = \xi = \frac{c(u)}{u \, \phi(u)} .
$$ (co_fixed_share)

设 $\eta(u) = u \phi'(u) / \phi(u)$ 为溢价表在 $u$ 处的弹性。

对 {eq}`co_fixed_share` 求导得到卢卡斯公式

$$
\frac{d \bar w}{d u} = \frac{1}{u} \Bigl[ 1 - \xi \bigl( 1 + \eta(u) \bigr) \Bigr] .
$$ (co_lucas)

当企业延长其运转时长时，有两种力量影响 $\bar w$。

溢价时段在平均收入中的权重更大，这会提高 $\bar w$；而为使额外时段有利可图，实际工资 $w_0$ 必须下降，这会降低 $\bar w$。

由于 $\xi < 1$ 且 $1 + \eta > 1$，该理论并不能限定这两者之和的符号。

卢卡斯计算出，当 $\xi = 2/3$ 且 $\eta = 1/2$ 时，平均收入与周期无关（acyclical），他认为弹性为 $1/2$ 大致与加班费为正常工资的一倍半（time-and-a-half）相符。

### 作为生产单元的各个小时

固定比例模型是豪特哈克（Houthakker）模型的一个版本。

将每个时刻 $s$ 视为容量为 $ds$ 的生产单元。

如果我们以成本为 $w_0$ 的单位来衡量劳动，则时刻 $s$ 的单元每单位产出需要 $\phi(s)$ 单位劳动，并且当 $\phi(s) < 1/w_0$ 时该单元运转。

所有最多需要 $x$ 单位劳动的单元的总容量为 $G(x) = \phi^{-1}(x)$，该行业以这些单位计的劳动总量为 $c(u)$。

幂函数形式的溢价表 $\phi(s) = s^\eta$ 给出 $G(x) = x^{1/\eta}$，这正是豪特哈克的单变量输入分布。

在该溢价表下，$w_0$ 是 $s = 1$ 时的工资，即一天中最高的工资，而最初时刻的工资接近于零。

我们采用这种形式，是因为它能给出封闭形式的解。

设 $w_0 \geq 1$，即企业不迟于一天结束时关闭。

则 $c = u^{1 + \eta}/(1 + \eta)$，且产出是以溢价加权的劳动的科布-道格拉斯函数：

$$
Y = \bigl[ (1 + \eta) \, c \bigr]^{1/(1 + \eta)} .
$$ (co_cd)

对于每一个 $w_0 \geq 1$，劳动份额均为 $\xi = 1/(1 + \eta)$，而 $\eta = 1/2$ 给出 $\xi = 2/3$。

卢卡斯模型中的经济学家观察不到 $c$。

经济学家观察到的是工时 $H$，它赋予午夜时分的一小时与正午时分的一小时相同的权重。

将 $\log Y$ 对 $\log H$ 回归，则得到弹性为一，尽管劳动份额为 $2/3$ 且边际成本是上升的。

下图绘制了这一示例。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Fixed proportions, power premium schedule
    name: fig-co-fixed
---
η = 0.5
u = np.linspace(0.01, 1, 200)
c = u**(1 + η) / (1 + η)
w_0 = u**(-η)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(u, u, lw=2, label="man-hours $H$")
axes[0].plot(c, u, lw=2, ls="--", label="labor weighted by premium, $c$")
axes[0].set_xlabel("labor")
axes[0].set_ylabel("output $Y$")
axes[0].legend()

axes[1].plot(u, w_0, lw=2, label="wage at $s = 1$, $w_0$")
axes[1].plot(u, w_0 * c / u, lw=2, ls="--",
             label=r"average hourly earnings $\bar w$")
axes[1].set_xlabel("man-hours $H$")
axes[1].set_ylabel("real wage")
axes[1].set_ylim(0, 4)
axes[1].legend()
plt.tight_layout()
plt.show()
```

随着工时上升，工资 $w_0$ 下降，而平均小时收入则恒定在 $2/3$。

{ref}`co_ex_schedule` 要求你判断哪些其他溢价表会使平均收入呈现逆周期或顺周期特征。

### 平滑替代

现在设 $f$ 是二阶可微的，且 $f' > 0$，$f'' < 0$。

卢卡斯求解了在成本限制 $\int_0^1 \phi(s) n(s) \, ds \leq c$ 下使产出最大化的时间表 $n(s)$。

设该约束的乘子为 $\lambda$，一阶条件为

$$
f'(n(s)) \leq \lambda \phi(s),
\qquad \text{若 } n(s) > 0 \text{ 则取等号} .
$$ (co_foc)

边际成本为 $w_0/\lambda$，当 $\lambda = w_0$ 时它等于产出价格，即一。

企业在溢价较高的时刻会为每台机器雇佣更少的工人，而这些时刻所雇佣的最后一名工人具有更高的边际产量。

由于 $\lambda$ 决定了每个时刻的 $n(s)$，它也决定了 $Y$ 和 $H$，因此该模型蕴含一条稳定的经验生产函数。

卢卡斯只能证明这条函数是递增的。

它的弹性可以高于或低于一，且与劳动份额之间并无必然关系。

他得出结论：他的理论与证据是一致的，但这种一致性"几乎是空洞的，因为它与任何稳定的经验生产函数以及实际工资和劳动份额的任何周期性模式都相一致"。

## 替代弹性

{cite:t}`SargentWallace1974` 说明，一旦我们对 $f$ 加以明确设定，该理论便具有更多的内容。

他们设时刻 $s$ 的产出为 $f(n(s), k)$，其中 $f$ 在劳动和资本上呈现规模报酬不变，并继续假定 $k$ 在一天内固定。

### 科布-道格拉斯生产函数

设 $f(n, k) = A k^\alpha n^\beta$，其中 $\alpha + \beta = 1$，$0 < \alpha < 1$。

```{prf:proposition} 萨金特与华莱士：科布-道格拉斯
:label: co_prop_cd

若瞬时生产函数为科布-道格拉斯函数，且 $\phi(0) > 0$，则

1. $n(s)/n(0)$ 不依赖于 $w_0$；
2. 日产出为 $Y = A' k^\alpha H^\beta$，其中 $A'$ 依赖于 $\phi$，而不依赖于 $w_0$ 或 $k$；
3. $\bar w$ 与 $w_0$ 成正比；
4. 劳动份额为 $\xi = \beta$。
```

```{prf:proof}
令边际产量 $\beta A k^\alpha n(s)^{\beta - 1}$ 等于 $w_0 \phi(s)$，可得

$$
n(s) = k \left( \frac{\beta A}{w_0} \right)^{1/\alpha} \phi(s)^{-1/\alpha} ,
$$

这蕴含了第 1 部分。

第 1 部分使得 $n(s) = g(s) H$，其中 $g$ 仅依赖于 $\phi$，且其积分为一。

因此 $Y = A k^\alpha H^\beta \int_0^1 g(s)^\beta \, ds$，即第 2 部分，且 $\bar w = w_0 \int_0^1 \phi(s) g(s) \, ds$，即第 3 部分。

在每个时刻都有 $w(s) n(s) = \beta f(n(s), k)$，对一天积分即得第 4 部分。
```

对于科布-道格拉斯函数，在一天内求平均只会改变生产函数的常数项。

当工时上升时，单位工时产出和平均小时收入都会下降，而劳动份额保持不变。

因此，卢卡斯的模型无法解释这两个观测现象中的任何一个。

### 日度弹性

为了解其他生产函数蕴含什么，我们计算日度总量如何响应 $w_0$ 的变化。

记 $\epsilon_{a, b}$ 为 $w_0$ 变化时 $a$ 对 $b$ 的弹性，并设 $k = 1$。

设

$$
\zeta(s) = \frac{w(s) n(s)}{f(n(s))},
\qquad
e(s) = - \frac{\partial \log n(s)}{\partial \log w_0}
$$

分别为时刻 $s$ 的劳动份额和就业的工资弹性。

在规模报酬不变的情况下，$f'' n / f' = -(1 - \zeta)/\sigma$，其中 $\sigma$ 是劳动与资本之间的替代弹性。

对 $f'(n(s)) = w_0 \phi(s)$ 求导，可得

$$
e(s) = \frac{\sigma}{1 - \zeta(s)} .
$$ (co_e)

设 $E$ 和 $\operatorname{cov}$ 分别表示以时刻 $s$ 在工时中所占份额 $n(s)/H$ 为权重所取的均值和协方差。

则 $E[w] = \bar w$，我们记 $E[e]$ 为 $\bar e$。

```{prf:proposition} 日度弹性
:label: co_prop_elasticities

设 $f$ 光滑且严格凹，具有规模报酬不变，并考虑某个使得 $Y$、$H$ 和 $B$ 可微的 $w_0$。

设 $\chi = \operatorname{cov}(e, w)/\bar w$。

则

$$
\epsilon_{Y, H} = \xi \left( 1 + \frac{\chi}{\bar e} \right),
\qquad
\epsilon_{\bar w, w_0} = 1 - \chi,
\qquad
\epsilon_{\xi, w_0} = 1 - (1 - \xi)(\bar e + \chi) .
$$ (co_elasticities)
```

```{prf:proof}
根据 $e(s)$ 的定义，$dH/d \log w_0 = -\int e \, n \, ds = -\bar e H$。

在 $s$ 处劳动的边际产量为 $w(s)$，因此 $dY/d \log w_0 = -\int w \, e \, n \, ds = -E[e w] H$，其中 $E[ew] = \bar e \bar w (1 + \chi/\bar e)$。

这两个导数之比为 $dY/dH = \bar w (1 + \chi / \bar e)$，再乘以 $H/Y$ 即得第一个公式。

工资总额满足 $dB/d \log w_0 = B - E[e w] H$，因此 $\epsilon_{B, w_0} = 1 - \bar e - \chi$。

加上 $\bar e$（即 $-\epsilon_{H, w_0}$），即得第二个公式。

从 $\epsilon_{B, w_0}$ 中减去 $\epsilon_{Y, w_0} = -\xi(\bar e + \chi)$，即得第三个公式。
```

萨金特与华莱士推导出了与这些公式等价的积分，并得出这样一个教训（我们用协方差来表达）：$w_0$ 的下降必须使高工资时段的就业增幅在比例上大于低工资时段。

如果 $\chi = 0$，则日产出对工时的弹性等于劳动份额，与新古典理论一致。

要符合这两个观测现象，我们需要

* $\epsilon_{Y, H}$ 等于一或更大，
* $\epsilon_{\bar w, w_0}$ 等于零或更小，
* $\epsilon_{\xi, w_0}$ 大约为零，因为战后美国的劳动份额并未表现出明显的周期性模式。

### CES 生产函数

遵循萨金特与华莱士，设

$$
f(n, k) = \left[ \delta k^{-\rho} + (1 - \delta) n^{-\rho} \right]^{-1/\rho},
\qquad
0 < \delta < 1, \ \rho > -1,
\qquad
\sigma = \frac{1}{1 + \rho} .
$$ (co_ces)

在 $k = 1$ 的情况下，令边际产量等于工资，可得时刻 $s$ 的劳动份额是 $s$ 处工资的函数：

$$
\zeta(s) = (1 - \delta)^\sigma \, w(s)^{1 - \sigma} .
$$ (co_zeta)

若 $\sigma < 1$，则 $\zeta$ 以及 $e$ 在工资较高的时刻取值更大，因此 $\chi > 0$；若 $\sigma > 1$，则它们取值更小，$\chi < 0$。

{prf:ref}`co_prop_elasticities` 随之蕴含以下结论。

```{prf:corollary}
:label: co_cor_sigma

设瞬时生产函数为 CES 函数，且在 $n(s) > 0$ 的时刻中，$w(s)$ 至少取两个不同的值。

若 $\sigma < 1$，则 $\epsilon_{Y, H} > \xi$ 且 $\epsilon_{\bar w, w_0} < 1$。

若 $\sigma = 1$，则两式都取等号；若 $\sigma > 1$，则两个不等号都反向。
```

因此，在卢卡斯模型中，一个超过劳动份额的产出对工时弹性估计值，是 $\sigma < 1$ 的证据。

如果一天中只有单一工资，同样的估计值在任何 $\sigma$ 下都会与该模型相矛盾。

萨金特与华莱士用一张图说明了这一机制，图中绘制了劳动边际产量的对数相对于就业-资本比对数的关系，我们在此为 $\delta = 0.25$ 重新绘制了该图。

```{code-cell} ipython3
δ = 0.25


def output(n, σ, δ=δ):
    "CES output per unit of capital."
    if σ == 1:
        return n**(1 - δ)
    ρ = 1 / σ - 1
    return n * (δ * n**ρ + 1 - δ)**(-1 / ρ)


def marginal_product(n, σ, δ=δ):
    return (1 - δ) * (output(n, σ, δ) / n)**(1 / σ)
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Marginal product of labor, log scales
    name: fig-co-mpl
---
fig, ax = plt.subplots()
for σ, x_max in ((1, 3), (0.5, 2.5), (0.1, 0.5)):
    x = np.linspace(-3, x_max, 300)
    ax.plot(x, np.log(marginal_product(np.exp(x), σ)), lw=2,
            label=rf"$\sigma = {σ}$")
ax.set_xlabel(r"$\log (n/k)$")
ax.set_ylabel(r"$\log (\partial y / \partial n)$")
ax.legend()
plt.show()
```

$w_0$ 的变化在每个时刻都使 $\log w(s)$ 平移相同的幅度。

当 $\sigma = 1$ 时，曲线是一条直线，就业在每个时刻都按相同比例变化。

当 $\sigma < 1$ 时，曲线是凹的，就业在高工资时刻（即 $n/k$ 较低、曲线较平的位置）按比例变化得更多。

### 两班制

萨金特与华莱士计算了在两班等长的一天中的三个弹性。

溢价表为：当 $s < 1/2$ 时 $\phi(s) = 1$，当 $s \geq 1/2$ 时 $\phi(s) = 1.5$，且 $\delta = 0.25$。

当 $\sigma < 1$ 时，就业为零处劳动的边际产量是有限的：

$$
f'(0) = (1 - \delta)^{-1/\rho} = (1 - \delta)^{-\sigma/(1 - \sigma)} .
$$ (co_choke)

只有当 $1.5 \, w_0 < f'(0)$ 时，企业才运营第二班。

下面的代码利用 {eq}`co_zeta` 求解每个班次的就业，并计算 {eq}`co_elasticities`。

它接受任意一份列出各时刻溢价 `φ` 及其时长 `m` 的清单。

```{code-cell} ipython3
def employment(w, σ, δ=δ):
    "Employment per unit of capital at which the marginal product is w."
    if σ == 1:
        return ((1 - δ) / w)**(1 / δ)
    ρ = 1 / σ - 1
    ζ = (1 - δ)**σ * w**(1 - σ)
    return np.where(ζ < 1, ((1 - δ) * np.maximum(1 - ζ, 0) / (δ * ζ))
                    **(1 / ρ), 0.0)


def daily_aggregates(w_0, σ, φ, m, δ=δ):
    "Output, man-hours and the wage bill."
    w = w_0 * φ
    n = employment(w, σ, δ)
    return m @ output(n, σ, δ), m @ n, m @ (w * n)


def daily_elasticities(w_0, σ, φ, m, δ=δ):
    "Elasticities (Y, H), (w_bar, w_0), (ξ, w_0) and labor's share."
    w = w_0 * φ
    n = employment(w, σ, δ)
    on = n > 0
    w, n, m = w[on], n[on], m[on]
    Y, H, B = m @ output(n, σ, δ), m @ n, m @ (w * n)
    e = σ / (1 - (1 - δ)**σ * w**(1 - σ))
    w_bar, ξ = B / H, B / Y
    e_bar = m @ (n * e) / H
    χ = m @ (n * e * (w - w_bar)) / (H * w_bar)
    return ξ * (1 + χ / e_bar), 1 - χ, 1 - (1 - ξ) * (e_bar + χ), ξ
```

我们将这些公式与总量数值导数进行对照检验。

```{code-cell} ipython3
φ_2, m_2 = np.array([1.0, 1.5]), np.array([0.5, 0.5])

step = 1e-5
for w_0, σ in ((0.7, 0.3), (0.8, 0.4), (0.9, 1)):
    up = np.log(daily_aggregates(w_0 * np.exp(step), σ, φ_2, m_2))
    down = np.log(daily_aggregates(w_0 * np.exp(-step), σ, φ_2, m_2))
    dY, dH, dB = (up - down) / (2 * step)
    print(f"w_0 = {w_0}, σ = {σ}")
    print("  formulas:   ", np.round(
        daily_elasticities(w_0, σ, φ_2, m_2)[:3], 4))
    print("  derivatives:", np.round([dY / dH, dB - dH, dB - dY], 4))
```

下面这个单元重新计算了萨金特与华莱士的表 1。

```{code-cell} ipython3
wages = (0.7, 0.8, 0.9)
print("      " + "".join(f"|      w_0 = {w_0}       " for w_0 in wages))
print("  σ   " + "|  Y,H   w_bar     ξ   " * 3)
for σ in np.append(np.round(np.arange(0.05, 1, 0.05), 2), 1):
    row = f"{σ:.2f}  "
    for w_0 in wages:
        a, b, c, _ = daily_elasticities(w_0, σ, φ_2, m_2)
        row += f"|{a:5.2f} {b:7.2f} {c:7.2f}  "
    print(row)
```

我们计算的数值与他们的数值相差在 0.02 以内，但有一个例外。

```{note}
对于 $\sigma = 0.15$ 且 $w_0 = 0.7$，他们的表格中报告 $\epsilon_{Y, H} = 1.40$，而我们计算出 1.04。

他们在该行的另外两项，$-6.78$ 和 $-5.84$，与我们的结果一致。

根据 {eq}`co_elasticities`，这两项与 1.40 一起将要求劳动份额约为 0.33，但在这些参数下该值实为 0.79，因此 1.04 这两位数字很可能是排印时被颠倒了。
```

萨金特与华莱士从该表中得出了三条结论，我们在下面对第三条加以限定说明。

* 对于 $w_0 = 0.7$ 和 $w_0 = 0.8$，某些远低于一的 $\sigma$ 值能使 $\epsilon_{Y, H} > 1$、$\epsilon_{\bar w, w_0} < 0$ 且 $\epsilon_{\xi, w_0} < 0$ 同时成立。
* 对于 $w_0 = 0.9$，没有任何 $\sigma$ 值能做到这一点。
* 每个弹性都会在第二班恰好关闭所对应的 $\sigma$ 值处发生跳跃，在该值以下，模型就成为单班模型，此时 $\epsilon_{\bar w, w_0} = 1$ 且 $\epsilon_{\xi, w_0} = 1 - \sigma$。

他们在表中发现，只要三个不等式中有一个成立，另外两个也都成立。

在更精细的网格上，这一结论只是近似成立。

```{code-cell} ipython3
def critical_σ(w_0, φ_max=1.5):
    "Value of σ at which the second shift closes."
    a = np.log(φ_max * w_0) / -np.log(1 - δ)     # equals σ / (1 - σ)
    return a / (1 + a)


for w_0 in wages:
    σ_c = critical_σ(w_0)
    grid = σ_c + np.geomspace(1e-8, 1 - σ_c - 1e-3, 5_000)
    E = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for σ in grid])
    print(f"w_0 = {w_0}: second shift operates if σ > {σ_c:.3f}")
    for name, holds in (("  ε(Y,H)   >= 1", E[:, 0] >= 1),
                        ("  ε(w_bar) <= 0", E[:, 1] <= 0),
                        ("  ε(ξ)     <= 0", E[:, 2] <= 0)):
        print(name, f"for σ up to {grid[holds].max():.3f}"
              if holds.any() else "never")
```

当 $w_0 = 0.8$ 时，三个不等式在 $\sigma$ 介于 0.388 和 0.424 之间时同时成立。

下图绘制了其中两个弹性对 $\sigma$ 的关系。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Two-shift elasticities as functions of σ
    name: fig-co-two-shift
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for w_0, color in zip(wages, ("C0", "C1", "C2")):
    σ_c = critical_σ(w_0)
    below = np.linspace(0.03, σ_c - 1e-6, 100)
    above = σ_c + np.geomspace(1e-6, 1 - σ_c - 1e-3, 1_500)
    pieces = [(below, None), (above, rf"$w_0 = {w_0}$")]
    if σ_c > 0.5:                  # elasticities are continuous at σ_c
        pieces = [(np.append(below, above), rf"$w_0 = {w_0}$")]
    for grid, label in pieces:
        E = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for σ in grid])
        for j in (0, 1):
            axes[j].plot(grid, E[:, j], color=color, lw=2, label=label)
for ax, target in zip(axes, (1, 0)):
    ax.axhline(target, color="0.5", lw=1, ls="--")
    ax.set_xlabel(r"$\sigma$")
axes[0].set_ylabel(r"$\epsilon_{Y, H}$")
axes[1].set_ylabel(r"$\epsilon_{\bar w, w_0}$")
axes[1].set_ylim(-3, 1.2)
axes[0].legend()
plt.tight_layout()
plt.show()
```

左图中有一条位于一处的虚线，右图中有一条位于零处的虚线。

这些观测现象要求曲线位于第一条线之上且位于第二条线之下。

### 临界弹性二分之一

模型在临界 $\sigma$ 值附近的行为，取决于某班即将关闭时，该班就业如何响应其工资。

当 $\sigma < 1$ 且 $n \to 0$ 时，{eq}`co_ces` 蕴含 $1 - \zeta$ 的行为近似于 $\frac{\delta}{1 - \delta} n^\rho$，因此 {eq}`co_e` 蕴含

$$
- \frac{\partial n}{\partial \log w_0} = e \, n \approx \frac{\sigma (1 - \delta)}{\delta} \, n^{1 - \rho} .
$$ (co_edge)

若 $\sigma < 1/2$，则 $\rho > 1$，这一响应在该班关闭时是无界的。

若 $\sigma > 1/2$，则 $\rho < 1$，该响应趋于零。

{ref}`co_ex_half` 要求你证明，由此可知：若 $\sigma < 1/2$，则随着第二班关闭，$\epsilon_{\bar w, w_0} \to -\infty$，而 $\epsilon_{Y, H}$ 趋于一个高于一的极限；若 $\sigma > 1/2$，则两个弹性都趋于它们在单班模型中的值。

当 $1.5 \, w_0 = f'(0) = 4/3$ 时，第二班在 $\sigma = 1/2$ 处关闭，这给出 $w_0 = 8/9 \approx 0.89$。

对于 $w_0$ 介于 $2/3$ 和 $8/9$ 之间的情形，第二班会在介于零和 $1/2$ 之间的某个临界 $\sigma$ 处关闭，因此恰好高于该临界值的一段 $\sigma$ 区间能同时满足这三个不等式。

对于 $w_0 < 2/3$，第二班在任何 $\sigma$ 下都运营。

对于 $w_0 = 0.9$，临界值为 0.511，萨金特与华莱士表格中看似的跳跃实为陡峭但连续的变化。

在 {doc}`houthakker_aggregation` 中，同一个 $\sigma$ 值将两种情形区分开来：在最低劳动需求处，生成 CES 函数的生产单元密度在 $\sigma < 1/2$ 时为无穷大，在 $\sigma > 1/2$ 时为零。

（该讲座采用符号相反的 $\rho$：那里 $\sigma = 1/(1 - \rho)$。）

两个结果都描述了，当工资倒数首次超过最低劳动需求时，一个行业所新增的劳动量有多大。

### 正常时段工资的范围

对于给定的 $\sigma$，两班制模型仅在第二班关闭工资下方一段狭窄区间内的 $w_0$ 才能满足三个不等式。

```{code-cell} ipython3
print("   σ    interval of w_0 in which all three inequalities hold")
for σ in (0.1, 0.2, 0.3, 0.4, 0.45):
    w_close = (1 - δ)**(-σ / (1 - σ)) / 1.5
    grid = w_close * (1 - np.geomspace(1e-7, 0.5, 4_000))
    E = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for w_0 in grid])
    holds = (E[:, 0] >= 1) & (E[:, 1] <= 0) & (E[:, 2] <= 0)
    print(f"  {σ:.2f}     {grid[holds].min():.3f} to {grid[holds].max():.3f}")
```

这些区间中最宽的一个大约跨越正常时段工资的 3%。

第三个不等式比"劳动份额大致与周期无关"这一观测现象更强，因为在第二班即将关闭时，$\epsilon_{\xi, w_0}$ 会变得很大且为负。

因此，同时符合所有三个观测现象的工资范围更加狭窄：若同时要求 $\epsilon_{\xi, w_0} > -0.5$，则 $\sigma = 0.4$ 时的区间会从第二班关闭工资的 3.1% 收缩到 1.7%。

萨金特与华莱士意识到这种对 $w_0$ 的依赖性。

他们观察到，在某一段正常时段工资范围内，单位工时产出可能随工时上升，而在另一段范围内则可能下降。

## 溢价表

两班制溢价表只有一个台阶，因此企业只有在第二班接近其关闭点时才能增加高工资时段。

对于连续的溢价表而言，只要企业在一天中有部分时间关闭，总存在某个时刻恰好处于这一边际上。

考虑线性溢价表

$$
\phi(s) = 1 + b s, \qquad b > 0,
$$ (co_linear)

并假设满足 $w_0 (1 + b u) = f'(0)$ 的最后运转时刻 $u$ 小于一。

以下结果在两篇原始论文中均未出现。

它对任何满足 $f(0) = 0$ 且 $f'(0)$ 有限的光滑、严格凹的 $f$ 都成立，无论 $f$ 是否为 CES 函数。

```{prf:proposition} 线性溢价表
:label: co_prop_linear

若 $\phi(s) = 1 + b s$ 且企业在 $u < 1$ 时关闭，则

$$
\epsilon_{Y, H} < 1
\qquad \text{且} \qquad
\epsilon_{\bar w, w_0} > 0 .
$$
```

```{prf:proof}
用就业量 $n$ 而非 $s$ 作为积分变量。

由 $f'(n(s)) = w_0 (1 + b s)$ 可得 $ds = f''(n) \, dn / (b w_0)$，且 $n$ 从 $s = 0$ 处的 $n_0 = n(0)$ 下降到 $s = u$ 处的零。

设 $q = b w_0$，$f_0 = f(n_0)$，$I = \int_0^{n_0} f'(n)^2 \, dn$。

经分部积分并利用 $f'(n_0) = w_0$，

$$
\begin{aligned}
q H &= \int_0^{n_0} n \, |f''(n)| \, dn = f_0 - n_0 w_0, \\
q Y &= \int_0^{n_0} f(n) \, |f''(n)| \, dn = I - f_0 w_0, \\
q B &= \int_0^{n_0} n f'(n) \, |f''(n)| \, dn = \tfrac{1}{2} \left( I - n_0 w_0^2 \right) .
\end{aligned}
$$

由于 $e \, n = f'/|f''|$，我们还有 $q \int e \, n \, ds = \int_0^{n_0} f' \, dn = f_0$ 及 $q \int w \, e \, n \, ds = I$。

后两个积分之比为 $dY/dH = I/f_0$，因此

$$
\epsilon_{Y, H} = \frac{I}{f_0} \, \frac{f_0 - n_0 w_0}{I - f_0 w_0} ,
$$

当且仅当 $f_0^2 < n_0 I$ 时它小于一。

由于 $f_0 = \int_0^{n_0} f' \, dn$ 且 $f'$ 非常数，这正是柯西-施瓦茨不等式。

对于平均收入，$\epsilon_{\bar w, w_0} = \epsilon_{B, w_0} - \epsilon_{H, w_0}$，其值为

$$
1 - \frac{2 I}{I - n_0 w_0^2} + \frac{f_0}{f_0 - n_0 w_0} .
$$

设 $z = n_0 w_0/f_0 \in (0, 1)$ 为 $s = 0$ 处的劳动份额。

由柯西-施瓦茨不等式可知 $n_0 w_0^2 / I < z^2$，因此上式超过

$$
1 - \frac{2}{1 - z^2} + \frac{1}{1 - z} = \frac{z (1 - z)}{1 - z^2} = \frac{z}{1 + z} > 0 .
$$
```

在固定比例情形下，$f'$ 为常数，柯西-施瓦茨不等式取等号，从而 $\epsilon_{Y, H} = 1$，与卢卡斯的发现一致。

只要企业在一天中有部分时间关闭，无论 $\sigma$ 多小，线性溢价表都不能使单位工时产出或平均收入呈现顺周期特征。

但它能使 $\epsilon_{Y, H}$ 在较宽的正常时段工资范围内接近于一。

两班制溢价表与线性溢价表的不同之处在于，它在台阶之后是平坦的。

为了检验正是这一特征（而非跳跃本身）导致了萨金特与华莱士的结果，我们还研究了一个在 $s = 1/2$ 附近陡峭上升、随后趋于平坦的平滑溢价表：

$$
\phi(s) = 1 + \frac{0.5}{1 + e^{-\kappa (s - 1/2)}} .
$$ (co_step)

当 $\kappa \to \infty$ 时，它趋近于两班制溢价表，我们设 $\kappa = 20$。

为计算这些弹性，我们使用在关闭时刻 $u$ 附近加密的高斯-勒让德节点，因为 {eq}`co_edge` 表明 $e \, n$ 在该处变化剧烈。

```{code-cell} ipython3
nodes, weights = np.polynomial.legendre.leggauss(400)
nodes, weights = (nodes + 1) / 2, weights / 2


def choke_wage(σ, δ=δ):
    "Marginal product of labor at zero employment, for σ < 1."
    return (1 - δ)**(-σ / (1 - σ))


def discretize(w_0, σ, φ, φ_inverse, δ=δ):
    "Premiums and lengths of instants for an increasing schedule φ."
    u, p = 1.0, 1.0
    if σ < 1 and choke_wage(σ, δ) / w_0 < φ(1.0):
        u = φ_inverse(choke_wage(σ, δ) / w_0)     # closing time
        p = max(1.0, 1 / σ - 1)    # makes e * n smooth in the nodes near u
    s = u * (1 - nodes**p)
    return φ(s), u * p * nodes**(p - 1) * weights


def linear_schedule(w_0, σ, b=1.0, δ=δ):
    return discretize(w_0, σ, lambda s: 1 + b * s,
                      lambda x: (x - 1) / b, δ)


def φ_step(s, κ=20):
    return 1 + 0.5 / (1 + np.exp(-κ * (s - 0.5)))


def step_schedule(w_0, σ, κ=20, δ=δ):
    return discretize(w_0, σ, lambda s: φ_step(s, κ),
                      lambda x: 0.5 - np.log(0.5 / (x - 1) - 1) / κ, δ)
```

下图比较了当 $\sigma = 0.2$ 且 $b = 1$ 时这三种溢价表。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Three premium schedules, σ = 0.2
    name: fig-co-schedules
---
σ = 0.2
w_close = choke_wage(σ) / 1.5
w_grid = np.sort(np.concatenate([
    np.linspace(0.45, 0.99 * choke_wage(σ), 300),
    w_close * (1 + np.linspace(-0.05, 0.05, 400)),
    w_close * (1 - np.geomspace(1e-6, 0.1, 300))]))

two = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for w_0 in w_grid])
linear = np.array([daily_elasticities(w_0, σ, *linear_schedule(w_0, σ))
                   for w_0 in w_grid])
smooth = np.array([daily_elasticities(w_0, σ, *step_schedule(w_0, σ))
                   for w_0 in w_grid])
two[np.searchsorted(w_grid, w_close)] = np.nan     # break line at the jump

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for j, (ax, target) in enumerate(zip(axes, (1, 0))):
    ax.plot(w_grid, two[:, j], lw=2, label="two shifts")
    ax.plot(w_grid, linear[:, j], lw=2, label=r"$\phi(s) = 1 + s$")
    ax.plot(w_grid, smooth[:, j], lw=2, ls="--", label="smooth step")
    ax.axhline(target, color="0.5", lw=1, ls="--")
    ax.set_xlabel("$w_0$")
axes[0].set_ylabel(r"$\epsilon_{Y, H}$")
axes[1].set_ylabel(r"$\epsilon_{\bar w, w_0}$")
axes[1].set_ylim(-3, 1.2)
axes[0].legend()
plt.tight_layout()
plt.show()

holds = (smooth[:, 0] >= 1) & (smooth[:, 1] <= 0) & (smooth[:, 2] <= 0)
print("smooth step: all three inequalities hold for w_0 from "
      f"{w_grid[holds].min():.3f} to {w_grid[holds].max():.3f}")
```

在线性溢价表下，只要企业有部分时间关闭，$\epsilon_{Y, H}$ 在任何 $w_0$ 下都介于 0.96 和 1 之间。

此时弹性 $\epsilon_{\bar w, w_0}$ 约为二分之一，因此平均收入呈逆周期特征，但其变动幅度大约只有正常时段工资的一半。

在较低的 $w_0$ 下，企业全天运转，两个弹性都趋向其在单班模型中的值。

平滑台阶式溢价表与两班制溢价表一样满足这三个不等式，且也同样仅在一段狭窄的工资范围内才能满足。

在该范围内，企业恰好在溢价表的上方平坦部分处关闭，或刚开始全天运转，因此 $w_0$ 的小幅下降会在支付高溢价的时段新增大量劳动。

为了解卢卡斯的回归会得到什么结果，我们让 $w_0$ 在线性溢价表下波动，并将 $\log Y$ 和 $\log \bar w$ 对 $\log H$ 进行回归。

在这个实验中，我们选择使劳动份额大约为三分之二（与美国数据一致）的参数。

当 $\sigma = 1$ 时，劳动份额为 $1 - \delta$，因此我们设 $\delta = 1/3$。

当 $\sigma < 1$ 且企业在 $u < 1$ 时关闭，有 $\zeta(u) = 1$，由 {eq}`co_zeta` 可知时刻 $s$ 的劳动份额为

$$
\zeta(s) = \left[ \frac{\phi(s)}{\phi(u)} \right]^{1 - \sigma} ,
$$ (co_share_closing)

这与 $\delta$ 无关。

因此，只有当关闭时刻的溢价相对于一天中较早时刻的溢价较高时，劳动份额才会较低。

在线性溢价表下，关闭时刻一倍半的加班费将使劳动份额达到 0.83 或更高。

对于较低的 $\sigma$ 值，份额接近 $2/3$ 需要关闭时刻的溢价约为三。

因此我们设 $b = 4$，对于 $\sigma < 1$，从 $f'(0)/3$ 附近的区间中抽取 $w_0$，使企业在一天中大致的中间时刻关闭。

对于 $\sigma = 1$，企业永不关闭，$w_0$ 的尺度无关紧要。

```{code-cell} ipython3
rng = np.random.default_rng(1970)
draws = rng.uniform(0.31, 0.36, 200)
δ_r, b_r = 1 / 3, 4

print("   σ    log Y on log H    log w_bar on log H    mean labor share")
for σ in (0.1, 0.2, 0.4, 1):
    scale = choke_wage(σ, δ_r) if σ < 1 else 1
    data = np.array([
        daily_aggregates(w_0, σ, *linear_schedule(w_0, σ, b_r, δ_r), δ_r)
        for w_0 in scale * draws])
    Y, H, B = np.log(data.T)
    slope_Y = np.polyfit(H, Y, 1)[0]
    slope_w = np.polyfit(H, B - H, 1)[0]
    print(f"  {σ:.1f}{slope_Y:>14.2f}{slope_w:>20.2f}"
          f"{np.mean(np.exp(B - Y)):>22.2f}")
```

当 $\sigma$ 较低时，产出对工时的弹性高于 0.9，远高于劳动份额，尽管企业在每一时刻都面临劳动的边际报酬递减。

因此，即使在现实的劳动份额下，卢卡斯的第一个观测现象也会出现，但前提是关闭时刻的溢价大约为三，这远高于正常工资的一倍半。

他的第二个观测现象则并未出现。

第二列中的斜率为负，因此当工时上升时平均收入会下降，正如 {prf:ref}`co_prop_linear` 所说，这对于 $\sigma < 1$ 是必然的。

当 $\sigma = 1$ 时，产出的回归恢复出瞬时科布-道格拉斯函数的劳动指数。

这些结果将卢卡斯原本想要解释的两个观测现象区分开来。

较低的替代弹性与递增的溢价表相结合，可以解释在较宽工资范围内接近于一的产出弹性。

在我们的例子中，无周期性或顺周期的平均收入还要求溢价表在企业所新增的最后时段足够平坦。

在固定比例情形下，{eq}`co_lucas` 给出了多平坦的具体条件：$\eta(u) \leq 1/\xi - 1$。

## 应用

卢卡斯以及萨金特与华莱士研究的是劳动力市场的一侧。

溢价表 $\phi$ 和 $w_0$ 的波动都来自他们模型之外。

卢卡斯写道，更深入的分析"当然会深入溢价表 $\phi(s)$ 背后，去探讨劳动供给者的偏好函数"。

(co_hansen_sargent)=
### 一种均衡溢价

{cite:t}`HansenSargent1988` 在一个随机增长模型中提供了这样一种分析。

在本节中，$c_t$ 是消费，$A$ 是闲暇的权重，$\beta$ 是贴现因子。

一个家庭拥有一单位时间，在消费和闲暇上的效用为 $\log c_t + A \log \ell_t$。

它可以不工作、工作一个长度为 $h_1$ 的正常班，或者既工作正常班又工作长度为 $h_2$ 的加班。

遵循 {cite:t}`Rogerson1988` 和 {cite:t}`Hansen1985`，家庭通过就业彩票（employment lotteries）进行交易。

设 $n_{1t}$ 为从事正常班工作的人口比例，$n_{2t}$ 为同时从事加班的人口比例。

期望效用为

$$
\log c_t - a_1 (n_{1t} - n_{2t}) - a_2 n_{2t},
\qquad
a_1 = -A \log(1 - h_1),
\quad
a_2 = -A \log(1 - h_1 - h_2) .
$$ (co_hs_utility)

产出是两个班次上科布-道格拉斯函数之和，并乘以一个技术冲击 $z_t$：

$$
y_t = z_t k_t^{\alpha} \left\{ h_1 \left[ n_{1t} - \tfrac{d}{2} (n_{1t} - n_{1, t-1})^2 \right]^{1 - \alpha} + h_2 \, n_{2t}^{1 - \alpha} \right\} .
$$ (co_hs_output)

我们用 $\alpha$ 表示资本指数，他们则称之为 $\theta$。

乘以 $d$ 的那一项是调整正常班就业的成本。

加班工人本已受雇于正常班，因此调整加班是免费的。

在稳态下，调整成本为零，每个班次的工资都等于劳动一小时的边际产量，也等于边际替代率：

$$
w_1 = \frac{a_1 c}{h_1},
\qquad
w_2 = \frac{(a_2 - a_1) c}{h_2} .
$$

因此加班溢价为

$$
\frac{w_2}{w_1}
= \frac{h_1}{h_2} \,
\frac{\log(1 - h_1) - \log(1 - h_1 - h_2)}{-\log(1 - h_1)} ,
$$ (co_hs_premium)

它仅依赖于两个班次的长度。

该值超过一，因为闲暇的边际效用随闲暇减少而上升。

汉森与萨金特将 $h_1$ 和 $h_2$ 视为给定，因此他们的模型决定了溢价，但并未决定两个班次的长度。

他们设 $h_1 = 0.46$、$h_2 = 0.13$，对应一周 80 小时中 37 小时和 10 小时的两个班次。

下面的单元计算了在其参数取值下的稳态。

```{code-cell} ipython3
def overtime_premium(h_1, h_2):
    return ((np.log(1 - h_1) - np.log(1 - h_1 - h_2)) / h_2
            / (-np.log(1 - h_1) / h_1))


h_1, h_2 = 0.46, 0.13
α, A, β, δ_k = 0.36, 2, 0.99, 0.025      # δ_k is the depreciation rate

premium = overtime_premium(h_1, h_2)
ratio = premium**(-1 / α)                # n_2 / n_1, from marginal products
yk = (1 / β - 1 + δ_k) / α               # y / k, from the Euler equation
S = h_1 + h_2 * ratio**(1 - α)
n_1 = ((1 - α) * h_1 / (-A * np.log(1 - h_1))
       / (S * (1 - δ_k / yk)))           # straight-time labor supply
k = n_1 * (S / yk)**(1 / (1 - α))
w_1 = (1 - α) * (k / n_1)**α

print(f"k = {k:.4f},  n_1 = {n_1:.4f},  n_2 = {ratio * n_1:.4f}")
print(f"w_1 = {w_1:.4f},  w_2 = {premium * w_1:.4f},  "
      f"w_2 / w_1 = {premium:.2f}")
```

这些数字与汉森和萨金特所报告的均值在四位有效数字上一致。

他们任意设定了 $h_2$，并写道，他们"不费什么力气"就得到了他们试图解释的"一倍半"加班费。

当 $d = 0$ 时，两个班次的工资在每个日期都与 $c_t$ 成正比，因此溢价在时间上恒定，{prf:ref}`co_prop_cd` 适用：$n_{2t}$ 是 $n_{1t}$ 的一个常数倍数。

在美国数据中，加班就业的波动大于正常班就业，并且对产出的创新反应更快。

因此，汉森与萨金特设 $d > 0$，这使得正常班就业反应缓慢，而加班就业立即做出反应。

他们指出，即便如此，他们模型中的加班就业波动仍然小于数据中的波动。

在他们的模型中，与萨金特和华莱士的计算不同，技术冲击会使瞬时生产函数发生移动。

因此，即使瞬时函数是科布-道格拉斯形式，单位工时产出仍可能随工时上升。

### 加班与冲击的传播

{cite:t}`Hall1996` 利用该模型的一个版本研究了技术冲击如何随时间扩散。

他保留了两个班次、就业彩票以及每班科布-道格拉斯函数，加入了对政府采购的冲击，并以一个时序限制取代了调整成本。

企业在观察到第 $t$ 期的冲击之前选择 $n_{1t}$，而在观察到冲击之后选择 $n_{2t}$。

当技术出现意外改善时，企业起初只能通过增加加班来提高就业。

在下一期，企业提高正常班就业，而加班就业则部分回落到其稳态水平。

霍尔（Hall）用 1955 年至 1992 年美国季度数据通过最大似然估计了该模型。

他的点估计蕴含一个每周 34.7 小时的正常班和一个每周 12.2 小时的加班。

在这些估计值下，1% 的技术冲击在第一季度使产出提高 1.09%，在第二季度提高 1.48%。

霍尔将他的模型与 {cite:t}`BurnsideEichenbaumRebelo1993` 的劳动囤积模型（labor hoarding model）的一个版本进行了比较，该模型中企业在观察到冲击后调整工人的努力程度。

在该模型中，同样的冲击使产出先提高 1.20%，然后提高 1.37%。

产出增长的一阶自相关系数在加班模型中为 0.30，在努力模型中为 0.17，而在数据中为 0.42。

因此，加班模型比努力模型更能有力地传播冲击，而且它是用可测量的加班就业来实现这一点的，而努力是不可测量的。

霍尔报告称，在数据中加班就业的波动性是总就业的两倍多，而在他的模型中，加班就业的波动性与总就业几乎相同。

如果没有对 $n_{1t}$ 的单期限制，该模型将使 $n_{2t}$ 与 $n_{1t}$ 成正比，正如 {prf:ref}`co_prop_cd` 所说的那样。

霍尔省略了调整成本，以突出他的两个模型之间的对比，他指出，加入调整成本可以使加班就业的波动性超过总就业的两倍。

## 结语

卢卡斯的模型和豪特哈克的模型都将总生产函数与其下层运作的生产函数区分开来。

在豪特哈克的模型中，总量取决于各生产单元之间技术的分布。

在卢卡斯的模型中，总量取决于一天中各小时之间工资的分布。

当不同小时的工资不同时，产出对工时回归所得的弹性未必等于劳动份额。

当瞬时函数为科布-道格拉斯函数时，两者才相等。

萨金特与华莱士利用这一事实，从产出、资本和劳动的时间序列中了解替代弹性，而许多经济学家曾认为这些数据对该弹性并无信息量。

汉森与萨金特在给定两个班次长度的情况下，从偏好中推导出加班溢价；而霍尔则利用正常时段与加班之间的区别，解释了冲击是如何传播的。

## 练习

```{exercise}
:label: co_ex_schedule

本练习研究卢卡斯固定比例模型中的平均小时收入，其中 {eq}`co_fixed_share` 给出 $\bar w = c(u) / (u \phi(u))$。

1. 证明：仅当 $\phi(s) = \phi(1) s^\eta$（对某个 $\eta \geq 0$）时，$\bar w$ 对每一个 $u \in (0, 1]$ 都相同。
2. 证明：若 $\phi(s) = 1 + b s$（$b > 0$），则 $\bar w$ 随 $u$ 上升而下降。
3. 设当 $s < 1/2$ 时 $\phi(s) = 1$，当 $s \geq 1/2$ 时 $\phi(s) = 1.5$。假设 $w_0 = 2/3$，使企业在第二班的每一小时上利润恰为零，并愿意在任意 $u \in [1/2, 1]$ 处运营。证明 $\bar w$ 随 $u$ 上升而上升。
4. 对第 2 部分和第 3 部分中的溢价表（取 $b = 1$），以及取 $\kappa = 40$ 的平滑台阶表 {eq}`co_step`，绘制 $\bar w$ 对 $u$ 的图形。将结果与 {eq}`co_lucas` 联系起来。
```

```{solution-start} co_ex_schedule
:class: dropdown
```

以下是一种解法。

对于第 1 部分，设 $a(u) = c(u)/u$ 为平均溢价，并假设对所有 $u$ 都有 $a(u)/\phi(u) = \xi$。

由于 $c(u) = u a(u)$，我们有 $\phi(u) = c'(u) = a(u) + u a'(u)$。

代入 $\phi = a/\xi$，得 $u a'(u) / a(u) = 1/\xi - 1$，因此 $a$ 与 $u^\eta$ 成正比，其中 $\eta = 1/\xi - 1$，$\phi$ 亦然。

由于 $\phi$ 非递减，$a \leq \phi$，因此 $\xi \leq 1$ 且 $\eta \geq 0$。

对于第 2 部分，$c(u) = u + b u^2/2$，

$$
\bar w = \frac{1 + b u / 2}{1 + b u} = \frac{1}{2} \left( 1 + \frac{1}{1 + b u} \right) ,
$$

该式随 $u$ 递减。

对于第 3 部分，对于 $u \geq 1/2$，$c(u) = 1/2 + 1.5 (u - 1/2) = 1.5 u - 1/4$。

取 $w_0 = 1/1.5$，

$$
\bar w = \frac{w_0 c(u)}{u} = 1 - \frac{1}{6 u} ,
$$

该式从 $u = 1/2$ 处的 $2/3$ 上升到 $u = 1$ 处的 $5/6$。

对于第 4 部分：

```{code-cell} ipython3
u = np.linspace(0.01, 1, 1_000)
u_2 = u[u >= 0.5]


def step_cost(u, κ=40):
    "Integral of φ_step from 0 to u."
    return u + 0.5 / κ * (np.logaddexp(0, κ * (u - 0.5))
                          - np.logaddexp(0, -κ * 0.5))


fig, ax = plt.subplots()
ax.plot(u, (1 + u / 2) / (1 + u), lw=2, label=r"$\phi(s) = 1 + s$")
ax.plot(u_2, 1 - 1 / (6 * u_2), lw=2, label="two shifts, second shift open")
ax.plot(u, step_cost(u) / (u * φ_step(u, 40)), lw=2, ls="--",
        label="smooth step")
ax.set_xlabel("man-hours $u$")
ax.set_ylabel(r"average hourly earnings $\bar w$")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, fontsize=9)
plt.show()
```

根据 {eq}`co_lucas`，若 $\eta(u) < 1/\xi - 1$，则 $\bar w$ 随 $u$ 上升而上升。

在平滑溢价表陡峭上升之处，$\eta(u)$ 较大，$\bar w$ 下降。

在溢价表趋于平坦之处，$\eta(u)$ 接近零，$\bar w$ 上升，因为企业在 $w_0$ 几乎不变的情况下新增了溢价时段。

只有在上方的平坦部分，平均收入才呈顺周期特征。

在下方的平坦部分，所有时段都支付正常时段工资，$\xi$ 接近一，$\bar w$ 保持不变。

```{solution-end}
```

```{exercise}
:label: co_ex_half

考虑具有 CES 函数 {eq}`co_ces` 的两班制模型，其中 $k = 1$ 且 $\sigma < 1$。

设 $w_0$ 上升趋近使第二班关闭的值 $f'(0)/1.5$，使得第二班就业 $n_2$ 降至零，而第一班就业 $n_1$ 仍为正。

1. 推导出 {eq}`co_edge`。
2. 证明：若 $\sigma < 1/2$，则 $\epsilon_{\bar w, w_0} \to -\infty$，且 $\epsilon_{Y, H} \to f'(0) \, n_1 / y_1 > 1$，其中 $y_1 = f(n_1)$。
3. 证明：若 $\sigma > 1/2$，两个弹性都趋于它们在单班模型中的值。
4. 对 $\sigma = 0.3$ 和 $\sigma = 0.7$ 数值验证第 2 部分和第 3 部分中的极限。
```

```{solution-start} co_ex_half
:class: dropdown
```

以下是一种解法。

对于第 1 部分，{eq}`co_ces` 给出 $f'(n) = (1 - \delta)(f/n)^{1 + \rho}$，因此

$$
1 - \zeta = 1 - (1 - \delta) \left( \frac{f}{n} \right)^{\rho}
= 1 - \frac{(1 - \delta) n^{-\rho}}{\delta + (1 - \delta) n^{-\rho}}
= \frac{\delta n^\rho}{\delta n^\rho + 1 - \delta} .
$$

当 $n \to 0$ 且 $\rho > 0$ 时，该式近似为 $\delta n^\rho/(1 - \delta)$，而 $e \, n = \sigma n/(1 - \zeta)$ 给出 {eq}`co_edge`。

对于第 2 部分和第 3 部分，设 $r_i = e_i n_i$（$i = 1, 2$）。

对于等长的两个班次，

$$
\epsilon_{Y, H} = \frac{w_0 r_1 + 1.5 w_0 r_2}{r_1 + r_2} \, \frac{n_1 + n_2}{y_1 + y_2},
\qquad
\epsilon_{\bar w, w_0} = 1 + \frac{r_1 + r_2}{n_1 + n_2} - \frac{r_1 + 1.5 r_2}{n_1 + 1.5 n_2} .
$$

若 $\sigma < 1/2$，则 $n_2 \to 0$，$r_2 \to \infty$，而 $r_1$ 保持有限。

因此 $\epsilon_{Y, H} \to 1.5 w_0 \, n_1/y_1 = f'(0) \, n_1/y_1$。

由于 $f$ 严格凹且 $f(0) = 0$，$y_1 < f'(0) n_1$，该极限超过一。

$\epsilon_{\bar w, w_0}$ 中 $r_2$ 的系数趋于 $(1 - 1.5)/n_1 < 0$，因此 $\epsilon_{\bar w, w_0} \to -\infty$。

若 $\sigma > 1/2$，则 $n_2 \to 0$，$r_2 \to 0$。

极限为 $\epsilon_{Y, H} \to w_0 n_1/y_1$（即第一班的劳动份额），以及 $\epsilon_{\bar w, w_0} \to 1$。

对于第 4 部分：

```{code-cell} ipython3
for σ in (0.3, 0.7):
    f_prime_0 = choke_wage(σ)
    w_close = f_prime_0 / 1.5
    n_1 = employment(w_close, σ)
    productivity = output(n_1, σ) / n_1
    print(f"σ = {σ}: f'(0) n_1 / y_1 = {f_prime_0 / productivity:.3f}, "
          f"first-shift labor share = {w_close / productivity:.3f}")
    for gap in (1e-1, 1e-3, 1e-6, 1e-9):
        a, b, *_ = daily_elasticities(w_close * (1 - gap), σ, φ_2, m_2)
        print(f"   w_0 below closing by {gap:.0e}: "
              f"ε(Y,H) = {a:.3f},  ε(w_bar) = {b:.3g}")
```

```{solution-end}
```

```{exercise}
:label: co_ex_premium

本练习从 {ref}`co_hansen_sargent` 中的偏好推导出一个连续的溢价表。

设一个工作到一天中时刻 $x$ 的人拥有闲暇 $1 - x$，效用为 $\log c + A \log(1 - x)$，并假设所有在时刻 $s$ 工作的人也在此前所有时刻工作过。

设 $n(s)$ 为时刻 $s$ 在职人员的比例，其中 $n$ 非递增，且当 $s \to 1$ 时 $n(s) \to 0$ 的速度足够快。

1. 证明期望效用为 $\log c - A \int_0^1 \frac{n(s)}{1 - s} \, ds$。
2. 证明：一个将 $w(s)$ 视为给定的家庭，只有当每个时刻都满足 $w(s) = A c/(1 - s)$（即 $\phi(s) = 1/(1 - s)$）时，才会选择一个严格递减、取值介于零和一之间的 $n(s)$。
3. 将此溢价表在长度为 $h_1$ 的第一班和长度为 $h_2$ 的第二班上分别取平均，证明两者均值之比为 {eq}`co_hs_premium`。
4. 对 $h_1 \in \{0.40, 0.46, 0.50\}$ 和 $h_2 \in \{0.05, 0.13, 0.20\}$ 计算 {eq}`co_hs_premium`。求出当 $h_2 \to 0$ 时的极限，并解释为何它超过一。
```

```{solution-start} co_ex_premium
:class: dropdown
```

以下是一种解法。

对于第 1 部分，在 $s$ 到 $s + ds$ 之间停止工作的人口比例为 $-dn(s)$，其工作的负效用为 $-A \log(1 - s)$。

经分部积分，由于 $\log 1 = 0$ 且当 $s \to 1$ 时 $n(s) \log(1 - s) \to 0$，边界项消失，

$$
\int_0^1 \bigl[ -A \log(1 - s) \bigr] \bigl( -dn(s) \bigr)
= A \int_0^1 \frac{n(s)}{1 - s} \, ds .
$$

对于第 2 部分，一个工作到 $x$（而非完全不工作）的人所增加的期望效用为

$$
W(x) = \int_0^x \left[ \frac{w(s)}{c} - \frac{A}{1 - s} \right] ds .
$$

若 $n$ 严格递减，则在每个 $x$ 附近都有人停止工作，因此家庭必须在所有停止时间之间保持无差异。

于是对每个 $x$ 都有 $W(x) = 0$，求导得 $w(s) = A c/(1 - s)$。

设 $w_0 = A c$，即得 $\phi(s) = 1/(1 - s)$。

对于第 3 部分，$\int_0^{h_1} \frac{ds}{1 - s} = -\log(1 - h_1)$，$\int_{h_1}^{h_1 + h_2} \frac{ds}{1 - s} = \log(1 - h_1) - \log(1 - h_1 - h_2)$。

将每项除以其所在班次的长度并取比值，即得 {eq}`co_hs_premium`。

对于两个不可分割的班次，$n$ 在每个班次内均为常数，因此只能确定每个班次上的平均工资。

对于第 4 部分：

```{code-cell} ipython3
print("  h_1    h_2=0.05   h_2=0.13   h_2=0.20   h_2 → 0")
for h_1 in (0.40, 0.46, 0.50):
    row = [overtime_premium(h_1, h_2) for h_2 in (0.05, 0.13, 0.20)]
    limit = h_1 / ((1 - h_1) * -np.log(1 - h_1))
    print(f"  {h_1:.2f}" + "".join(f"{x:>11.2f}" for x in row)
          + f"{limit:>10.2f}")
```

当 $h_2 \to 0$ 时，第二班的均值趋于 $\phi(h_1) = 1/(1 - h_1)$，该比值趋于

$$
\frac{h_1}{-(1 - h_1) \log(1 - h_1)} .
$$

这一极限超过一，因为 $\phi$ 是递增的，所以它在第一班结束时的值超过它在该班上的平均值。

```{solution-end}
```