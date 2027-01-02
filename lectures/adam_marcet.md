---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
translation:
  title: 内部理性与不完全的市场知识
  headings:
    Overview: 概述
    Two probability spaces: 两个概率空间
    The economy: 该经济体
    Marginal investors and iterated expectations: 边际投资者与迭代期望
    Marginal investors and iterated expectations::A Harrison–Kreps illustration: 一个 Harrison-Kreps 说明
    Bayesian rational expectations equilibrium: 贝叶斯理性预期均衡
    Bayesian rational expectations equilibrium::The representative investor: 代表性投资者
    Harrison–Kreps investors who do not know $\bar p$: 不知道 $\bar p$ 的 Harrison-Kreps 投资者
    Beliefs near rational expectations: 接近理性预期的信念
    Beliefs near rational expectations::The rational expectations benchmark: 理性预期基准
    Beliefs near rational expectations::Subjective beliefs: 主观信念
    Beliefs near rational expectations::Equilibrium price: 均衡价格
    Beliefs near rational expectations::A self-referential system: 一个自我指涉的系统
    Beliefs near rational expectations::Local stability of constant-gain learning: 常增益学习的局部稳定性
    Sensitivity of Bayesian REE prices to priors: 贝叶斯 REE 价格对先验的敏感性
    The two equilibrium concepts compared: 两种均衡概念的比较
    Applications: 应用
    Applications::Stock market volatility: 股市波动
    Applications::Expected capital gains: 预期资本利得
    Relation to other equilibrium concepts: 与其他均衡概念的关系
    Exercises: 练习
---

(adam_marcet)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 内部理性与不完全的市场知识

```{index} single: Models; Internal Rationality
```

```{contents} Contents
:depth: 2
```

## 概述

本节前面的讲座都赋予投资者对均衡定价函数的知识。

* 在 {doc}`markov_asset` 中，代表性投资者知道将马尔可夫状态 $X_t$ 映射到价格-股息比率 $v(X_t)$ 的函数 $v$。
* 在 {doc}`harrison_kreps` 中，每种类型的投资者都知道将马尔可夫状态 $s$ 映射到资产价格的函数 $\bar p(s)$，尽管这两种类型对 $s$ 的转移矩阵持有不同意见。
* 在 {doc}`morris_learn` 中，投资者学习关于股息过程的知识，每个人都知道将股息历史映射到价格的函数。

在这些模型中的每一个里，看到状态的投资者都可以在市场开盘前计算出价格。

价格不携带任何状态尚未携带的信息。

{cite:t}`AdamMarcet2011` 放弃了投资者知道定价函数这一假设。

他们的投资者在关于价格和股息联合过程的主观概率测度下最大化期望效用。

Adam 和 Marcet 将这样的投资者称为**内部理性的**。

如果投资者的主观测度等于价格和股息的客观分布，则称该投资者为**外部理性的**。

理性预期均衡（REE）模型同时假设这两种理性。

Adam 和 Marcet 探讨了仅凭内部理性对资产价格意味着什么，以及投资者还需要哪些额外知识，内部理性才能得出理性预期定价函数。

他们的答案是：

* 内部理性，加上对市场出清条件的共同知识，并不能确定投资者对未来价格的信念
* 要推导出定价函数，投资者必须知道在每个未来日期和历史中谁将是边际投资者，并且必须知道该投资者的贴现因子和信念
* 当投资者的同质性不是共同知识时，内部理性的投资者可以持有任意接近理性预期信念的价格信念，而他们的后验均值随后遵循 {cite:t}`AdamMarcetNicolini2016` 用来解释股市波动的那类学习方程
* 在贝叶斯理性预期均衡中，对股息增长先验概率进行任意小的重新分配，都可能使价格上升任意大的幅度

Adam 和 Marcet 用他们的框架来判断，在他们经济体的适应性学习模型中，应该使用哪个定价方程。

在理性预期下，一步超前定价方程 $P_t = \delta E_t(P_{t+1} + D_{t+1})$ 与现值方程 $P_t = E_t \sum_{j \geq 1} \delta^j D_{t+j}$ 是等价的。

适应性学习模型将这两个方程之一中的 $E_t$ 替换为主观期望，而这种选择会改变均衡价格。

{cite:t}`AdamMarcetNicolini2016` 将主观期望代入一步超前方程，发现学习对价格有很大影响；{cite:t}`Timmermann1996` 将其代入现值方程，发现影响要小得多。

Adam 和 Marcet 证明，内部理性、风险中性的投资者按一步超前方程定价，因此对下一期价格的信念会影响均衡价格，而价格不必等于投资者对股息贴现总和的预期。

本讲座描述了 {cite:t}`AdamMarcet2011` 的逻辑结构。

随后描述两个应用：{cite:t}`AdamMarcetNicolini2016` 使用该框架解释股市波动，而 {cite:t}`AdamMarcetBeutel2017` 使用它来解释有关预期资本利得的调查数据。

本讲座建立在以下内容之上

* {doc}`markov_asset`
* {doc}`harrison_kreps`
* {doc}`morris_learn`
* {doc}`ls_learning`

我们使用以下导入。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
```

## 两个概率空间

设 $D_t$ 表示 $t$ 期的股息，$P_t$ 表示一棵树在 $t$ 期的除息价格。

设 $\Omega_D$ 为股息无穷序列的集合，$\Omega_P$ 为价格无穷序列的集合。

Adam 和 Marcet 赋予投资者 $i$ 一个在以下空间上的概率测度 $\mathbb{P}^i$

$$
\Omega = \Omega_P \times \Omega_D .
$$ (am_omega)

测度 $\mathbb{P}^i$ 为任意有限日期集合上的价格和股息赋予联合概率。

它可以编码关于价格和股息统计模型参数的先验，因此它可以描述一个对两者都进行学习的投资者。

投资者选择消费 $C_t^i$ 和持股量 $S_t^i$，作为价格和股息历史 $\omega^t = (P^t, D^t)$ 的函数。

投资者以价格为条件，因为价格进入了预算约束，并且因为投资者将价格视为超出投资者控制范围的随机变量。

标准表述对信念施加了进一步的限制。

它仅给予投资者关于 $\Omega_D$ 的概率信念，加上一列函数

$$
\mathcal{P}_t : \Omega_D^t \to \mathbb{R}_+
$$ (am_price_function)

的知识，它将每个股息历史 $D^t$ 映射到价格 $P_t = \mathcal{P}_t(D^t)$。

对 $\mathcal{P}_t$ 的知识使价格历史变得多余，因此投资者从状态中剔除价格不会有任何损失。

在这种表述下，投资者所相信的 $(P^t, D^t)$ 的联合分布是奇异的：其所有质量都集中在 $\mathcal{P}_t$ 的图像上。

持有这种奇异性信念的投资者知道市场在每个股息历史之后将设定何种价格。

学术经济学家研究许多资产定价模型，这些模型隐含不同的函数 $\mathcal{P}_t$。

Adam 和 Marcet 研究对 $\mathcal{P}_t$ 的不确定程度与经济学家相当的投资者。

这样的投资者持有一个不含奇异性的测度 $\mathbb{P}^i$。

## 该经济体

该经济体有 $I$ 种无限存活、风险中性的投资者，每种类型的质量为一个单位。

类型 $i$ 具有贴现因子 $\delta^i$ 和偏好

$$
E_0^{\mathbb{P}^i} \sum_{t=0}^\infty (\delta^i)^t C_t^i .
$$ (am_utility)

每种类型最初持有一棵树的 $1/I$ 份额。

一份股份支付股息 $D_t$，并以除息价格 $P_t$ 交易。

投资者 $i$ 面临预算约束

$$
C_t^i + P_t S_t^i \leq (P_t + D_t) S_{t-1}^i + \xi
$$ (am_budget)

以及持股限制

$$
0 \leq S_t^i \leq \bar S ,
$$ (am_limits)

其中 $\xi$ 是一个足够大的禀赋，使消费保持为正，且 $1 < \bar S < \infty$。

下限禁止卖空。

上限限制了杠杆，有助于确保风险中性投资者的问题存在最大值。

将正概率赋予持续高于 $\delta^{-1}$ 的价格增长的信念会带来无限的期望效用，因此 Adam 和 Marcet 假设 $E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1})$ 是有限的，并且存在一个最大值。

他们的附录 A.1 通过对效用函数设定上界来保证最大值的存在；在有界效用函数下的一阶条件，随着上界的升高而逼近线性效用下的一阶条件。

```{prf:definition} 内部理性
:label: am_def_ir

如果投资者 $i$ 选择函数 $(C_t^i, S_t^i) : \Omega^t \to \mathbb{R}^2$ 以在给定测度 $\mathbb{P}^i$ 的条件下，最大化满足 {eq}`am_budget` 和 {eq}`am_limits` 约束下的 {eq}`am_utility`，则称投资者 $i$ 是**内部理性的**。
```

该目标是线性的，且可行集是凸的。

在最优点处，对几乎每一个历史 $\omega^t$ 都成立以下必要条件之一：

$$
\begin{aligned}
P_t &< \delta^i E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1}) & \text{且} \quad S_t^i &= \bar S, \\
P_t &= \delta^i E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1}) & \text{且} \quad S_t^i &\in [0, \bar S], \\
P_t &> \delta^i E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1}) & \text{且} \quad S_t^i &= 0 .
\end{aligned}
$$ (am_foc)

条件 {eq}`am_foc` 涉及今天的价格以及明天的预期价格和股息。

内部理性的投资者只需要将一期的预期回报与 $1/\delta^i$ 进行比较。

投资者不需要将 $P_t$ 与贴现的预期股息总和进行比较。

当预期价格会充分上涨时，投资者会尽其限制所允许地购买尽可能多的股份，而当 $\delta^i E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1}) < P_t$ 时就会卖出全部股份，就像 {doc}`harrison_kreps` 中的投机者一样。

由于 $\bar S > 1$，上限在均衡中永远不会约束，而最看重该资产的投资者会持有全部资产。

因此市场出清意味着

$$
P_t = \max_{i} \; \delta^i E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1}) .
$$ (am_price_max)

方程 {eq}`am_price_max` 与 Harrison-Kreps 定价方程形式相同。

区别在于一点：这里 $E_t^{\mathbb{P}^i}$ 不仅以股息历史为条件，也以价格历史为条件，并且 $\mathbb{P}^i$ 不必意味着 $P_{t+1}$ 是 $D^{t+1}$ 的已知函数。

因为 $E_t^{\mathbb{P}^i}$ 以 $P_t$ 为条件，价格同时出现在 {eq}`am_price_max` 的两端，均衡价格是一个不动点。

Adam 和 Marcet 假设这个不动点存在且唯一。

设 $\mathbb{P}_D$ 为股息序列的客观概率测度。

```{prf:definition} 内部理性预期均衡
:label: am_def_iree

**内部理性预期均衡**（IREE）由价格函数 $\mathcal{P}_t : \Omega_D^t \to \mathbb{R}_+$、选择 $\{C_t^i, S_t^i\}$ 和测度 $\mathbb{P}^i$ 组成，满足

1. 每个投资者都是内部理性的，且
2. 在价格 $P_t = \mathcal{P}_t(D^t)$ 下，对所有 $t$，市场几乎处处（$\mathbb{P}_D$-几乎必然）出清。
```

IREE 中的均衡价格是股息历史的函数。

因此价格和股息的客观联合分布是奇异的。

投资者的主观分布不必如此。

IREE 允许投资者的测度 $\mathbb{P}^i$ 与价格和股息的客观分布不同。

在对基本面有异质信念的阿罗-德布鲁经济中，在每个日期和历史中交付的每一种商品都是一种独立的商品，代理人在零期就观察到其价格，因此代理人知道函数 {eq}`am_price_function`。

Adam 和 Marcet 的经济体仅对这棵树存在一个现货市场，因此投资者不观察这个函数。

## 边际投资者与迭代期望

Adam 和 Marcet 探讨：一个知道客观分布具有奇异性的内部理性投资者，能否推断出奇异性所在的位置。

他们的答案是否定的，即使每个投资者都知道定价方程 {eq}`am_price_max`。

设 $m_t : \Omega_D^t \to \{1, \ldots, I\}$ 将每个股息历史分配给在 $t$ 期为边际投资者的类型：

$$
m_t = \arg\max_i \; \delta^i E_t^{\mathbb{P}^i}(P_{t+1} + D_{t+1}),
$$ (am_marginal)

其中平局的情况归属于指数最小的类型，因此

$$
P_t = \delta^{m_t} E_t^{\mathbb{P}^{m_t}}(P_{t+1} + D_{t+1}) .
$$ (am_price_marginal)

假设 {eq}`am_price_marginal` 是共同知识。

那么每个投资者都可以将其向前迭代 $T$ 次：

$$
\begin{aligned}
P_t = {} & \delta^{m_t} E_t^{\mathbb{P}^{m_t}} D_{t+1} \\
& + \delta^{m_t} E_t^{\mathbb{P}^{m_t}} \left[ \delta^{m_{t+1}} E_{t+1}^{\mathbb{P}^{m_{t+1}}} D_{t+2} \right] \\
& + \cdots \\
& + \delta^{m_t} E_t^{\mathbb{P}^{m_t}} \left[ \delta^{m_{t+1}} E_{t+1}^{\mathbb{P}^{m_{t+1}}} \cdots \delta^{m_{t+T}} E_{t+T}^{\mathbb{P}^{m_{t+T}}} (P_{t+T+1} + D_{t+T+1}) \right] .
\end{aligned}
$$ (am_iterate)

{eq}`am_iterate` 的右边涉及未来边际投资者的股息期望的期望，以及他们对终端价格的期望的期望。

当 $m_t$ 在所有日期都是同一个投资者时，投资者可以应用迭代期望法则，将每个嵌套期望折叠为单一测度下的单一期望。

当 $m_t$ 变化，且该投资者相信其他投资者的测度与自己不同时，这些嵌套期望是在不同的测度下取的，迭代期望法则并不适用。

此时投资者自己对股息的信念并不能约束该投资者对价格的信念。

一个投资者可以相信未来股息的贴现总和很低，同时也相信未来价格会很高。

该投资者只需相信未来的边际投资者会更乐观即可。

{cite:t}`AllenMorrisShin2006` 在一个具有私有信息的模型中提出了关于高阶期望的相关观点。

### 一个 Harrison-Kreps 说明

在 {doc}`harrison_kreps` 的经济体中，迭代期望法则失效。

我们将 {doc}`harrison_kreps` 中称为 $\beta$ 的贴现因子写为 $\delta$，将其类型 $a$ 和 $b$ 标记为类型 $1$ 和 $2$，并将它所称的转移矩阵 $P_a$ 和 $P_b$ 写为 $Q_1$ 和 $Q_2$。

股息 $d_t \in \{0, 1\}$ 遵循一个马尔可夫链。

类型 1 的投资者相信股息状态的转移矩阵是 $Q_1$，类型 2 的投资者相信是 $Q_2$。

两种类型都知道满足以下方程的定价函数 $\bar p(s)$

$$
\bar p(s) = \delta \max\{ Q_1(s, \cdot)(\bar p + d), \; Q_2(s, \cdot)(\bar p + d) \} .
$$

下一个代码单元计算 $\bar p$、每个状态下边际类型的身份，以及每种类型对股息贴现总和的预期 $\delta (I - \delta Q_i)^{-1} Q_i d$。

```{code-cell} ipython3
δ_hk = 0.75
d = np.array([0.0, 1.0])
Q_1 = np.array([[1/2, 1/2],
                [2/3, 1/3]])
Q_2 = np.array([[2/3, 1/3],
                [1/4, 3/4]])

def fundamental(P, δ=δ_hk, d=d):
    "Expected discounted sum of dividends under transition matrix P."
    return δ * np.linalg.solve(np.eye(2) - δ * P, P @ d)

def hk_price(Ps, δ=δ_hk, d=d, tol=1e-12):
    "Iterate on the Harrison-Kreps pricing equation."
    p = np.zeros(2)
    while True:
        p_new = δ * np.max([P @ (p + d) for P in Ps], axis=0)
        if np.max(np.abs(p_new - p)) < tol:
            return p_new
        p = p_new

p_bar = hk_price([Q_1, Q_2])
marginal = np.argmax([P @ (p_bar + d) for P in (Q_1, Q_2)], axis=0)

print("discounted dividends, type 1:", fundamental(Q_1).round(3))
print("discounted dividends, type 2:", fundamental(Q_2).round(3))
print("equilibrium price p_bar:     ", p_bar.round(3))
print("marginal type by state:      ", np.array(['1', '2'])[marginal])
```

在状态 $0$ 中类型 1 是边际投资者，而在状态 $1$ 中类型 2 是边际投资者。

在这两种状态下，价格都超过了各自类型对股息贴现总和的预期。

这一差距就是 Harrison-Kreps 投机溢价。

每种类型都预期在未来某个状态下，卖给信念与自己不同的另一种类型；当 $I = 2$ 时，{eq}`am_iterate` 的右边包含这些嵌套期望。

Harrison 和 Kreps 假设两种类型都知道 $\bar p$。

要计算 $\bar p$，投资者必须知道两个转移矩阵和贴现因子，必须知道在每个状态下价格等于两种类型估值中较大的那一个，并且必须排除泡沫。

从 $p = 0$ 开始迭代该方程，会选出没有泡沫的解。

Adam 和 Marcet 在下一节中以假设 1-3 的形式，针对一般经济体阐述了这种知识。

## 贝叶斯理性预期均衡

```{prf:definition} 贝叶斯理性预期均衡
:label: am_def_bree

**贝叶斯理性预期均衡**是一种 IREE，其中每个投资者的信念都与均衡价格函数一致：

$$
\mathbb{P}^i \left( P_t = \mathcal{P}_t(D^t) \mid D^t \right) = 1
$$

对所有 $t$、$\omega$ 和 $i$ 均成立。
```

"贝叶斯"一词指的是对股息过程的不完全知识：投资者可能对股息运动规律的参数不确定，并通过贝叶斯法则更新他们的信念。

当投资者了解股息过程时，贝叶斯 REE 就是一个普通的 REE。

Adam 和 Marcet 给出了三个充分条件，使 IREE 成为贝叶斯 REE。

**假设 1。** 对所有 $t$ 和 $\omega$，投资者都知道 {eq}`am_price_marginal`，并且这是共同知识。

在假设 1 下，投资者可以迭代 {eq}`am_price_marginal` 以得到 {eq}`am_iterate`。

投资者不能迭代自己的一阶条件 {eq}`am_foc`，因为这些条件并不总是以等式形式成立。

**假设 2。** 以下是共同知识：

$$
\lim_{T \to \infty} \delta^{m_t} E_t^{\mathbb{P}^{m_t}} \left[ \delta^{m_{t+1}} E_{t+1}^{\mathbb{P}^{m_{t+1}}} \cdots \delta^{m_{t+T}} E_{t+T}^{\mathbb{P}^{m_{t+T}}} P_{t+T+1} \right] = 0 .
$$

假设 2 是一个无泡沫条件。

对于单一投资者类型的情形，它简化为熟悉的条件 $\lim_{T\to\infty} E_t^{\mathbb{P}} \delta^T P_{t+T} = 0$。

它同样是关于市场如何对资产定价的知识；它并不来自优化行为本身。

在假设 1 和 2 下，令 {eq}`am_iterate` 中 $T \to \infty$，得到

$$
P_t = \delta^{m_t} E_t^{\mathbb{P}^{m_t}} D_{t+1}
+ \delta^{m_t} E_t^{\mathbb{P}^{m_t}} \left[ \delta^{m_{t+1}} E_{t+1}^{\mathbb{P}^{m_{t+1}}} D_{t+2} \right]
+ \cdots .
$$ (am_nested_sum)

仅凭 {eq}`am_nested_sum`，投资者无法为每个股息历史对应一个单一的价格。

要评估其右边，投资者需要知道在每个历史之后谁将成为边际投资者，以及该投资者的贴现因子和信念是什么。

由此产生的价格信念也必须在客观上是正确的，因此投资者必须使用均衡的边际投资者分配规则。

**假设 3。** 所有投资者都知道所有 $t$ 的均衡函数 $m_t : \Omega_D^t \to \{1, \ldots, I\}$，以及所有投资者的贴现因子 $\delta^i$ 和测度 $\mathbb{P}^i$。

在假设 1-3 下，IREE 是贝叶斯 REE。

{cite:t}`BrayKreps1987` 曾指出，投资者需要对市场了解多少才能产生贝叶斯 REE 尚不清楚；假设 3 说明了他们需要知道多少。

### 代表性投资者

施加假设 1-3 的通常方法，是研究一个持有无泡沫信念的代表性投资者。

Adam 和 Marcet 描述了这种表述所假设的内容：

> 如果代表性代理人知道自己在所有时期和所有情形下都是边际投资者，那么她的一阶条件在所有时期都以等式成立。此时她就可以对其进行迭代，并通过对自己的信念应用迭代期望法则来评估未来的期望。

当 $m_t \equiv i$ 时，{eq}`am_nested_sum` 变为

$$
P_t = E_t^{\mathbb{P}^i} \sum_{j=1}^\infty \delta^j D_{t+j} .
$$ (am_present_value)

这就是 {doc}`markov_asset` 中的风险中性定价公式。

使用 {eq}`am_present_value` 的投资者知道自己在每个日期和历史中都是边际投资者。

这种知识是假设 3 的一种形式。

代表性投资者模型中价格与股息贴现预期总和之间的相等关系，来自于这种知识和无泡沫条件，而不是来自内部理性本身。

(am_hk_learning)=
## 不知道 $\bar p$ 的 Harrison-Kreps 投资者

现在我们从 Harrison-Kreps 经济体中去掉投资者知道 $\bar p$ 的假设。

每种类型都保留其对股息状态的转移矩阵 $Q_1$ 或 $Q_2$。

类型 $i$ 持有一个预测 $q_i(s')$，用于预测当状态下一次等于 $s'$ 时市场将设定的价格。

类型 $i$ 将状态 $s$ 下一份股份的价值评估为 $\delta Q_i(s, \cdot)(q_i + d)$，而市场设定较大的估值：

$$
P_t = \delta \max_i \; Q_i(s_t, \cdot)(q_i + d) .
$$ (am_hk_learn_price)

在观察到状态 $s_t$ 下的价格 $P_t$ 之后，每种类型都会修正它对该状态的预测：

$$
q_i(s_t) \leftarrow q_i(s_t) + g \left( P_t - q_i(s_t) \right) ,
$$ (am_hk_learn_update)

其中**增益** $g \in (0, 1)$ 是赋予最新观测值的权重。

投资者所感知的模型将 Harrison-Kreps 均衡——每个状态下的恒定价格——作为一种特例包含在内：他们相信每个状态下的价格都在某个特定于该状态的均值附近波动。

他们不知道哪个价格对应哪个状态。

常增益更新 {eq}`am_hk_learn_update` 是这样一种投资者的稳态卡尔曼滤波：该投资者相信每个状态下的价格等于该状态特定的均值加上噪声。

该投资者还相信这个均值像随机游走一样漂移，每次访问该状态时都移动一步。

投资者在 $t$ 期使用观测 $P_t$ 之前形成的预测进行定价；在这种具有一期信息滞后的情形下（Adam、Marcet 和 Nicolini 也采用了这种设定），该经济体是一个 IREE。

与这些预测每个马尔可夫状态价格水平的投资者不同，下一节中的近理性投资者预测的是价格的增长率。

初始预测 $q_i$ 是价格信念，股息信念并不对其加以限制。

下面的设定中，类型 1 一开始预测两种状态下价格均为 3（高于 $\bar p$），而类型 2 的初始预测为 0.5。

Harrison 和 Kreps 没有指定客观转移矩阵；我们从 $Q_1$ 和 $Q_2$ 的平均值中抽取状态。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Harrison–Kreps prices under learning
    name: fig-am-hk-learning
---
def hk_learning(q_1, q_2, g, T=400, seed=0):
    "Simulate the Harrison-Kreps economy with price forecasts q_1, q_2."
    rng = np.random.default_rng(seed)
    Q_obj = (Q_1 + Q_2) / 2
    q = [np.array(q_1, dtype=float), np.array(q_2, dtype=float)]
    s = 0
    states, prices, marg = np.empty(T, int), np.empty(T), np.empty(T, int)
    q_path = np.empty((T, 2, 2))
    for t in range(T):
        values = [δ_hk * Q[s] @ (q_i + d) for Q, q_i in zip((Q_1, Q_2), q)]
        states[t], prices[t], marg[t] = s, max(values), np.argmax(values)
        for q_i in q:
            q_i[s] += g * (prices[t] - q_i[s])
        q_path[t] = q
        s = rng.choice(2, p=Q_obj[s])
    return states, prices, marg, q_path

states, prices, marg, q_path = hk_learning([3.0, 3.0], [0.5, 0.5], g=0.1)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(prices, lw=2, label='price $P_t$')
axes[0].plot(p_bar[states], 'k--', lw=1, label=r'$\bar p(s_t)$')
axes[0].set_ylabel('price')
axes[0].legend()
for i, name in enumerate(['1', '2']):
    axes[1].plot(q_path[:, i, 1], lw=2, label=f'$q_{name}(1)$')
axes[1].axhline(p_bar[1], color='k', ls='--', lw=1, label=r'$\bar p(1)$')
axes[1].set_ylabel('forecast of price in state 1')
axes[1].set_xlabel('period')
axes[1].legend()
plt.tight_layout()
plt.show()

hk_marginal = marginal[states]
early = slice(0, 20)
types = np.array(['1', '2'])
print("marginal types in state 1, periods 0-19:",
      sorted(set(types[marg[early][states[early] == 1]].tolist())))
print("HK marginal type in state 1:", types[marginal[1]])
print("share of periods with HK marginal type, last 200:",
      np.mean(marg[-200:] == hk_marginal[-200:]))
```

在早期阶段，类型 1 不仅在状态 0 中，而且在状态 1 中也是边际投资者，因为它预期高价格。

在 Harrison-Kreps 均衡中，类型 2 在状态 1 中是边际投资者。

决定哪种类型是边际投资者的是价格信念，而不仅仅是股息信念。

随着数据的累积，$q_1$ 和 $q_2$ 收敛到 $\bar p$。

两种类型根据相同的价格进行更新，因此 {eq}`am_hk_learn_update` 使 $q_1(s) - q_2(s)$ 在每次访问状态 $s$ 时按因子 $1 - g$ 收缩。

随着 $q_1 - q_2 \to 0$，状态 $s$ 下的价格趋近于 $(\mathcal{H} q)(s)$，其中 $q$ 是预测的共同极限，$\mathcal{H}$ 是 $\bar p$ 方程右边的 Harrison-Kreps 算子。

每次更新都使 $q(s)$ 向 $(\mathcal{H} q)(s)$ 移动一个比例 $g$ 的距离。

$\mathcal{H}$ 是模为 $\delta$ 的压缩映射，并且两种状态都会反复出现，因此 $q$ 收敛到不动点 $\bar p$。

在这个经济体中，投资者学到了 Harrison 和 Kreps 假设他们已知的定价函数。

## 接近理性预期的信念

Adam 和 Marcet 构造了一个 IREE，在其中投资者的信念与理性预期信念只有微小的差别。

所有投资者共享贴现因子 $\delta$ 和测度 $\mathbb{P}$，但这种同质性并非共同知识。

如果同质性、股息过程和无泡沫条件都是共同知识，内部理性将会得出 REE：每个投资者都会知道每个投资者在每个日期都是边际投资者，如 {eq}`am_present_value` 所示。

由于这不是共同知识，没有一个投资者可以推断出定价函数，而每个投资者都可以持有股息信念无法限定的价格信念。

投资者不能把自己的一阶条件迭代成现值公式，因为持股限制使得这些条件可能以不等式形式成立。

### 理性预期基准

股息按以下方式增长

$$
\frac{D_t}{D_{t-1}} = a \varepsilon_t , \qquad \log \varepsilon_t \sim \mathcal{N}(0, \sigma^2) \text{ 独立同分布} .
$$ (am_dividends)

设 $\beta^D = a e^{\sigma^2/2}$ 为股息的平均总增长率。

如果 $\delta \beta^D < 1$，REE 价格为

$$
P_t^{RE} = \frac{\delta \beta^D}{1 - \delta \beta^D} D_t .
$$ (am_pre)

价格-股息比率是常数，因此 $P_t / P_{t-1} = D_t / D_{t-1}$。

价格增长和股息增长的 REE 联合分布是奇异的。

### 主观信念

投资者相信价格增长和股息增长遵循以下规律

$$
\begin{bmatrix} \log (P_t / P_{t-1}) \\ \log (D_t / D_{t-1}) \end{bmatrix}
=
\begin{bmatrix} \log \theta^P \\ \log \theta^D \end{bmatrix}
+
\begin{bmatrix} \log \varepsilon_t^P \\ \log \varepsilon_t^D \end{bmatrix} ,
$$ (am_perceived)

其中 $\theta^P$ 和 $\theta^D$ 是 Adam 和 Marcet 所称的 $\beta^P$ 和 $\beta^D$，$(\log \varepsilon_t^P, \log \varepsilon_t^D)$ 是均值为零、协方差矩阵 $\Sigma$ 未知的独立同分布正态变量，$(\log \theta^P, \log \theta^D)$ 未知。

投资者对这些参数赋予一个正态-威沙特先验。

该先验使 $\theta^P$ 和 $\theta^D$ 以 $a$ 为中心，使 $\Sigma$ 以 $\sigma^2$ 乘以一个对角线为 1、非对角线为 $1 - \kappa$ 的矩阵为中心。

设 $\nu_0$ 为对均值的先验精度，以观测次数表示，$n_0$ 为对 $\Sigma$ 先验的自由度。

当 $\nu_0, n_0 \to \infty$ 且 $n_0/\nu_0 \to 1$ 以及 $\kappa \to 0$ 时，这些信念在价格和股息序列上所导出的测度 $\mathbb{P}$ 弱收敛于 REE 测度。

投资者的信念 {eq}`am_perceived` 不包含奇异性，因此投资者对从股息到价格的映射并不确定。

### 均衡价格

在信念 {eq}`am_perceived` 下，定价方程 $P_t = \delta E_t (P_{t+1} + D_{t+1})$ 变为

$$
P_t = \delta \hat \beta_t^P P_t + \delta \hat \beta_t^D D_t ,
$$

其中 $\hat \beta_t^P$ 和 $\hat \beta_t^D$ 一阶近似地表示投资者对总价格增长和总股息增长的后验期望 $E_t(\theta^P \varepsilon_{t+1}^P)$ 和 $E_t(\theta^D \varepsilon_{t+1}^D)$，如同 Adam 和 Marcet 的方程（26）那样。

在 REE 信念下，$\hat \beta_t^D = a e^{\sigma^2/2} = \beta^D$。

求解 $P_t$ 得到

$$
P_t = \frac{\delta \hat \beta_t^D}{1 - \delta \hat \beta_t^P} D_t .
$$ (am_price_learning)

一个有限的正价格要求 $\hat \beta_t^P < \delta^{-1}$。

后验均值近似满足

$$
\hat \beta_t^P \approx \frac{1}{t + \nu_0} \sum_{j=1}^{t} \frac{P_j}{P_{j-1}} + \frac{\nu_0}{t + \nu_0} \beta_0^P ,
$$ (am_ols)

$\hat \beta_t^D$ 同理，其中 $\beta_0^P$ 是先验均值。

方程 {eq}`am_ols` 描述了最小二乘学习：投资者对过去的价格增长取平均，并将先验视为 $\nu_0$ 个观测值。

{eq}`am_ols` 中的增益是 $1/(t + \nu_0)$，即最新观测值所获得的权重。

当投资者相信 $\theta^P$ 和 $\theta^D$ 遵循随机游走时，后验均值遵循具有常数增益的 {eq}`am_ols` 形式的方程。

### 一个自我指涉的系统

方程 {eq}`am_price_learning` 和 {eq}`am_ols` 构成了一个在 {doc}`ls_learning` 中研究过的那种自我指涉系统。

投资者的信念 $\hat \beta_t^P$ 决定了价格 $P_t$；实现的价格增长 $P_t / P_{t-1}$ 进入对 $\hat \beta^P$ 的下一次更新。

为了单独考察关于价格的学习，我们按照 {cite:t}`AdamMarcetNicolini2016` 的做法，给予投资者关于平均股息增长的知识，即 $\hat \beta_t^D = \beta^D$。

我们记 $\beta_t \equiv \hat \beta_t^P$。

那么 {eq}`am_price_learning` 蕴含

$$
\frac{P_t}{P_{t-1}}
= \frac{1 - \delta \beta_{t-1}}{1 - \delta \beta_t} \, \frac{D_t}{D_{t-1}}
= \left( 1 + \frac{\delta \, \Delta \beta_t}{1 - \delta \beta_t} \right) \frac{D_t}{D_{t-1}} ,
$$ (am_price_growth)

其中 $\Delta \beta_t = \beta_t - \beta_{t-1}$。

如果 $\beta_t$ 为常数，实际的平均价格增长就会等于 $\beta^D$。

REE 信念 $\beta = \beta^D$ 是从感知价格增长到实际价格增长这一映射的唯一不动点。

投资者信念的变化 $\Delta \beta_t$ 通过 {eq}`am_price_growth` 中的项 $\delta \Delta \beta_t / (1 - \delta \beta_t)$ 影响实际的价格增长。

在平均股息增长下，实际价格增长为 $\beta^D (1 + \delta \Delta \beta_t/(1 - \delta \beta_t))$，每当以下不等式成立时，它就会超过 $\beta_t$：

$$
\beta^D \frac{\delta \Delta \beta_t}{1 - \delta \beta_t} > \beta_t - \beta^D .
$$

当这个不等式成立时，$\beta_t$ 的上升会将实际价格增长推高到超过 $\beta_t$，投资者的下一次更新会再次推高 $\beta$。

{cite:t}`AdamMarcetNicolini2016` 将这种力量称为**动量**。

当 $\beta_t \leq \beta^D$ 时，对任何 $\Delta \beta_t > 0$，这个不等式都成立，而一旦 $\beta_t$ 相对于 $\Delta \beta_t$ 高出足够多，该不等式就不再成立。

当 $\beta_t$ 停止上升时，$\Delta \beta_t$ 接近零，实际的平均价格增长回落到 $\beta^D$，而 $\beta^D$ 低于 $\beta_t$。

接下来的更新会降低 $\beta_t$，价格随之下跌。

Adam、Marcet 和 Nicolini 将这种力量称为**均值回归**。

为了使 $\beta_t$ 保持在 $\delta^{-1}$ 以下，我们使用了 {cite:t}`AdamMarcetNicolini2016` 的投影机制。

他们选择 $\beta^U$，使得价格-股息比率不能超过 500，并设定 $\beta^L = \delta^{-1} - 2(\delta^{-1} - \beta^U)$，因此当价格-股息比率达到 250 时该机制开始发挥作用。

该机制将更新后的信念 $x$ 替换为

$$
w(x) =
\begin{cases}
x & \text{如果 } x \leq \beta^L , \\
\beta^L + \dfrac{x - \beta^L}{x + \beta^U - 2\beta^L} (\beta^U - \beta^L) & \text{如果 } x > \beta^L .
\end{cases}
$$ (am_projection)

投资者使用截至 $t-1$ 期的信息进行更新，因此 $\beta_t$ 不依赖于 $P_t$，{eq}`am_price_learning` 在无需求解不动点问题的情况下决定了 $P_t$：

$$
\beta_t = w\left( \beta_{t-1} + g_t \left( \frac{P_{t-1}}{P_{t-2}} - \beta_{t-1} \right) \right) .
$$ (am_update)

递减增益 $g_t = 1/(t + \nu_0)$ 对应于 {eq}`am_ols`。

常数增益 $g_t = g$ 对应于平均价格增长发生漂移的信念。

下一个代码单元以季度频率模拟了 {eq}`am_dividends`、{eq}`am_price_learning` 和 {eq}`am_update`。

我们设定 $\beta^D = 1.0041$ 和 $\sigma = 0.0288$，这是 {cite:t}`AdamMarcetNicolini2016` 报告的 1927-2012 年美国实际股息增长数据的季度均值和标准差。

我们设定 $\delta = 0.988$，这使得 REE 价格-股息比率约为 125，接近他们数据中 124 的均值。

```{code-cell} ipython3
δ, β_D, σ = 0.988, 1.0041, 0.0288

PD_RE = δ * β_D / (1 - δ * β_D)
β_U = (1 - δ * β_D / 500) / δ
β_L = 1 / δ - 2 * (1 / δ - β_U)

def w(x):
    "Projection facility of Adam, Marcet, and Nicolini."
    if x <= β_L:
        return x
    return β_L + (x - β_L) / (x + β_U - 2 * β_L) * (β_U - β_L)

def simulate(T, g=None, ν_0=None, β_0=β_D, σ=σ, seed=0):
    """
    Simulate the learning economy.  Use constant gain g, or decreasing
    gain 1/(t + ν_0) if ν_0 is given.  Setting σ = 0 removes dividend shocks.
    """
    rng = np.random.default_rng(seed)
    a = β_D * np.exp(-σ**2 / 2)
    growth = a * np.exp(σ * rng.standard_normal(T))
    β, P, D = np.empty(T), np.empty(T), np.empty(T)
    D[0], D[1] = 1.0, growth[1]
    β[0] = β[1] = β_0
    P[:2] = δ * β_D * D[:2] / (1 - δ * β[:2])
    for t in range(2, T):
        g_t = 1 / (t + ν_0) if ν_0 is not None else g
        β[t] = w(β[t-1] + g_t * (P[t-1] / P[t-2] - β[t-1]))
        D[t] = D[t-1] * growth[t]
        P[t] = δ * β_D * D[t] / (1 - δ * β[t])
    return β, P, D

print(f"REE price-dividend ratio: {PD_RE:.1f}")
```

我们首先将信念设定得低于 REE 值，并让投资者使用递减增益 {eq}`am_ols`，其中 $\nu_0 = 100$。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Decreasing-gain learning from low beliefs
    name: fig-am-decreasing-gain
---
T_long = 20_000
β_dg, P_dg, D_dg = simulate(T_long, ν_0=100, β_0=1.003, seed=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(β_dg, lw=2)
axes[0].axhline(β_D, color='k', ls='--', lw=1, label=r'$\beta^D$')
axes[0].set_xscale('log')
axes[0].set_xlabel('quarter')
axes[0].set_ylabel(r'$\beta_t$')
axes[0].legend()
axes[1].plot(P_dg / D_dg, lw=2)
axes[1].axhline(PD_RE, color='k', ls='--', lw=1, label='REE')
axes[1].set_xscale('log')
axes[1].set_xlabel('quarter')
axes[1].set_ylabel('price-dividend ratio')
axes[1].legend()
plt.tight_layout()
plt.show()
```

在六个季度之内，$\beta_t$ 就上升到 $\beta^D$ 之上，并在第 10 季度进入投影机制发挥作用的区域。

它在第 15 季度回落到 $\beta^D$ 以下。

此后它在超过 3,000 个季度的时间里一直保持在 $\beta^D$ 以下：在接近第 50 季度时，$\beta_t$ 约为 0.997，价格-股息比率约为 66，直到大约第 500 季度后该比率才重新接近 100。

随着 $t$ 的增长，$\beta_t$ 趋近于股息增长的样本均值，因此在 20,000 个季度之后，$\beta_t$ 仍然与 $\beta^D$ 存在差异，这种差异来自平均股息增长中的抽样误差；在此次运行中，这一误差使价格-股息比率比其 REE 值低约 4 个百分点。

{cite:t}`AdamMarcet2011` 根据 {cite:t}`AdamMarcetNicolini2016` 早期版本的报告指出，在这个经济体中，最小二乘学习几乎必然全局收敛于 REE，正如 {doc}`ls_learning` 中的稳定例子那样。

接下来我们设定常数增益 $g = 0.0073$，这是 {cite:t}`AdamMarcetNicolini2016` 在他们具有风险厌恶投资者的模型中估计出的值。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Constant-gain beliefs and price-dividend ratio
    name: fig-am-constant-gain
---
T = 2_000
β_cg, P_cg, D_cg = simulate(T, g=0.0073, seed=2)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(β_cg, lw=2)
axes[0].axhline(β_D, color='k', ls='--', lw=1, label=r'$\beta^D$')
axes[0].set_ylabel(r'$\beta_t$')
axes[0].legend()
axes[1].plot(P_cg / D_cg, lw=2, label='learning')
axes[1].axhline(PD_RE, color='k', ls='--', lw=1, label='REE')
axes[1].set_ylabel('price-dividend ratio')
axes[1].set_xlabel('quarter')
axes[1].legend()
plt.tight_layout()
plt.show()
```

价格-股息比率长时间保持在其 REE 值以下，期间会被短暂的繁荣打断，这时它会升到 250 以上，投影机制发挥作用；而 REE 的价格-股息比率保持不变。

下一个代码单元在一次长时间模拟中比较了两个经济体的矩。

```{code-cell} ipython3
def moments(P, D, burn=1_000):
    PD = (P / D)[burn:]
    R = (P[1:] + D[1:]) / P[:-1]
    return {"mean PD": PD.mean(),
            "std PD": PD.std(),
            "autocorr PD": (np.corrcoef(PD[:-1], PD[1:])[0, 1]
                            if PD.std() > 1e-8 else np.nan),
            "std log return (%)": 100 * np.log(R[burn:]).std()}

_, P_re, D_re = simulate(20_000, g=0.0, seed=3)
_, P_l, D_l = simulate(20_000, g=0.0073, seed=3)

for name, (P, D) in {"REE": (P_re, D_re), "learning": (P_l, D_l)}.items():
    m = moments(P, D)
    print(f"{name:9s}", "  ".join(f"{k}: {v:7.2f}" for k, v in m.items()))
```

在理性预期下，价格-股息比率是常数，因此其自相关性没有定义，季度回报的标准差等于股息增长的标准差，约为 2.9%。

在学习下，价格-股息比率波动剧烈且高度自相关，回报的波动率约为股息增长波动率的三倍。

在学习经济体中，投资者的信念保持在接近 REE 信念的水平附近。

下一个代码单元以季度价格增长的百分点为单位，报告了 $\beta_t - \beta^D$ 的均值和标准差。

```{code-cell} ipython3
β_l = simulate(20_000, g=0.0073, seed=3)[0][1_000:]
print(f"mean of β_t - β^D (pp): {100 * (β_l.mean() - β_D):.3f}")
print(f"std of β_t - β^D (pp):  {100 * β_l.std():.3f}")
```

与 $\beta^D$ 偏离几分之一个百分点（以季度价格增长计）的信念，会导致价格-股息比率产生巨大的波动，因为 $P_t/D_t = \delta \beta^D/(1 - \delta \beta_t)$，而 $1 - \delta \beta^D$ 约为 $0.008$。

(am_stability)=
### 常增益学习的局部稳定性

设 $\bar v = \delta \beta^D / (1 - \delta \beta^D)$ 为 REE 的价格-股息比率，$e_t = \beta_t - \beta^D$。

设股息增长保持在其均值 $D_t / D_{t-1} = \beta^D$，并忽略投影机制。

在 REE 附近，{eq}`am_price_growth` 给出

$$
\frac{P_t}{P_{t-1}} - \beta_t \approx \bar v \, (e_t - e_{t-1}) - e_t ,
$$

常增益 $g$ 下的更新 {eq}`am_update` 变为

$$
e_{t+1} = (1 - g + g \bar v) \, e_t - g \bar v \, e_{t-1} .
$$ (am_linear)

项 $g \bar v (e_t - e_{t-1})$ 就是动量。

{eq}`am_linear` 的特征多项式为 $\lambda^2 - (1 - g + g \bar v)\lambda + g \bar v$。

其根的乘积为 $g \bar v$，舒尔-科恩条件简化为 $g \bar v < 1$。

因此，REE 在常增益学习下局部稳定当且仅当

$$
g < g^* \equiv \frac{1}{\bar v} = \frac{1 - \delta \beta^D}{\delta \beta^D} .
$$ (am_gstar)

REE 价格-股息比率越高，动量就越强，使得信念不再收敛的增益阈值就越小。

条件 {eq}`am_gstar` 与 {doc}`ls_learning` 中的常微分方程稳定条件不同。

在恒定信念 $\beta$ 下，实现的平均价格增长等于 $\beta^D$，因此从感知价格增长到实际平均价格增长的映射将每个 $\beta$ 都映射到 $\beta^D$。

相关的常微分方程 $\dot \beta = \beta^D - \beta$ 是稳定的，其稳定性条件不涉及 $g$。

该常微分方程近似要求 $g \bar v$ 很小。

这里 $g$ 乘以 $\bar v \approx 125$，乘积 $g \bar v$ 决定了稳定性。

下一个代码单元计算了 $g^*$ 以及增益 $g = 0.0073$ 下 {eq}`am_linear` 的根。

```{code-cell} ipython3
v_bar = PD_RE
g_star = 1 / v_bar
g_amn = 0.0073
λ = np.roots([1, -(1 - g_amn + g_amn * v_bar), g_amn * v_bar])

print(f"g* = {g_star:.5f}")
print(f"g v_bar at g = {g_amn}: {g_amn * v_bar:.3f}")
print(f"modulus of roots: {abs(λ[0]):.4f}")
print(f"period of oscillation (quarters): {2 * np.pi / abs(np.angle(λ[0])):.1f}")
```

当 $g = 0.0073$ 时，$g \bar v \approx 0.91$，根是复数，模约为 $0.95$。

在我们的校准下，信念以大约 85 个季度的阻尼周期回归到 $\beta^D$。

股息冲击不断重新启动这些周期。

线性近似无法描述上面常增益模拟中的大幅偏离，在那里价格-股息比率大部分时间保持在其 REE 值以下，而短暂的繁荣会将其推高到 250 以上。

递减增益 $1/(t + \nu_0)$ 只有在 $t + \nu_0 > \bar v$ 时才满足 $g_t \bar v < 1$。

当 $\nu_0 = 100$ 时，在 $t = 25$ 之前增益都超过 $g^*$，在这几个季度中 REE 是局部不稳定的；上述递减增益运行中早期的繁荣与崩溃就发生在这些季度中。

下一个代码单元绘制了起始于略高于 REE 的确定性路径（$\sigma = 0$），其中一个增益低于 $g^*$，另一个高于 $g^*$，以及对应的 $(\beta_{t-1}, \beta_t)$ 相位图。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Belief paths below and above $g^*$
    name: fig-am-stability
---
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for col, (g_det, T_det) in enumerate([(0.0073, 400), (0.009, 3_000)]):
    β_path = simulate(T_det, g=g_det, β_0=β_D + 0.0005, σ=0.0)[0]
    axes[0, col].plot(β_path, lw=2)
    axes[0, col].axhline(β_D, color='k', ls='--', lw=1, label=r'$\beta^D$')
    axes[0, col].axhline(β_L, color='r', ls=':', lw=1, label=r'$\beta^L$')
    axes[0, col].set_title(rf'$g = {g_det}$, $g \bar v = {g_det * v_bar:.2f}$')
    axes[0, col].set_xlabel('quarter')
    axes[0, col].set_ylabel(r'$\beta_t$')
    axes[0, col].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
    axes[1, col].plot(β_path[:-1], β_path[1:], lw=2)
    axes[1, col].plot(β_D, β_D, 'ko', label='REE')
    axes[1, col].set_xlabel(r'$\beta_{t-1}$')
    axes[1, col].set_ylabel(r'$\beta_t$')
    axes[1, col].legend()
plt.tight_layout()
plt.show()
```

在 $g^*$ 以下，信念会回归到 REE。

在 $g^*$ 以上，信念会螺旋式发散，直到投影机制 {eq}`am_projection` 对其加以限制，此后它们会在没有任何股息冲击的情况下，稳定在一个繁荣与萧条交替的循环中。

{cite:t}`AdamMarcetNicolini2016` 在 $(\beta_t, \beta_{t-1})$ 平面中绘制了相应的相位图，其中冲击取其均值。

## 贝叶斯 REE 价格对先验的敏感性

Adam 和 Marcet 证明，贝叶斯 REE 价格对投资者关于股息增长先验的细节非常敏感。

考虑一个知道以下关系的代表性投资者

$$
D_t = a D_{t-1} \eta_t ,
$$ (am_div_bayes)

其中 $\eta_t > 0$ 是独立同分布的，$E \eta_t = 1$，并且该投资者不知道 $a$。

这里 $a$ 是股息总增长的均值；在 {eq}`am_dividends` 中，$a$ 是增长的中位数，Adam 和 Marcet 也指出了这一差异。

该投资者对 $a$ 持有先验密度 $f$，当 $a \leq 0$ 时 $f(a) = 0$。

设 $\text{Post}_t$ 表示在观察到 $D^t$ 之后的后验。

贝叶斯 REE 价格为

$$
P_t = E_t \left[ \sum_{j=1}^\infty \delta^j D_{t+j} \right] .
$$ (am_bree_price)

```{prf:proposition}
:label: am_prop1

固定 $t$ 和 $D^t$。

1. 如果 $\text{Post}_t(a \geq \delta^{-1}) > 0$，那么 $P_t = \infty$。
2. 如果 $\text{Post}_t$ 支持集的上界 $B$ 满足 $B < \delta^{-1}$，那么

$$
P_t = D_t \, E_{\text{Post}_t} \left[ \frac{\delta a}{1 - \delta a} \right] < \infty .
$$
```

第 2 部分可从 $E[D_{t+j} \mid a, D^t] = a^j D_t$ 对每个 $a$ 求和几何级数而得。

函数 $\delta a / (1 - \delta a)$ 是凸的，并且当 $a \uparrow \delta^{-1}$ 时趋于无穷。

因此，接近 $\delta^{-1}$ 的先验质量会对价格产生巨大影响。

```{prf:proposition}
:label: am_prop2

设 $f$ 为一个先验密度，其支持集上界为 $B < \delta^{-1}$。

存在一列密度 $f^k$，每一个的支持集上界都被某个 $B^k < \delta^{-1}$ 所约束，满足 $\int |f^k - f| \, da \to 0$，并且由 $f^k$ 所隐含的贝叶斯 REE 价格收敛到 $+\infty$。
```

以下构造在 $t = 0$ 时证明了 {prf:ref}`am_prop2`。

设 $c_k = (1 - \delta B) e^{-k^2}$，$B^k = \delta^{-1}(1 - c_k)$。

定义 $f^k$ 在 $[0, B]$ 上等于 $(1 - 1/k) f$，并将剩余质量 $1/k$ 均匀分布在 $(B, B^k]$ 上。

那么 $\int |f^k - f| \, da = 2/k$。

新增的质量对 $P_0 / D_0$ 的贡献至少为

$$
\frac{1}{k (B^k - B)} \int_B^{B^k} \frac{\delta a}{1 - \delta a} \, da
\geq \frac{B}{k (B^k - B)} \log \frac{1 - \delta B}{1 - \delta B^k}
= \frac{B k}{B^k - B}
> \frac{\delta B k}{1 - \delta B} ,
$$

当 $k \to \infty$ 时该值发散。

对于 $t > 0$，似然函数重新缩放了 $f^k$，当似然函数作为 $a$ 的函数在 $(0, \delta^{-1}]$ 上有上界，并且在 $[B, \delta^{-1}]$ 上远离零时，同样的论证也适用。

```{note}
{cite:t}`AdamMarcet2011` 附录 A.3 中的证明使用了一个不同的序列：密度 $1/k$ 分布在 $(B, B^k]$ 上，其中 $B^k = \delta^{-1}(1 - 1/k)$。

正文将此描述为质量 $1/k$；但实际质量是 $(B^k - B)/k$。

它将 $\int_B^{B^k} (1 - \delta a)^{-1} \, da$ 计算为 $(1 - \delta B^k)^{-2} - (1 - \delta B)^{-2}$。

该积分实际上等于 $\delta^{-1} \log[(1 - \delta B)/(1 - \delta B^k)]$。

使用正确的积分后，新增质量对价格的贡献至多为 $(\log k) / k$ 的某个倍数，在该序列下价格收敛到 $f$ 下的价格。

{prf:ref}`am_prop2` 仍然成立；上述构造使新增质量足够快地趋近于 $\delta^{-1}$。

我们在 {ref}`am_ex1` 中计算这两种序列。
```

{cite:t}`Timmermann1993` 和 {cite:t}`Timmermann1996` 通过将 $a$ 替换为其后验均值来求值 {eq}`am_bree_price`，令

$$
P_t = D_t \frac{\delta E_{\text{Post}_t}(a)}{1 - \delta E_{\text{Post}_t}(a)} .
$$

因为 $\delta a/(1 - \delta a)$ 是凸的，詹森不等式意味着这种捷径低估了贝叶斯 REE 价格；通过仅使用后验均值，Timmermann 消除了 {prf:ref}`am_prop2` 所描述的那种敏感性。

$f^k$ 下的后验均值收敛于 $f$ 下的后验均值。

近理性 IREE 中的投资者使用一步超前条件为资产定价，因此价格 {eq}`am_price_learning` 只通过一期增长率的后验均值依赖于他们的先验。

对于支持集位于 $\delta^{-1}$ 以下的先验而言，这些均值随先验连续变化：如上述构造那样移动先验质量 $1/k$，对这样一个均值的改变至多是 $1/k$ 的某个倍数。

{prf:ref}`am_prop2` 表明贝叶斯 REE 价格不具备这种连续性。

上一节中的正态-威沙特先验具有无界支持。

在该先验下，$\log \theta^P$ 的边缘后验是 t 分布，因此 $\theta^P$ 的精确后验均值是无限的，期望效用也可能是无限的。

Adam 和 Marcet 的附录 A.1 对效用设定上界以保证最大值存在，而他们的方程（26），即 {eq}`am_ols`，一阶近似后验均值。

{cite:t}`AdamMarcetNicolini2016` 将他们的投影机制解释为在截断先验下对贝叶斯更新的近似实现。

## 两种均衡概念的比较

| | 贝叶斯 REE | IREE |
|---|---|---|
| 投资者持有信念的空间 | $\Omega_D$，且 $\mathcal{P}_t$ 已知 | $\Omega_P \times \Omega_D$ |
| 关于价格和股息的联合信念 | 奇异的 | 不必是奇异的 |
| 投资者对市场的了解程度 | 足以推导出 $\mathcal{P}_t$；假设 1-3 足够：定价方程、无泡沫条件、$m_t$，以及所有 $\delta^i$ 和 $\mathbb{P}^i$ | 只需知道自己的偏好、约束和信念 |
| 投资者可用来推导价格的方程 | 嵌套贴现总和 {eq}`am_nested_sum`；单一类型时为 {eq}`am_present_value` | 无；价格满足一步超前条件 {eq}`am_price_max` |
| 影响价格的学习 | 关于股息的学习 | 关于价格和股息的学习 |
| 价格对先验的依赖性 | 不连续：将很小的先验质量移向 $a = \delta^{-1}$ 会使价格无限上升（{prf:ref}`am_prop2`） | 通过一期增长率的后验均值，这些均值随具有有限支持的先验连续变化；只要这些均值保持在 $\delta^{-1}$ 以下，价格就是有限的 |
| 例子 | {doc}`markov_asset`、{doc}`harrison_kreps`、{doc}`morris_learn` | {ref}`am_hk_learning` 中的经济体以及接近理性预期信念的经济体 |

## 应用

### 股市波动

{cite:t}`AdamMarcetNicolini2016` 将近理性 IREE 扩展到一个卢卡斯树经济体，其中投资者具有风险厌恶系数为 $\gamma$ 的 CRRA 偏好。

消费和股息以相同的平均速率 $a$ 增长，且冲击相关。

投资者的收入相对于股息较大，因此每个投资者的消费增长大致等于总消费增长。

投资者知道经风险调整的股息过程，并学习经风险调整的价格增长

$$
\beta_t \equiv E_t^{\mathbb{P}} \left[ \left( \frac{C_{t+1}}{C_t} \right)^{-\gamma} \frac{P_{t+1}}{P_t} \right] .
$$

在这些假设下，价格满足

$$
P_t = \frac{\delta a^{1 - \gamma} \chi}{1 - \delta \beta_t} D_t ,
$$

其中 $\chi$（他们记为 $\rho_\varepsilon$）是一个取决于消费和股息冲击的方差和协方差的常数。

投资者相信经风险调整的价格增长等于一个漂移均值 $b_t$ 加上噪声，而 $b_t$ 是一个随机游走。

这一感知模型的卡尔曼滤波产生了形如 {eq}`am_update` 的常增益更新。

该增益是 $b_t$ 创新的方差与噪声方差之比的函数。

他们的方程（17）将股票回报的方差分解为：

$$
\operatorname{var} \log \frac{P_t}{P_{t-1}} \approx \operatorname{var} \log \frac{1 - \delta \beta_{t-1}}{1 - \delta \beta_t} + \operatorname{var} \log \frac{D_t}{D_{t-1}} .
$$

在理性预期下，$\beta_t$ 是常数，第一项为零。

他们通过模拟矩方法估计 $\delta$、增益，以及股息增长的均值和标准差。

当 $\gamma = 5$ 且除长期回归系数外的所有矩都纳入考量时，他们表格 II 中的估计为 $\delta = 0.9959$ 和 $1/\alpha = 0.0073$，其中 $1/\alpha$ 是常数增益。

他们的模型在很大程度上吻合了美国股票回报的波动率、价格-股息比率的波动率和持续性，以及长期回报可由价格-股息比率预测这一特征；该模型的 REE 版本不能吻合这些矩中的任何一个。

每当平均债券回报被纳入所拟合的矩中时，他们的总体检验就会拒绝该模型，这对他们所考虑的每一个 $\gamma$ 都成立；当他们剔除债券回报时（他们的表格 III），该模型在 1% 的显著性水平上通过检验，对于 $\gamma = 5$ 的情形 p 值为 2.5%。

以下比较是我们自己的，而非原作者所作。

将他们的信念动态线性化，得到 {eq}`am_linear`，其中 $\beta^D$ 被替换为 $a^{1-\gamma}\chi$，因此阈值 {eq}`am_gstar` 适用，其中 $\bar v$ 等于他们的 REE 价格-股息比率。

在表格 II 的估计值下，模型中的平均股息增长在 $\delta = 0.9959$ 时为 0.00%，这意味着 REE 价格-股息比率接近 250，$g^* \approx 0.004$，$g \bar v \approx 1.8$。

在这些估计值下，REE 是局部不稳定的，REE 的价格-股息比率接近 250，这正是他们的投影机制开始发挥作用的地方。

他们模拟出的平均价格-股息比率为 122.5，远低于该 REE 值；在 {ref}`am_ex2` 中，在接近和高于 $g^*$ 的增益下，平均价格-股息比率同样低于其 REE 值。

在表格 III 的估计值下（$\delta = 1$，对于 $\gamma = 5$ 和 $\gamma = 3$ 分别为增益 0.0072 和 0.0071，平均股息增长分别为 0.22% 和 0.43%），$g \bar v \approx 0.8$，REE 是局部稳定的。

Adam、Marcet 和 Nicolini 证明，当增益足够小时，信念是几何遍历的。

在他们的模型中，投资者通过动量和均值回归对 $\beta_t$ 进行修正，由此产生了回报的波动性、价格-股息比率的波动性和持续性，以及长期回报的可预测性。

### 预期资本利得

{cite:t}`AdamMarcetBeutel2017` 用投资者关于股票回报预期的调查来检验这一理论。

在 UBS 盖洛普调查中，投资者对一年期股市回报的预期随价格-股息比率的上升而上升；两者相关系数约为 0.79。

在 REE 资产定价模型中，高价格-股息比率预示着未来回报较低，因此理性预期回报与价格-股息比率呈反向变动。

Adam、Marcet 和 Beutel 构建了一个 IREE，其中具有 CRRA 效用（$\gamma > 1$）的投资者除股息外还获得工资收入 $W_t$。

投资者相信

$$
\log P_{t+1} - \log P_t = \log b_{t+1} + \log \varepsilon_{t+1}, \qquad \log b_{t+1} = \log b_t + \log \zeta_{t+1} ,
$$

其中 $b_t$ 是一个漂移均值（他们记为 $\beta_t$），$\zeta_{t+1}$ 是一个创新项（他们记为 $\nu_{t+1}$），并且他们通过常增益卡尔曼滤波形成对总资本利得的信念 $\mu_t$。

我们用 $\mu_t$ 表示 Adam、Marcet 和 Beutel 所称的 $m_t$，因为本文中 $m_t$ 表示边际投资者。

在方差修正之后，$\mu_t$ 是投资者对总资本利得的预期；在下面使用的无不确定性极限情形下，它等于该预期。

投资者知道股息和工资过程。

Adam、Marcet 和 Beutel 证明，即便投资者是同质的、且不面临持股限制，只要同质性不是共同知识，内部理性在凹效用下也不会约束价格信念。

在风险中性且无持股限制的情形下，同质投资者可以迭代他们的一阶条件，并通过横截性条件得到现值公式 {eq}`am_present_value`。

迭代一个投资者的一阶条件给出

$$
P_t u'(C_t^i) = E_t^{\mathbb{P}^i} \sum_{j=1}^\infty \delta^j u'(C_{t+j}^i) D_{t+j} .
$$

右边涉及投资者自身的未来消费，而这又取决于该投资者在未来价格下的未来交易。

该方程并不能仅仅用股息信念来表达价格。

为了得到一个封闭形式的解，Adam、Marcet 和 Beutel 研究了无感知不确定性的极限情形。

设 $R_{t+i} = (P_{t+i} + D_{t+i})/P_{t+i-1}$ 为总回报，设 $\rho = W_t / D_t$ 为保持恒定的工资-股息比率。

他们的命题 3 在理性的工资和股息预期以及 $W_t/D_t = \rho$ 的条件下，给出

$$
\frac{P_t}{D_t} = (1 + \rho) \sum_{j=1}^\infty \left( \delta^{1/\gamma} \right)^j \left( E_t \prod_{i=1}^j \frac{1}{R_{t+i}} \right)^{\frac{\gamma - 1}{\gamma}}
- \rho \sum_{j=1}^\infty \left( \beta^D \right)^j E_t \prod_{i=1}^j \frac{1}{R_{t+i}} .
$$ (am_amb_pd)

随着预期回报的上升，第一项会下降。

当 $\gamma > 1$ 时，更高的预期回报所带来的财富效应在这一项中压倒了替代效应。

这种负的财富效应会随着 $\rho$ 的增大而增强，因为更高的预期回报也会降低工资收入的现值。

第二项带有负号，随着预期回报的上升而上升。

Adam、Marcet 和 Beutel 将其称为替代效应；它仅在 $\rho > 0$ 时存在，并随 $\rho$ 的增大而增强。

当 $E_t P_{t+i} = \mu_t^i P_t$、$E_t D_{t+i} = (\beta^D)^i D_t$ 时，预期回报为

$$
E_t R_{t+i} = \mu_t + \left( \frac{\beta^D}{\mu_t} \right)^{i-1} \beta^D \frac{D_t}{P_t} .
$$ (am_amb_returns)

将 {eq}`am_amb_returns` 代入 {eq}`am_amb_pd`，就得到了一个关于 $P_t / D_t$ 和 $\mu_t$ 的方程。

下一个代码单元使用 {cite:t}`AdamMarcetBeutel2017` 的参数（$\rho = 22$、$\gamma = 2.03$、$\delta = 0.99514$、$\beta^D = 1.0048$），在每个 $\mu_t$ 下求解该方程得到价格-股息比率。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Price-dividend ratio and expected capital gains
    name: fig-am-amb-pd
---
def amb_rhs(x, m, ρ=22, γ=2.03, δ=0.99514, β_D=1.0048, J=20_000):
    "Right side of the AMB price-dividend equation at PD ratio x and belief m."
    i = np.arange(1, J + 1)
    log_R = np.logaddexp(np.log(m), (i - 1) * np.log(β_D / m) + np.log(β_D / x))
    log_prod = np.cumsum(-log_R)
    s1 = np.sum(np.exp(i * np.log(δ) / γ + (γ - 1) / γ * log_prod))
    s2 = np.sum(np.exp(i * np.log(β_D) + log_prod))
    return (1 + ρ) * s1 - ρ * s2

def amb_pd(m, x_low=1.0, x_high=5_000.0, **kwargs):
    "Price-dividend ratio that solves the AMB equation at belief m."
    return brentq(lambda x: amb_rhs(x, m, **kwargs) - x, x_low, x_high)

β_D_amb, γ_amb, δ_amb = 1.0048, 2.03, 0.99514
R_pf = β_D_amb**γ_amb / δ_amb
PD_pf = β_D_amb / (R_pf - β_D_amb)

m_grid = np.linspace(0.97, 1.05, 81)
pd_grid = np.array([amb_pd(m) for m in m_grid])

fig, ax = plt.subplots()
ax.plot(m_grid - 1, pd_grid, lw=2, label='price-dividend ratio')
ax.axhline(PD_pf, color='k', ls='--', lw=1, label='perfect foresight')
ax.axvline(β_D_amb - 1, color='k', ls=':', lw=1, label=r'$\beta^D - 1$')
ax.set_xlabel(r'expected capital gain $\mu_t - 1$')
ax.set_ylabel('quarterly price-dividend ratio')
ax.legend()
plt.show()

print(f"perfect foresight PD ratio: {PD_pf:.1f}")
```

在 $\mu_t = \beta^D$ 处，该方程给出了完全预见的价格-股息比率，约为 101.5。

在 $\beta^D$ 以下，价格-股息比率随 $\mu_t$ 的增大而上升。

在 $\mu_t = \beta^D$ 处，对任何 $\rho$ 和 $\gamma$，其斜率都为零。

在 $\mu_t = \beta^D$ 且完全预见比率为 $z$ 时，{eq}`am_amb_pd` 中的两个求和项都以 $\varphi^j$（$\varphi = z/(1+z)$）为权重对其第 $j$ 项加权，且在固定 $z$ 时 $\partial R_{t+i}/\partial \mu_t = 1 - (i-1)/z$。

因此，每个求和关于 $\mu_t$ 在固定 $z$ 处的偏导数都正比于

$$
\sum_{j \geq 1} \varphi^j \sum_{i=1}^j \left( 1 - \frac{i-1}{z} \right)
= \sum_{j \geq 1} j \varphi^j - \frac{1}{2z} \sum_{j \geq 1} j(j-1) \varphi^j
= z(1+z) - z(1+z) = 0 .
$$

由于右边关于 $z$ 的导数在这一点上不等于一，价格-股息比率本身的斜率为零。

Adam、Marcet 和 Beutel 的引理 1 中的局部稳定性条件（43）要求 $(\beta^D/\mathrm{PD}) \, \partial \mathrm{PD}/\partial \mu$ 在 $\beta^D$ 处位于 $(-1, 1)$ 之内；零斜率满足该条件。

对于这些参数，完全预见值是一个局部最大值：当 $\mu_t$ 从 $\beta^D$ 朝任一方向移动 $10^{-4}$ 时，该比率下降约 0.005；移动 $10^{-3}$ 时，下降约 0.5。

从大约 $\mu_t = 1.007$ 开始，它急剧上升，在 $\mu_t - 1 = 0.025$ 附近达到峰值，随后下降。

我们的计算得出的峰值约为完全预见值的 4.4 倍；Adam、Marcet 和 Beutel 报告的约为 4.5 倍。

Adam、Marcet 和 Beutel 描述了围绕完全预见值的一系列信念，在这个范围内价格-股息比率随预期资本利得的上升而上升。

我们对他们方程（42）的求解支持了这一描述在 $\beta^D$ 以下和远高于 $\beta^D$ 的情形，但不支持在 $\beta^D$ 处，因为该处斜率为零。

他们对繁荣的描述从略高于 $\beta^D$ 的信念开始，他们称这会提高价格-股息比率；在无不确定性极限下，繁荣需要 $\mu_t$ 先上升超过约 1.0075，此时价格-股息比率才重新达到其完全预见值。

在 Adam、Marcet 和 Beutel 的经济体中，价格-股息比率 {eq}`am_amb_pd` 取决于所有期限的预期回报，因此在风险厌恶的投资者情形下，风险中性经济体中的一步超前定价方程不再能概括价格信念是如何进入价格的。

在该曲线上升的区域，较高的价格与较高的预期资本利得同时出现，正如调查数据所显示的那样。

Adam、Marcet 和 Beutel 将这种关系与 $\mu_t$ 的常增益更新相结合，从而产生了繁荣-萧条周期。

一旦 $\mu_t$ 超过约 1.007，上涨的价格会推高 $\mu_t$，而 $\mu_t$ 的上升又会进一步推高价格。

随着 $\mu_t$ 接近峰值，价格增长放缓至 $\beta^D$，而 $\beta^D$ 低于 $\mu_t$；投资者随后下调 $\mu_t$，价格随之下跌。

在这一校准下，股息为消费提供了约 4.3% 的资金来源，因此对于远高于 $\beta^D$ 的信念而言，通过工资收入产生的替代效应占主导；而 Adam、Marcet 和 Beutel 将这一范围置于 $\beta^D$ 附近，而 $\beta^D$ 处的零斜率排除了这种可能。

## 与其他均衡概念的关系

IREE 要求投资者在一个关于他们视为给定的所有变量的一致概率测度下进行优化。

{cite:t}`Kreps1998` 中那些预期效用的投资者会更新参数估计值，但表现得好像当前的估计值是永久不变的，因此他们每一期都使用一个新的概率测度，而这个测度几乎必然与前一期的测度不一致。

在预期效用下构建长期信念的学习模型，例如 {cite:t}`Preston2005` 和 {cite:t}`EusepiPreston2011` 的模型，也具有这一特征。

IREE 中的投资者使用一个动态一致的测度，更新规则 {eq}`am_ols` 近似描述了他们的后验均值。

IREE 不一定收敛。

当它收敛时，它可以收敛到 REE，正如上面的递减增益模拟那样，也可以收敛到 {cite:t}`FudenbergLevine1993` 定义并由 {cite:t}`Sargent1999` 所使用的那种自我确认均衡。

在自我确认均衡中，代理人知道结果的均衡分布，因此他们关于基本面和市场结果的联合信念具有奇异性，就像 REE 信念一样。

IREE 信念不必具有这种奇异性。

Adam 和 Marcet 考虑过要求一个收敛的 IREE 必须收敛到自我确认均衡或 REE。

他们指出，这样的要求对任何有限数量的数据都没有任何含义，而要求信念在整条路径上完全最优，则会回到贝叶斯 REE。

在 {cite:t}`Kurz1997` 的理性信念均衡中，代理人对基本面持有一个标准的概率空间，因此他们的信念含有奇异性。

在 {cite:t}`AndersonSonnenschein1985` 的模型一致均衡中，代理人从一开始就知道最拟合数据的参数值，因此他们从市场结果中学不到任何东西。

{cite:t}`AllenMorrisShin2006` 的私有信息 REE 通过私有信息放松了共同知识假设；Adam 和 Marcet 指出，私有信息 REE 将是扩展到私有信息情形的 IREE 的一个特例。

{cite:t}`Muth1960` 证明了指数加权预测对于随机游走加噪声是最优的；Adam、Marcet 和 Nicolini 以及 Adam、Marcet 和 Beutel 使用相同的感知模型来推导关于价格增长信念的常增益更新。

## 练习

```{exercise}
:label: am_ex1

设 $\delta = 0.95$，$f$ 为 $[0.9, 1.0]$ 上的均匀密度，因此 $B = 1.0 < \delta^{-1}$。

1. 计算 $P_0 / D_0 = E_f[\delta a/(1 - \delta a)]$，并将其与 Timmermann 捷径 $\delta E_f(a)/(1 - \delta E_f(a))$ 进行比较。
2. 对于 {cite:t}`AdamMarcet2011` 附录 A.3 中的序列，$f^k = (1 - (B^k - B)/k) f$ 在 $[0.9, 1.0]$ 上，加上密度 $1/k$ 在 $(B, B^k]$ 上，其中 $B^k = \delta^{-1}(1 - 1/k)$，计算 $k = 10^2, 10^3, \ldots, 10^8$ 时的 $P_0/D_0$。
3. 对本讲座 {prf:ref}`am_prop2` 中的序列也做同样的计算，其中 $c_k = (1 - \delta B) e^{-k^2}$，$k = 2, 3, \ldots, 20$。

使用 $\delta a / (1 - \delta a)$ 的闭式原函数；数值积分在接近 $\delta^{-1}$ 处会失效。
```

```{solution-start} am_ex1
:class: dropdown
```

$\delta a/(1 - \delta a) = -1 + 1/(1 - \delta a)$ 的一个原函数是 $G(a) = -a - \delta^{-1} \log(1 - \delta a)$。

我们直接用 $c_k$ 来表示 $\log(1 - \delta B^k)$，以避免下溢。

```{code-cell} ipython3
δ_ex, B_0, B = 0.95, 0.9, 1.0

def G_from_log(a, log_one_minus_δa):
    "Antiderivative of δa/(1-δa), given log(1 - δ a)."
    return -a - log_one_minus_δa / δ_ex

def G(a):
    return G_from_log(a, np.log(1 - δ_ex * a))

# Part 1
pd_f = (G(B) - G(B_0)) / (B - B_0)
mean_a = (B_0 + B) / 2
print(f"Bayesian REE PD: {pd_f:.3f}")
print(f"Timmermann PD:   {δ_ex * mean_a / (1 - δ_ex * mean_a):.3f}")

# Part 2: the sequence in the paper
print("\npaper's sequence")
for k in [10**n for n in range(2, 9)]:
    B_k = (1 - 1 / k) / δ_ex
    added = (G_from_log(B_k, np.log(1 / k)) - G(B)) / k
    pd_k = (1 - (B_k - B) / k) * pd_f + added
    print(f"k = {k:>9}: PD = {pd_k:.4f}")

# Part 3: the corrected sequence
print("\ncorrected sequence")
for k in range(2, 21):
    log_c = np.log(1 - δ_ex * B) - k**2
    B_k = (1 - np.exp(log_c)) / δ_ex
    added = (G_from_log(B_k, log_c) - G(B)) / (k * (B_k - B))
    pd_k = (1 - 1 / k) * pd_f + added
    print(f"k = {k:>2}: L1 distance = {2 / k:.3f}, PD = {pd_k:9.2f}")
```

在论文的序列下，价格收敛到其在 $f$ 下的值。

在修正后的序列下，当 $f^k$ 和 $f$ 之间的 $L^1$ 距离降至零时，价格无限上升。

Timmermann 捷径给出的价格低于贝叶斯 REE 价格，这正是詹森不等式所要求的。

```{solution-end}
```

```{exercise}
:label: am_ex2

使用函数 `simulate` 为常数增益 $g \in \{0, 0.0025, 0.005, 0.0073, 0.009, 0.012\}$ 计算 `moments` 所报告的矩，使用 20,000 个季度和多个种子。

价格-股息比率的均值、标准差和自相关性，以及回报的波动率，是如何随 $g$ 变化的？

将答案与 {eq}`am_gstar` 中的阈值 $g^*$ 联系起来。

绘制 $g = 0.012$ 时 $\beta_t$ 和价格-股息比率的一段轨迹，并解释投影机制 {eq}`am_projection` 的作用。
```

```{solution-start} am_ex2
:class: dropdown
```

```{code-cell} ipython3
gains = [0.0, 0.0025, 0.005, 0.0073, 0.009, 0.012]
seeds = range(5)

for g in gains:
    ms = [moments(*simulate(20_000, g=g, seed=s)[1:]) for s in seeds]
    avg = {k: np.mean([m[k] for m in ms]) for k in ms[0]}
    print(f"g = {g:6.4f} (g/g* = {g / g_star:4.2f})  "
          + "  ".join(f"{k}: {v:7.2f}" for k, v in avg.items()))
```

提高增益会提高价格-股息比率和回报的波动率，并降低价格-股息比率的自相关性。

较大的增益使信念对近期价格增长的反应更加剧烈，这增强了 {eq}`am_price_growth` 中的动量。

在 $g^*$ 以下，股息冲击驱动着阻尼的信念周期，其振幅随 $g$ 接近 $g^*$ 而增大。

在 $g^*$ 以上，REE 是局部不稳定的，即便没有冲击，信念也会在繁荣与萧条之间循环往复。

在较小的增益下，平均价格-股息比率高于其 REE 值，因为价格-股息比率是 $\beta_t$ 的凸函数。

在接近和高于 $g^*$ 的增益下，它低于 REE 值，因为萧条使 $\beta_t$ 在很长一段时间内都低于 $\beta^D$。

```{code-cell} ipython3
β_big, P_big, D_big = simulate(3_000, g=0.012, seed=0)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(β_big, lw=2)
axes[0].axhline(β_L, color='r', ls=':', lw=1, label=r'$\beta^L$')
axes[0].axhline(β_U, color='r', ls='--', lw=1, label=r'$\beta^U$')
axes[0].set_ylabel(r'$\beta_t$')
axes[0].legend()
axes[1].plot(P_big / D_big, lw=2)
axes[1].axhline(250, color='r', ls=':', lw=1)
axes[1].set_ylabel('price-dividend ratio')
axes[1].set_xlabel('quarter')
plt.tight_layout()
plt.show()
```

当 $g = 0.012$ 时，繁荣将 $\beta_t$ 推高到 $\beta^L$ 之上，价格-股息比率推高到 250 之上。

机制 {eq}`am_projection` 将高于 $\beta^L$ 的更新后信念映射到 $(\beta^L, \beta^U)$ 内，因此 $\beta_t$ 保持在 $\delta^{-1}$ 以下，价格保持有限。

该机制还缩小了增量 $\Delta \beta_t$。

实现的价格增长随后回落至 $\beta^D$，低于 $\beta_t$，下一次更新就会降低 $\beta_t$。

```{solution-end}
```

```{exercise}
:label: am_ex3

1. 用解析方法验证：在完全预见价格-股息比率 $\beta^D/(R - \beta^D)$（其中 $R = (\beta^D)^\gamma / \delta$）处，$\mu_t = \beta^D$ 满足 {eq}`am_amb_pd`–{eq}`am_amb_returns`。
2. 对 $\rho \in \{0, 5, 22\}$ 重新计算 $\mu_t - 1$ 与价格-股息比率之间的关系。

解释为什么对 $\mu_t \leq \beta^D$，这些曲线会重合，并说明对哪些 $\rho$ 值以及哪些信念，价格-股息比率会随预期资本利得的上升而上升。
```

```{solution-start} am_ex3
:class: dropdown
```

*第 1 部分。* 在 $\mu_t = \beta^D$ 且 $P_t/D_t = z$ 时，{eq}`am_amb_returns` 对所有 $i$ 给出 $R_{t+i} = \beta^D (1 + 1/z) \equiv R$。

{eq}`am_amb_pd` 中的第二个求和为 $\sum_j (\beta^D/R)^j = \sum_j (z/(1+z))^j = z$。

第一个求和等于 $z$，当且仅当 $\delta^{1/\gamma} R^{(1-\gamma)/\gamma} = \beta^D / R$，即当 $R = (\beta^D)^\gamma/\delta$ 时。

此时 {eq}`am_amb_pd` 的右边等于 $(1 + \rho) z - \rho z = z$。

这个 $R$ 是当消费以速率 $\beta^D$ 增长时，满足欧拉方程 $\delta (\beta^D)^{-\gamma} R = 1$ 的回报率。

*第 2 部分。*

```{code-cell} ipython3
fig, ax = plt.subplots()
for ρ in [0, 5, 22]:
    pd_ρ = np.array([amb_pd(m, ρ=ρ) for m in m_grid])
    ax.plot(m_grid - 1, pd_ρ, lw=2, label=rf'$\rho = {ρ}$')
ax.axvline(β_D_amb - 1, color='k', ls=':', lw=1)
ax.set_xlabel(r'expected capital gain $\mu_t - 1$')
ax.set_ylabel('quarterly price-dividend ratio')
ax.set_yscale('log')
ax.legend()
plt.show()
```

这三条曲线在 $\mu_t \leq \beta^D$ 时重合，在这个范围内，每一条都随 $\mu_t$ 的上升而上升。

将 $R_{t+i} = (E_t P_{t+i} + E_t D_{t+i})/E_t P_{t+i-1}$ 展开成望远镜式求和：

$$
P_t = \sum_{j=1}^J E_t D_{t+j} \prod_{i=1}^j \frac{1}{R_{t+i}} + E_t P_{t+J} \prod_{i=1}^J \frac{1}{R_{t+i}} .
$$

当 $\mu_t \leq \beta^D$ 时，股息收益率 $E_t D_{t+i}/E_t P_{t+i}$ 不会下降，终端项当 $J \to \infty$ 时趋于零，{eq}`am_amb_pd` 中的第二个求和等于 $P_t/D_t$。

于是该方程说明 $P_t/D_t$ 等于第一个求和，而这个求和不涉及 $\rho$。

当 $\mu_t > \beta^D$ 时，投资者预期价格的增长会快于股息，终端项保持为正，此时 $\rho$ 就起作用了。

终端项等于 $P_t \prod_{i=1}^J (1 + E_t D_{t+i}/E_t P_{t+i})^{-1}$。

在略高于 $\beta^D$ 处，股息收益率 $E_t D_{t+i}/E_t P_{t+i}$ 下降缓慢，因此终端项仍接近于零，各曲线仍保持接近。

如同预期资本利得一节所示，这三条曲线在 $\beta^D$ 处的斜率都为零，并且每条计算出的曲线在该处都有一个局部最大值，因此三条曲线在 $\beta^D$ 之上都会略微下降。

当 $\rho = 0$ 时，投资者的财富就是股票财富，财富效应占主导，价格-股息比率在 $\mu_t$ 升高到 $\beta^D$ 以上时会持续下降。

当 $\rho = 5$ 和 $\rho = 22$ 时，对于远高于 $\beta^D$ 的信念，通过工资收入产生的替代效应占主导。

此时价格-股息比率从约 $\mu_t = 1.007$ 开始随 $\mu_t$ 上升，达到峰值后下降；当 $\rho = 5$ 时峰值接近 157，当 $\rho = 22$ 时峰值接近 445。

```{solution-end}
```