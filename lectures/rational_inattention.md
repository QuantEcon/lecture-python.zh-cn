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
  title: 理性不关注与内生信息
  headings:
    Overview: 概述
    Overview::Information as a priced good: 信息作为一种定价商品
    Overview::Related lectures: 相关讲座
    Three control problems: 三个控制问题
    Measuring the flow of information: 衡量信息流
    The filter and the information bill: 滤波器与信息账单
    Separation: 分离性
    Signals and measurement errors: 信号与测量误差
    What imprecision costs: 不精确的代价
    How precisely to measure: 应以多高的精度测量
    What to measure: 应测量什么
    The frontier: 前沿
    The dynamic problem: 动态问题
    Turmuhambetova's continuous-time rate: 图尔穆哈别托娃的连续时间速率
    Turmuhambetova's applications: 图尔穆哈别托娃的应用
    Attention and robustness: 注意力与稳健性
    Concluding remarks: 结语
    Exercises: 练习
---

(rational_inattention)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 理性不关注与内生信息

```{contents} Contents
:depth: 2
```

## 概述

{doc}`kalman` 中的观察者通过一个信号追踪一个隐藏状态，而该信号的精度是由建模者交给他的。

{cite:t}`Sims2003` 让决策者自己选择精度，并限制他能处理的信息量。

他想解释为什么决策者对冲击的反应缓慢而部分，正如数据中总消费、价格和投资所表现的那样，而不必假设他们要支付调整成本或形成糟糕的预期。

一个无法测量一切的决策者会精确地测量那些承载他大部分损失的方向，而让其余方向保持嘈杂，因此他的行动只有在他对冲击的估计改善时才会对冲击做出反应。

{cite:t}`Turmuhambetova2005` 将这个选择写成一个控制问题，证明了一个分离性质在其中依然成立，并以香农互信息为单位计算了决策者为此付出的代价。

本讲座提出她的问题，求解它，并报告其两个答案。

第一个答案告诉决策者*应以多高的精度*测量隐藏状态。

他把每个与收益相关的方向的条件方差降低到一个与信息价格成正比、与该方向上单位条件方差通过其行动所造成的损失成反比的水平。

当某个方向的先验方差已经低于该水平时，他就根本不测量它。

第二个答案告诉他*应测量什么*。

他用先验协方差 $\Sigma$ 对状态作白化处理，并测量 $\Sigma^{1/2} Q \Sigma^{1/2}$ 的特征向量，其中 $Q$ 衡量单位条件方差通过其行动所造成的损失。

这些特征向量一般既不是 $\Sigma$ 的特征向量，也不是 $Q$ 的特征向量。

这两个答案都源自 {cite:t}`Wonham1968` 为带有外生信号的线性二次控制问题所证明的分离性质，而 {cite:t}`Turmuhambetova2005` 将其推广到决策者自行选择信号的问题。

分离性质使得隐藏状态的条件均值和条件协方差足以作为决策者选择的充分统计量。

条件协方差此后的演化不涉及已实现的数据，因此注意力计划求解的是一个确定性控制问题。

本讲座的结构如下。

*三个控制问题* 提出了完全信息、部分信息和内生信息三个问题。

*衡量信息流* 以香农互信息为信号定价。

*滤波器与信息账单* 写出了价格所应用的递归式。

*分离性* 陈述了使条件均值和协方差成为充分统计量的性质。

*信号与测量误差* 把信号的选择解读为测量误差的选择。

*不精确的代价* 推导了不精确估计对面临二次收益的决策者所造成的损失。

*应以多高精度测量* 回答第一个问题，*应测量什么* 回答第二个问题。

*前沿* 描绘了所购信息与所承受损失之间的曲线。

*动态问题* 让今天购买的精度降低明天的先验协方差。

*图尔穆哈别托娃的连续时间速率* 在周期缩短时还原出她的公式。

*图尔穆哈别托娃的应用* 报告了她在永久收入和投资组合方面的结果。

*注意力与稳健性* 将她的决策者与 {doc}`lq_robust_smoothing` 和 {doc}`robust_permanent_income` 中的稳健决策者进行比较。

{doc}`inattentive_permanent_income` 把这套工具带入 {doc}`lq_permanent_income` 的永久收入模型中，在那里，秩约束 {eq}`ri_Q_rank` 使消费者只剩下一个需要购买的数值，以及一个他停止购买的闭式价格。

### 信息作为一种定价商品

{doc}`information_projections` 表明，互信息是联合分布相对于其边缘分布乘积的 KL 散度，因而也是 m-投影的值。

{cite:t}`Sims2003` 和 {cite:t}`Turmuhambetova2005` 向决策者收取这种散度的费用。

因此决策者购买的是散度，必须决定把它花在状态空间的哪些方向上。

{doc}`information_projections` 在其熵正则化传输问题中以同样的方式为互信息定价，在那里，一个调度者为每纳特信息支付一个价格，该信息衡量一个单位的目的地携带了多少关于其来源的信息。

在那里，决策者选择的是起点和终点的联合分布。

{doc}`ramsey_projection` 为一个计量经济学问题计算了同类的 m-投影，将一个随机增长模型对增长率所隐含的分布投影到一个五参数的高斯分布族上。

该投影位于该族的边界处，在那里，某一参数的一阶条件变成了不等式，正如 {eq}`ri_general` 在决策者此处未加测量的方向上所呈现的那样。

### 相关讲座

本讲座使用了 {doc}`kalman` 和 {doc}`kalman_2` 中的滤波递归式，以及 {doc}`lqcontrol` 中的二次损失函数。

{doc}`divergence_measures` 描述了衡量该价格的 KL 散度。

{doc}`gallant_tauchen` 探讨当计量经济学家无法写出似然函数时，应匹配数据集的哪些特征。

他的矩条件是 KL 散度的负梯度，他用这些矩条件自身协方差的逆来加权，而此处的决策者在对方向排序之前是用先验协方差 $\Sigma$ 来加权 $Q$ 的。

这两种加权方式回答的是不同的问题，没有共享的定理，但两者都是用统计问题本身提供的单位、而非模型自身坐标系中的单位来衡量一种敏感性。

{doc}`blackwell_kihlstrom` 对统计实验进行排序，并表明贝叶斯后验熵的预期下降量等于信号与状态之间的互信息。

该文中的实验只有有限多个结果；而此处的决策者选择的是一个高斯实验，由 {eq}`ri_gauss_mi` 定价。

{doc}`pricing_information` 则站在交易的另一方：拥有数据的垄断者设计她出售的实验并为其定价，而此处的决策者面对的是建模者固定的价格 $\theta$。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
```

## 三个控制问题

{cite:t}`Turmuhambetova2005` 在连续时间中提出了三个问题。

我们在离散时间中提出它们，因为 {doc}`kalman` 和 {doc}`lqcontrol` 都是在离散时间中工作的，我们将在后面的小节中还原她的连续时间公式。

一个隐藏状态 $z_t \in \mathbb{R}^n$ 按以下方式演化

```{math}
:label: ri_state

z_{t+1} = A z_t + C w_{t+1}, \qquad w_{t+1} \sim \mathcal{N}(0, I_k) ,
```

其中 $z_0 \sim \mathcal{N}(\bar z_0, \Sigma_0)$，$\bar z_0$ 为先验均值，$\Sigma_0$ 为先验协方差。

$A$ 的特征值决定了 $z$ 的持续性；矩阵 $C$ 描述了 $k$ 维冲击 $w_{t+1}$ 如何在 $t+1$ 时刻影响 $z$。

决策者选择行动 $u_t$，并获得贴现收益 $E \sum_{t \geq 0} \beta^t U(u_t, z_t)$。

在**完全信息问题**中，他在选择 $u_t$ 之前观察到 $z_t$。

在**部分信息问题**中，他观察到一个信号

$$
s_t = D z_t + \varepsilon_t , \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma_{ss}) ,
$$

其中矩阵 $D$ 和噪声协方差 $\Sigma_{ss}$ 由建模者固定。

在**内生信息问题**中，他观察到一个额外的信号

```{math}
:label: ri_signal

y_t = G_t z_t + v_t , \qquad v_t \sim \mathcal{N}(0, I_m) ,
```

并且他选择矩阵 $G_t$。

$G_t$ 的行规定了决策者所测量的 $z_t$ 的线性组合，每一行的大小则决定了他测量该组合的精度。

他为 $y_t$ 所携带的关于 $z_t$ 的每单位信息支付价格 $\theta > 0$。

{cite:t}`Sims2003` 并不向决策者收费，而是限制他的处理能力，{ref}`ri_ex_capacity` 表明，在单期问题中 $\theta$ 正是容量约束上的乘数。

他的问题是

```{math}
:label: ri_problem

\max_{\{u_t, G_t\}} E \sum_{t \geq 0} \beta^t \bigl[ U(u_t, z_t) - \theta \, \mathcal{I}_t \bigr] ,
```

其中 $\mathcal{I}_t$ 是 $y_t$ 在决策者已有信息之外额外提供的关于 $z_t$ 的信息量，其定义见下一节。

这三个问题从上下两方面界定了决策者的福利：完全信息问题给予他的多于他能买到的，部分信息问题只给予他建模者交给他的东西，而内生信息问题则把他置于两者之间、由 $\theta$ 所选定的一个位置。

{cite:t}`Turmuhambetova2005` 把决策者限制在高斯信道中，我们也是如此。

在所有信道中最优的信道取决于 $U$ 的形式，而 {cite:t}`Turmuhambetova2005` 并未构造出它。

## 衡量信息流

{cite:t}`shannon1948mathematical` 用熵 $H(Z) = -E[\log p(Z)]$ 衡量具有密度 $p$ 的随机向量 $Z$ 中的不确定性，并用下式衡量 $Y$ 所携带的关于 $Z$ 的信息

```{math}
:label: ri_mutual

I(Z; Y) = H(Z) - H(Z \mid Y) .
```

{doc}`information_projections` 把同一量写成 KL 散度

$$
I(Z; Y) = D\bigl( p_{Z,Y} \, \| \, p_Z \, p_Y \bigr) ,
$$

即 $(Z,Y)$ 的联合分布相对于其边缘分布乘积的散度，这正是 $p_{Z,Y}$ 投影到使 $Z$ 与 $Y$ 独立的分布族上的 m-投影所达到的散度值。

一个容量为 $\kappa = \max I(Z;Y)$ 的信道能以任意小的错误频率传输熵率 $H < \kappa$ 的信源，而任何编码都无法达到 $H(Z \mid Y) < H - \kappa$。

香农的编码定理使互信息成为一个物理信道能够承载的速率。

没有其他统计依赖性度量能够为物理信道的承载能力设定界限。

对于联合正态的 $Z$ 和 $Y$，

```{math}
:label: ri_gauss_mi

I(Z;Y) = \tfrac{1}{2} \bigl( \log \det \operatorname{Var}(Z) - \log \det \operatorname{Var}(Z \mid Y) \bigr) .
```

$Z$ 的协方差椭球体体积与 $\sqrt{\det \operatorname{Var}(Z)}$ 成正比，因此决策者支付的是信号使该体积缩小的倍数的对数。

## 滤波器与信息账单

记 $\mathcal{F}_t$ 为决策者在第 $t$ 期（含第 $t$ 期的信号）为止所见到的内容。

记 $\Sigma_t = \operatorname{Var}(z_t \mid \mathcal{F}_{t-1})$ 为他看到第 $t$ 期信号之前隐藏状态的协方差，$\hat\Sigma_t = \operatorname{Var}(z_t \mid \mathcal{F}_t)$ 为他看到这些信号之后的协方差。

针对联合正态向量的贝叶斯法则，是把每个条件独立的信号所贡献的精度加到先验精度上。

记 $K_t = G_t^\top G_t$ 为内生信号所贡献的精度，则

```{math}
:label: ri_filter_post

\hat\Sigma_t^{-1} = \Sigma_t^{-1} + D^\top \Sigma_{ss}^{-1} D + K_t ,
```

状态递归式 {eq}`ri_state` 把协方差向前推进，

```{math}
:label: ri_filter_pred

\Sigma_{t+1} = A \hat\Sigma_t A^\top + C C^\top .
```

方程 {eq}`ri_filter_post` 和 {eq}`ri_filter_pred` 就是 {doc}`kalman` 中的卡尔曼递归式，只是这里的 $K_t$ 是被选择而非给定的。

{doc}`kalman` 用增益矩阵而非精度来写更新步骤，伍德伯里恒等式把它的形式转化为 {eq}`ri_filter_post`。

在下文中我们设 $D = 0$，使内生信号成为决策者的唯一信息来源。

决策者的选择仅通过 $K_t$ 发挥作用，而 $K_t = G_t^\top G_t$ 是秩至多为 $m$ 的半正定矩阵。

让他选择 $G_t$ 的行数 $m$，就使得可达的后验恰好是满足 $0 \prec \hat\Sigma_t \preceq \Sigma_t$ 的所有 $\hat\Sigma_t$。

将 {eq}`ri_filter_post` 代入 {eq}`ri_gauss_mi` 即为信号定价，

```{math}
:label: ri_bill

\mathcal{I}_t = \tfrac{1}{2} \log \det \bigl( I + \Sigma_t K_t \bigr)
= \tfrac{1}{2} \bigl( \log \det \Sigma_t - \log \det \hat\Sigma_t \bigr) .
```

我们称 $\theta \mathcal{I}_t$ 为信息账单。

同时也看到外生信号的决策者，支付的是 {eq}`ri_bill`，只是把 $\Sigma_t$ 替换为仅由外生信号给出的后验。

以自然对数计，$\mathcal{I}_t$ 的单位是纳特，$\log 2$ 纳特为一比特。

{cite:t}`Sims2003` 以比特报告容量。

账单的三种表达式彼此一致。

```{code-cell} ipython3
rng = np.random.default_rng(0)
n, m = 3, 2
root = rng.normal(size=(n, n))
Σ = root @ root.T + 0.3 * np.eye(n)
G = rng.normal(size=(m, n))
K = G.T @ G

Σ_hat = np.linalg.inv(np.linalg.inv(Σ) + K)

print(f"from the two determinants  {0.5 * (np.linalg.slogdet(Σ)[1] - np.linalg.slogdet(Σ_hat)[1]):.10f}")
print(f"as log det(I + Σ K)       {0.5 * np.linalg.slogdet(np.eye(n) + Σ @ K)[1]:.10f}")
print(f"as log det(I + G Σ G')    {0.5 * np.linalg.slogdet(np.eye(m) + G @ Σ @ G.T)[1]:.10f}")
```

第三种表达式是 $m \times m$ 的，而非 $n \times n$，当决策者只测量一个长状态向量中的少数几个组合时，这一点很重要。

## 分离性

{cite:t}`Wonham1968` 证明了，面对外生线性高斯信号和二次收益的决策者，可以只关注依赖于隐藏状态条件均值的控制策略。

一个自己选择信号的决策者会使这一结论受到威胁，因为他对 $G_t$ 的选择会改变他将获得的信息，他可能利用这一选择构造出一个均值和协方差无法概括的滤波序列。

{cite:t}`Turmuhambetova2005` 证明了他这样做并不能获得任何好处。

她的定理 5.8 指出，对适应于已观测历史的控制所取的上确界，等于对适应于已观测状态、外生信号以及滤波均值 $\hat z_t$ 的控制所取的上确界，她的证明依循 {cite:t}`MillerRunggaldier1997`。

设 $D = 0$ 则只剩下 $(\hat z_t, \hat\Sigma_t)$。

证明反转了滤波器：从 $\hat z$ 和已观测状态的递归式出发，她恢复出创新过程，因而两个滤波序列是一致的。

{doc}`kalman_2` 构造了一个创新表示，{doc}`kalman_filter_var` 推导出了一个。

她的定理要求初始条件协方差是正定的，这使得反转过程有良好的定义。

她要求状态在 $z$ 中线性演化，其冲击的协方差不依赖于 $z$，并且 $z$ 的条件分布是高斯的。

她并不要求 $U$ 是二次的，而在她的应用中它确实不是。

后验协方差 $\hat\Sigma_t$ 作为一个状态进入决策者的问题，而递归式 {eq}`ri_filter_post` 和 {eq}`ri_filter_pred` 使其移动而不涉及已实现的信号。

因此注意力计划求解的是协方差矩阵上的一个确定性控制问题。

## 信号与测量误差

{cite:t}`Turmuhambetova2005` 在她的第 6 节中给出了她的问题的第二种解读。

设决策者观察到 $\tilde y_t = z_t + \tilde v_t$，其中 $\tilde v_t \sim \mathcal{N}(0, \Sigma_{yy})$，并让他选择自己测量误差的协方差 $\Sigma_{yy}$。

在以下条件下两个问题是一致的

```{math}
:label: ri_equivalence

\Sigma_{yy}^{-1} = G_t^\top G_t = K_t .
```

一个购买容量的决策者和一个购买精确仪器的决策者，求解的是同一个问题。

第二种解读把该问题直接与 {doc}`kalman` 联系起来：决策者运行一个卡尔曼滤波器，其信噪比由他自己选定，而他为这一选择付费。

秩为 $r < n$ 的奇异 $K_t$ 对应于在 $n - r$ 个方向上具有无穷方差的测量误差，也就是说，决策者完全忽略了这些方向。

(ri_cost)=
## 不精确的代价

分离性使我们能够在不携带行动 $u_t$ 的情况下研究注意力计划，只要我们知道不精确所带来的代价。

设收益为二次函数 $U(u_t, z_t) = -(z_t^\top R z_t + u_t^\top H u_t)$，其中 $R \succeq 0$ 且 $H \succ 0$，并设行动推动状态变化，

```{math}
:label: ri_lq_state

z_{t+1} = A z_t + B u_t + C w_{t+1} .
```

我们用 $H$ 表示 {doc}`lqcontrol` 中称为 $Q$ 的矩阵，因为此处的 $Q$ 表示 {eq}`ri_decomposition` 中加在条件协方差上的权重，而香农的熵 $H(\cdot)$ 带有一个此处的 $H$ 不具有的参数。

设 $P$ 求解 {doc}`lqcontrol` 中的里卡蒂方程，

```{math}
:label: ri_riccati

P = R + \beta A^\top P A - \beta^2 A^\top P B (H + \beta B^\top P B)^{-1} B^\top P A ,
```

设 $F = \beta (H + \beta B^\top P B)^{-1} B^\top P A$ 为 $P$ 给出的反馈矩阵。

最大化 $U$ 等价于最小化损失 $z_t^\top R z_t + u_t^\top H u_t$，从此以后我们以损失来讨论。

一个观察到 $z_t$ 的决策者设定 $u_t = -F z_t$，并承受预期损失

```{math}
:label: ri_full_info

L_{\text{full}} = \bar z_0^\top P \bar z_0 + \operatorname{tr}(P \Sigma_0) + \frac{\beta}{1 - \beta} \operatorname{tr}(P C C^\top) ,
```

其中期望取自第 0 期的先验 $z_0 \sim \mathcal{N}(\bar z_0, \Sigma_0)$，最后一项是 {doc}`lqcontrol` 推导出的冲击 $C w_{t+1}$ 的价格。

一个只观察自己信号的决策者设定 $u_t = -F \hat z_t$，并承受

```{math}
:label: ri_decomposition

L_{\text{full}} + \sum_{t \geq 0} \beta^t \operatorname{tr}(Q \hat\Sigma_t) ,
\qquad
Q = R + \beta A^\top P A - P .
```

是分离性而非确定性等价性，允许 $u_t = -F \hat z_t$ 成立。

{cite:t}`Wonham1968` 保持 $F$ 不变，而将 $z_t$ 替换为其条件均值，而 {doc}`lqcontrol` 把"确定性等价"一词留给另一种性质，即 $F$ 不依赖于 $C$。

项 $L_{\text{full}}$ 不涉及注意力计划，因此 $\operatorname{tr}(Q \hat\Sigma_t)$ 就是不精确性的全部代价。

当 $\beta \rho(A)^2 < 1$ 时该求和收敛，而购买较少精度的决策者需要这一条件，因为此时 $\Sigma_t$ 的增长方式类似 $A^t \Sigma_0 (A^\top)^t$。

四个步骤可以得出 {eq}`ri_decomposition`。

第一步，记 $e_t = z_t - \hat z_t$ 为滤波误差。

因为 $\hat z_t$ 是条件期望，所以 $e_t$ 与 $\mathcal{F}_t$ 的任何函数正交，特别地与 $\hat z_t$ 正交，因此 $E[z_t^\top R z_t] = E[\hat z_t^\top R \hat z_t] + \operatorname{tr}(R \hat\Sigma_t)$。

同样的正交性在每一期都把损失分解为由决策者自身估计承载的部分和由其误差承载的部分。

第二步，滤波均值遵循 $\hat z_{t+1} = (A - BF) \hat z_t + \eta_{t+1}$，其中 $\eta_{t+1}$ 是第 $(t+1)$ 期信号所带来的新信息。

全方差公式 $\Sigma_{t+1} = \hat\Sigma_{t+1} + \operatorname{Var}(\hat z_{t+1} \mid \mathcal{F}_t)$ 给出 $\eta_{t+1}$ 的协方差为 $\Sigma_{t+1} - \hat\Sigma_{t+1}$。

同样的恒等式在第 0 期给出 $\hat z_0$ 的均值为 $\bar z_0$，方差为 $\Sigma_0 - \hat\Sigma_0$。

第三步，关于 $\hat z$ 的问题带有与完全信息问题相同的 $A$、$B$、$R$、$H$，因此 $F$ 同样求解了它，其值为

$$
\bar z_0^\top P \bar z_0 + \operatorname{tr}\bigl(P (\Sigma_0 - \hat\Sigma_0)\bigr)
+ \sum_{t \geq 0} \beta^{t+1} \operatorname{tr}\bigl(P (\Sigma_{t+1} - \hat\Sigma_{t+1})\bigr) .
$$

第四步，加上第一步中的 $\sum_t \beta^t \operatorname{tr}(R \hat\Sigma_t)$。

含 $P$ 的各项相互抵消：$-\operatorname{tr}(P \hat\Sigma_0) - \sum_{t \geq 0} \beta^{t+1} \operatorname{tr}(P \hat\Sigma_{t+1})$ 合并为 $-\sum_{t \geq 0} \beta^t \operatorname{tr}(P \hat\Sigma_t)$。

代入 $\Sigma_{t+1} = A \hat\Sigma_t A^\top + C C^\top$，把 $\sum_{t \geq 0}\beta^{t+1}\operatorname{tr}(P\Sigma_{t+1})$ 转化为 $\sum_{t \geq 0}\beta^{t+1}\operatorname{tr}(A^\top PA\,\hat\Sigma_t)$ 加上几何级数 $\tfrac{\beta}{1-\beta}\operatorname{tr}(PCC^\top)$。

于是 $\hat\Sigma_t$ 的系数为 $R - P + \beta A^\top P A$，这正是 $Q$。

里卡蒂方程 {eq}`ri_riccati` 以另外两种方式写出了该系数，

```{math}
:label: ri_Q

Q = \beta^2 A^\top P B (H + \beta B^\top P B)^{-1} B^\top P A = \beta A^\top P B F ,
```

因此无需额外假设即可得 $Q \succeq 0$。

把 $A^\top P B = \beta^{-1} F^\top(H + \beta B^\top P B)$ 代入 {eq}`ri_Q`，得到第三种写法，

```{math}
:label: ri_Q_rank

Q = F^\top (H + \beta B^\top P B) F ,
```

它将 $Q$ 的秩限制为控制变量的数目，因为 $H + \beta B^\top PB$ 是正定的，其维数等于 $u_t$ 的维数。

因此一个拥有 $m$ 个控制变量的决策者，无论 $n$ 有多大，最多只会购买关于状态的 $m$ 个线性组合的信息，而这些组合正是他自己决策规则的各行。

{doc}`inattentive_permanent_income` 处理了 $m = 1$ 的情形，在那里他购买的单一组合就是他自己的财富。

当 $B = 0$ 时 $Q$ 消失。

一个无法根据所学采取行动的决策者，无论他对 $z_t$ 多么不确定，都不会购买任何信息。

因此 $Q$ 对状态某一方向的加权，取决于该方向上单位条件方差通过行动所造成的损失，而非 $R$ 对该方向赋予的权重。

```{code-cell} ipython3
def riccati(A, B, R, H, β, tol=1e-15, max_iter=200_000):
    """Iterate the Riccati equation and return P and the feedback gain F."""
    P = R.copy()
    for _ in range(max_iter):
        S = H + β * B.T @ P @ B
        P_new = R + β * A.T @ P @ A - β**2 * A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A)
        if np.max(np.abs(P_new - P)) < tol:
            P = P_new
            break
        P = P_new
    return P, β * np.linalg.solve(H + β * B.T @ P @ B, B.T @ P @ A)

rng = np.random.default_rng(7)
A_lq = rng.normal(size=(3, 3)) * 0.4 + np.diag([0.8, 0.5, 0.9])
B_lq = rng.normal(size=(3, 2)) * 0.6
C_lq = rng.normal(size=(3, 2)) * 0.5
R_lq, H_lq, β_lq = np.diag([1.0, 2.0, 0.5]), np.eye(2) * 0.7, 0.95

P_lq, F_lq = riccati(A_lq, B_lq, R_lq, H_lq, β_lq)
Q_lq = R_lq + β_lq * A_lq.T @ P_lq @ A_lq - P_lq
S_lq = H_lq + β_lq * B_lq.T @ P_lq @ B_lq

print(f"eigenvalues of Q: {np.round(np.linalg.eigvalsh(Q_lq), 6)}")
print(f"Q equals β A'PB F:           "
      f"{np.allclose(Q_lq, β_lq * A_lq.T @ P_lq @ B_lq @ F_lq)}")
print(f"Q equals β² A'PB S^(-1) B'PA: "
      f"{np.allclose(Q_lq, β_lq**2 * A_lq.T @ P_lq @ B_lq @ np.linalg.solve(S_lq, B_lq.T @ P_lq @ A_lq))}")
```

设 $B = 0$ 即可验证这一点。

```{code-cell} ipython3
P_0, _ = riccati(A_lq, np.zeros((3, 1)), R_lq, np.array([[1.0]]), β_lq)
Q_0 = R_lq + β_lq * A_lq.T @ P_0 @ A_lq - P_0
print(f"with B = 0, the largest entry of Q is {np.max(np.abs(Q_0)):.2e}")
```

推演 $\hat z_t$ 的均值和方差，可以验证第三步和第四步中各项的相互抵消。

该验证将前两步的结论视为既定，因为它是根据 $\operatorname{tr}(R \hat\Sigma_t)$ 和 $\Sigma_{t+1} - \hat\Sigma_{t+1}$ 计算损失的，而不是根据 $z_t$ 与 $\hat z_t$ 的联合分布。

```{code-cell} ipython3
def covariance_path(K, Σ_0, A, C, T):
    """Prior and posterior covariances under a constant precision K."""
    Σ, priors, posts = Σ_0.copy(), [], []
    for _ in range(T):
        priors.append(Σ)
        Σ_hat = np.linalg.inv(np.linalg.inv(Σ) + K)
        posts.append(Σ_hat)
        Σ = A @ Σ_hat @ A.T + C @ C.T
    return priors, posts

def exact_loss(K, Σ_0, zbar_0, A, B, C, R, H, β, F, T=3000):
    """Discounted loss under the policy u = -F ẑ, from first and second moments."""
    priors, posts = covariance_path(K, Σ_0, A, C, T)
    ABF, m, V, loss = A - B @ F, zbar_0.copy(), priors[0] - posts[0], 0.0
    for t in range(T - 1):
        loss += β**t * (m @ R @ m + np.trace(R @ (V + posts[t]))
                        + (F @ m) @ H @ (F @ m) + np.trace(F.T @ H @ F @ V))
        m = ABF @ m
        V = ABF @ V @ ABF.T + (priors[t + 1] - posts[t + 1])
        if β**t < 1e-14:
            break
    return loss

def decomposed_loss(K, Σ_0, zbar_0, A, C, β, P, Q, T=3000):
    """The full-information loss and the loss from imprecision."""
    _, posts = covariance_path(K, Σ_0, A, C, T)
    full = zbar_0 @ P @ zbar_0 + np.trace(P @ Σ_0) + β / (1 - β) * np.trace(P @ C @ C.T)
    return full, sum(β**t * np.trace(Q @ posts[t]) for t in range(T))

Σ_0 = np.eye(3) * 1.5
zbar_0 = np.array([1.0, -2.0, 0.5])     # a prior mean away from the origin
G_lq = rng.normal(size=(2, 3)) * 0.8

print(f"{'attention plan':<20}{'exact loss':>13}{'full info':>12}{'imprecision':>13}{'sum':>13}")
for name, K_try in (("K = G'G, rank two", G_lq.T @ G_lq),
                    ("K = 0", np.zeros((3, 3))),
                    ("K = 50 I", np.eye(3) * 50.0)):
    e = exact_loss(K_try, Σ_0, zbar_0, A_lq, B_lq, C_lq, R_lq, H_lq, β_lq, F_lq)
    f, a = decomposed_loss(K_try, Σ_0, zbar_0, A_lq, C_lq, β_lq, P_lq, Q_lq)
    print(f"{name:<20}{e:>13.6f}{f:>12.6f}{a:>13.6f}{f + a:>13.6f}")

print(f"\nthe prior mean contributes zbar_0' P zbar_0 = {zbar_0 @ P_lq @ zbar_0:.6f} to every row")
```

三个求和值分别还原出三个精确损失值。

## 应以多高的精度测量

{eq}`ri_decomposition` 所提出的单期问题是

```{math}
:label: ri_static

\min_{K \succeq 0} \ \operatorname{tr}\bigl(Q (\Sigma^{-1} + K)^{-1}\bigr) + \tfrac{\theta}{2} \log \det (I + \Sigma K) .
```

取 $\Sigma = \operatorname{diag}(\sigma_1^2, \ldots, \sigma_n^2)$ 和 $Q = \operatorname{diag}(q_1, \ldots, q_n)$，并设决策者在方向 $i$ 上花费 $r_i$ 纳特。

根据 {eq}`ri_bill`，花费 $r_i$ 纳特能把条件方差缩减到 $\hat\sigma_i^2 = \sigma_i^2 e^{-2 r_i}$，于是 {eq}`ri_static` 变为

$$
\min_{r \geq 0} \ \sum_i q_i \sigma_i^2 e^{-2 r_i} + \theta \sum_i r_i .
$$

关于 $r_i$ 的一阶条件为 $-2 q_i \sigma_i^2 e^{-2 r_i} + \theta = 0$，因此

```{math}
:label: ri_waterfill

\hat\sigma_i^2 = \min\Bigl( \sigma_i^2, \ \frac{\theta}{2 q_i} \Bigr) ,
\qquad
r_i = \max\Bigl( 0, \ \tfrac{1}{2} \log \frac{2 q_i \sigma_i^2}{\theta} \Bigr) .
```

决策者在他所测量的各方向上，使 $q_i \hat\sigma_i^2$ 均等于 $\theta/2$。

当 $2 q_i \sigma_i^2 \leq \theta$ 时，他根本不测量方向 $i$。

率失真理论称 {eq}`ri_waterfill` 为逆注水法，{cite:t}`CoverThomas2006` 为均方误差准则下的高斯信源推导出了它。

理性不关注加入了权重 $q_i$。

决策者是以损失单位而非条件方差本身来均等化条件方差。

```{code-cell} ipython3
def water_fill(σ2, q, θ):
    """Posterior variances and nats spent, from the reverse water-filling rule."""
    σ2, q = np.asarray(σ2, dtype=float), np.asarray(q, dtype=float)
    post = np.minimum(σ2, θ / (2 * q))
    return post, 0.5 * np.log(σ2 / post)

σ2 = np.array([4.0, 1.0, 0.5, 0.2])
q = np.array([1.0, 3.0, 0.4, 2.0])
θ = 1.0

post, r = water_fill(σ2, q, θ)
for i in range(len(σ2)):
    print(f"direction {i}:  prior {σ2[i]:.3f}   weight {q[i]:.1f}   "
          f"nats {r[i]:.4f}   posterior {post[i]:.4f}   q*posterior {q[i]*post[i]:.4f}")
```

决策者忽略了方向 2 和方向 3，而在他测量的方向上，乘积 $q_i \hat\sigma_i^2$ 均为 $0.5$。

对 {eq}`ri_static` 应用通用优化器可以还原出该规则。

```{code-cell} ipython3
def static_loss(r, σ2, q, θ):
    return np.sum(q * σ2 * np.exp(-2 * np.asarray(r))) + θ * np.sum(r)

res = minimize(static_loss, np.full(len(σ2), 0.1), args=(σ2, q, θ),
               bounds=[(0, None)] * len(σ2), tol=1e-14)
print(f"rule      nats {np.round(r, 6)}   loss {static_loss(r, σ2, q, θ):.10f}")
print(f"optimizer nats {np.round(res.x, 6)}   loss {res.fun:.10f}")
```

方向 0 具有最大的先验方差，方向 1 具有最大的权重，二者都获得了关注。

方向 3 的权重大于方向 0，但未获得任何关注，因为其先验方差已经足够小，以至于 $2 q_3 \sigma_3^2 = 0.8$ 低于 $\theta = 1$。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Attention and the price of information
    name: fig-ri-waterfill
---
θ_grid = np.linspace(0.02, 6.0, 400)
nats = np.array([water_fill(σ2, q, t)[1] for t in θ_grid])
posts = np.array([water_fill(σ2, q, t)[0] for t in θ_grid])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i in range(len(σ2)):
    lab = rf"$\sigma^2={σ2[i]}$, $q={q[i]}$"
    axes[0].plot(θ_grid, nats[:, i], lw=2, label=lab)
    axes[1].plot(θ_grid, posts[:, i], lw=2, label=lab)
axes[0].set_xlabel(r"price of information $\theta$")
axes[0].set_ylabel("nats spent")
axes[1].set_xlabel(r"price of information $\theta$")
axes[1].set_ylabel("conditional variance")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

{numref}`fig-ri-waterfill` 显示每个方向在价格 $\theta = 2 q_i \sigma_i^2$ 处退出决策者的关注范围，在该价格之上，其条件方差保持在先验值不变。

(ri_directions)=
## 应测量什么

没有任何要求使得 $Q$ 和 $\Sigma$ 必须在同一坐标系中为对角矩阵，而当它们不是时，决策者所测量的是 $z$ 各分量的线性组合。

设 $\Sigma^{1/2}$ 为 $\Sigma$ 的对称平方根，设

```{math}
:label: ri_whitened

\tilde Q = \Sigma^{1/2} Q \Sigma^{1/2} = U \Lambda U^\top , \qquad \Lambda = \operatorname{diag}(\lambda_1, \ldots, \lambda_n) ,
```

为其特征分解。

记 $\Pi = \Sigma^{-1/2} \hat\Sigma \, \Sigma^{-1/2}$ 为白化后的后验，它满足 $0 \prec \Pi \preceq I$，问题 {eq}`ri_static` 变为

$$
\min_{0 \prec \Pi \preceq I} \ \operatorname{tr}(\tilde Q \Pi) - \tfrac{\theta}{2} \log \det \Pi .
$$

我们用 $\Pi$ 而非 $P$ 来表示，因为 $P$ 已经用于求解里卡蒂方程 {eq}`ri_riccati`。

该目标函数关于 $\Pi$ 是凸的，其梯度为 $\tilde Q - \tfrac{\theta}{2} \Pi^{-1}$。

令梯度为零得 $\Pi = \tfrac{\theta}{2} \tilde Q^{-1}$，这是标量规则 $\hat\sigma_i^2 = \theta / 2 q_i$ 的矩阵版本。

当 $\tfrac{\theta}{2\lambda_i}$ 超过一时约束 $\Pi \preceq I$ 在该方向上生效，其乘数将 $\Pi$ 在该方向上的特征值推至一，因此

```{math}
:label: ri_general

\Pi^* = U \operatorname{diag}\bigl( \min(1, \theta / 2\lambda_i) \bigr) U^\top ,
\qquad
\hat\Sigma^* = \Sigma^{1/2} \Pi^* \Sigma^{1/2} ,
\qquad
K^* = \Sigma^{-1/2} \bigl( (\Pi^*)^{-1} - I \bigr) \Sigma^{-1/2} .
```

记 $\zeta = \Sigma^{-1/2} z$ 为白化状态，其先验协方差为 $I$，损失矩阵为 $\tilde Q$。

决策者在白化坐标系中测量 $\tilde Q$ 的特征向量，并在第 $i$ 个特征向量上花费 $\max(0, \tfrac{1}{2}\log(2\lambda_i/\theta))$ 纳特。

将 $K^*$ 的秩一各项汇总，得

```{math}
:label: ri_rows

K^* = \sum_i d_i \, (\Sigma^{-1/2} u_i) (\Sigma^{-1/2} u_i)^\top ,
\qquad
d_i = \max\Bigl( 0, \ \frac{2 \lambda_i}{\theta} - 1 \Bigr) ,
```

因此决策者对每个 $d_i > 0$ 观察 $\sqrt{d_i} \, (\Sigma^{-1/2} u_i)^\top z$，$G^*$ 的各行即为这些向量。

只有 $K$ 进入 {eq}`ri_filter_post` 和 {eq}`ri_bill`，因此该问题确定了 $K^*$，而 $G^*$ 则可在其各行的正交变换范围内自由选择。

方程 {eq}`ri_rows` 选取了使精度在白化坐标系中对角化的因子分解，不同的特征值 $\lambda_i$ 使得该分解在正负号的意义下是唯一的。

$K^*$ 的秩为满足 $2\lambda_i > \theta$ 的方向数目，我们令 {eq}`ri_signal` 中的 $m$ 足够大以提供相应数目的行。

他测量的既非状态的主成分（即 $\Sigma$ 的特征向量），也非他损失函数赋予最大权重的方向（即 $Q$ 的特征向量）。

矩阵 $\tilde Q$ 将二者结合起来：它的特征值 $\lambda_i$ 报告了在先验协方差对某一方向进行缩放之后，该方向所承载的损失量。

```{code-cell} ipython3
def attention(Σ, Q, θ):
    """Solve the static problem.

    Returns the posterior covariance, the chosen precision K, the nats spent on
    each direction, the eigenvalues of Σ^(1/2) Q Σ^(1/2), and the measured
    combinations Σ^(-1/2) U as columns.
    """
    w, V = np.linalg.eigh(Σ)
    Σ_h = V @ np.diag(np.sqrt(w)) @ V.T
    Σ_mh = V @ np.diag(1 / np.sqrt(w)) @ V.T
    λ, U = np.linalg.eigh(Σ_h @ Q @ Σ_h)
    λ = np.maximum(λ, 0.0)              # eigenvalues of a positive semidefinite matrix
    measured = 2 * λ > θ                # the directions that earn any attention
    safe = np.where(measured, λ, 1.0)
    p = np.where(measured, θ / (2 * safe), 1.0)
    nats = np.where(measured, 0.5 * np.log(2 * safe / θ), 0.0)
    Π = U @ np.diag(p) @ U.T
    Σ_hat = Σ_h @ Π @ Σ_h
    K = Σ_mh @ (U @ np.diag(1 / p - 1) @ U.T) @ Σ_mh
    return Σ_hat, K, nats, λ, Σ_mh @ U       # columns are the measured combinations
```

一个三维示例将该规则与对精度矩阵的直接最小化作比较。

```{code-cell} ipython3
rng = np.random.default_rng(5)
root_Q = rng.normal(size=(3, 3))
Q = root_Q @ root_Q.T
root_Σ = rng.normal(size=(3, 3))
Σ = root_Σ @ root_Σ.T + 0.5 * np.eye(3)
θ = 0.8

Σ_hat, K, nats, λ, dirs = attention(Σ, Q, θ)
rule_value = np.trace(Q @ Σ_hat) + 0.5 * θ * np.linalg.slogdet(np.eye(3) + Σ @ K)[1]

def value_of_factor(x):
    "Objective at K = L L', with L lower triangular read from x."
    L = np.zeros((3, 3))
    L[np.tril_indices(3)] = x
    K_try = L @ L.T
    post = np.linalg.inv(np.linalg.inv(Σ) + K_try)
    return np.trace(Q @ post) + 0.5 * θ * np.linalg.slogdet(np.eye(3) + Σ @ K_try)[1]

best = min((minimize(value_of_factor, rng.normal(size=6) * 0.7,
                     method="L-BFGS-B", tol=1e-14).fun for _ in range(30)))
print(f"eigenvalues of Σ^(1/2) Q Σ^(1/2): {np.round(λ, 5)}")
print(f"nats on each direction:           {np.round(nats, 5)}")
print(f"value from the rule {rule_value:.10f}")
print(f"value from search   {best:.10f}")
```

决策者对其特征值低于 $\theta/2 = 0.4$ 的方向不花费任何资源，$K^*$ 的秩降为二。

他所测量的组合是 $\Sigma^{-1/2} U$ 的各列，在白化坐标系中它们是正交的，但在 $z$ 的坐标系中并非如此。

{ref}`ri_ex_directions` 解出了这些组合退化为 $\Sigma$ 或 $Q$ 的特征向量的两种情形，{ref}`ri_ex_coordinates` 则为限制在 $z$ 自身坐标系中所付出的代价定了价。

```{code-cell} ipython3
unit = dirs / np.linalg.norm(dirs, axis=0)
print("measured combinations (columns), normalized:")
print(np.round(unit, 4))
print(f"\ntheir Gram matrix:\n{np.round(unit.T @ unit, 4)}")
print(f"\nrank of the chosen precision matrix: {np.linalg.matrix_rank(K, tol=1e-8)}")

d = np.maximum(0.0, 2 * λ / θ - 1)
K_rows = sum(d[i] * np.outer(dirs[:, i], dirs[:, i]) for i in range(3))
print(f"K rebuilt from its rank-one terms matches: {np.allclose(K, K_rows)}")
```

## 前沿

改变 $\theta$ 可以描绘出决策者购买的纳特数与他所承受损失之间的前沿。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Information bought against loss borne
    name: fig-ri-frontier
---
θ_f = np.exp(np.linspace(np.log(0.02), np.log(20.0), 500))
rows = [water_fill(σ2, q, t) for t in θ_f]
nats_tot = np.array([r[1].sum() for r in rows])
loss_tot = np.array([(q * r[0]).sum() for r in rows])

fig, ax = plt.subplots()
ax.plot(nats_tot, loss_tot, lw=2)
for t in (0.2, 1.0, 4.0):
    post_t, r_t = water_fill(σ2, q, t)
    ax.plot(r_t.sum(), (q * post_t).sum(), "o", ms=7)
    ax.annotate(rf"$\theta={t}$", (r_t.sum(), (q * post_t).sum()),
                textcoords="offset points", xytext=(8, 6))
ax.set_xlabel("nats bought")
ax.set_ylabel(r"loss $\operatorname{tr}(Q \hat\Sigma)$")
plt.tight_layout()
plt.show()
```

{numref}`fig-ri-frontier` 绘制了这条曲线，率失真理论称之为率失真函数。

{doc}`information_projections` 在其熵正则化传输问题中描绘了同样的曲线，在那里，一个为每纳特支付价格的调度者面对着预期运输成本与其计划的互信息之间的一条凸前沿，其斜率是该价格的负值。

{doc}`blackwell_kihlstrom` 描述了信息瓶颈，它在一个互信息（表示所携带的关于输入的信息）与另一个互信息（表示所携带的关于目标的信息）之间进行权衡，因此其纵轴衡量的是信息量，而非损失。

在价格 $\theta$ 所选定的配置处，前沿以斜率 $-\theta$ 下降。

$\sum_i r_i$ 与 $\sum_i q_i \hat\sigma_i^2$ 都只通过决策者所测量的方向随 $\theta$ 变化，{eq}`ri_waterfill` 给出每个被测量方向有 $\partial (q_i \hat\sigma_i^2) / \partial\theta = 1/2$ 和 $\partial r_i / \partial\theta = -1/(2\theta)$。

```{code-cell} ipython3
h = 1e-6
total_loss = lambda t: (q * water_fill(σ2, q, t)[0]).sum()
total_nats = lambda t: water_fill(σ2, q, t)[1].sum()

print(f"{'θ':>7}{'nats':>9}{'loss':>9}{'slope':>11}{'-θ':>9}")
for t in (0.3, 0.9, 1.0, 2.5):
    slope = (total_loss(t + h) - total_loss(t - h)) / (total_nats(t + h) - total_nats(t - h))
    print(f"{t:>7.2f}{total_nats(t):>9.4f}{total_loss(t):>9.4f}{slope:>11.6f}{-t:>9.4f}")
```

## 动态问题

根据 {eq}`ri_filter_pred`，$t$ 期购买的精度会降低 $t+1$ 期的先验协方差，因此一个前瞻的决策者购买的精度会多于静态规则 {eq}`ri_waterfill` 所规定的。

取 $A = \operatorname{diag}(a_1, \ldots, a_n)$，$CC^\top = \operatorname{diag}(c_1^2, \ldots, c_n^2)$，以及 $Q = \operatorname{diag}(q_1, \ldots, q_n)$。

这样 $z$ 的各分量就独立演化，协方差保持对角，问题分解为 $n$ 个标量问题。

这三个假设是对该问题的限制，而非对其的归一化处理。

方程 {eq}`ri_Q` 由 $A^\top P B (H + \beta B^\top PB)^{-1} B^\top P A$ 构建 $Q$，即便 $R$ 和 $A$ 是对角的，对一般的 $B$ 该表达式也不是对角的，因此面对 {eq}`ri_lq_state` 的决策者通常求解的是关于 $\hat\Sigma_t$ 的矩阵问题，而非 $n$ 个标量问题。

我们选取可分离的情形，以隔离出持续性的效应。

固定一个分量，省去其下标，记 $h_t$ 为其后验方差，$\sigma_t^2 = a^2 h_{t-1} + c^2$ 为其先验方差。

决策者求解

```{math}
:label: ri_dynamic

V(\sigma^2) = \min_{0 < h \leq \sigma^2} \ q h + \tfrac{\theta}{2} \bigl( \log \sigma^2 - \log h \bigr) + \beta V(a^2 h + c^2) .
```

在约束 $h \leq \sigma^2$ 每期都松弛的情况下，$\sigma^2$ 只通过 $\tfrac{\theta}{2}\log\sigma^2$ 进入 {eq}`ri_dynamic`，因此包络条件给出 $V'(\sigma^2) = \theta / (2 \sigma^2)$。

在约束生效之处，$\sigma^2$ 也通过选择集进入问题，此时 $V'(\sigma^2) = q + \beta a^2 V'(a^2 \sigma^2 + c^2)$。

在内点 $h$ 处对 {eq}`ri_dynamic` 求导并利用包络条件，得到欧拉方程

```{math}
:label: ri_euler

q - \frac{\theta}{2 h_t} + \frac{\beta \theta a^2}{2 (a^2 h_t + c^2)} = 0 .
```

第三项是今天的精度为明天所节省的费用，它随 $a^2$ 上升。

方程 {eq}`ri_euler` 是关于 $h_t$ 的一个不涉及 $t$ 的二次方程，因此决策者从

```{math}
:label: ri_ss

2 q a^2 (h^*)^2 + \bigl[ 2 q c^2 - \theta a^2 (1 - \beta) \bigr] h^* - \theta c^2 = 0
```

的首个满足 $\sigma_t^2 \geq h^*$ 的时期开始，将后验方差保持在 $h^*$。

该二次方程有一个正根，因为 $c^2 > 0$ 使其首项系数为正、常数项为负。

在 {eq}`ri_euler` 中设 $\beta = 0$ 或 $a = 0$，可还原出静态规则 $h = \theta / 2q$。

```{code-cell} ipython3
def steady_state(a, c2, q, θ, β):
    """Posterior variance that the Euler equation holds fixed."""
    if a == 0:
        return min(c2, θ / (2 * q))
    k2 = 2 * q * a**2                             # coefficients of the quadratic
    k1 = 2 * q * c2 - θ * a**2 * (1 - β)
    k0 = -θ * c2
    h = (-k1 + np.sqrt(k1 * k1 - 4 * k2 * k0)) / (2 * k2)
    return min(h, c2 / (1 - a**2)) if a**2 < 1 else h

c2, q, θ, β = 1.0, 1.0, 1.0, 0.95
for a in (0.0, 0.5, 0.9, 0.99):
    h = steady_state(a, c2, q, θ, β)
    prior = a**2 * h + c2
    print(f"a = {a:4.2f}:  prior {prior:.5f}   posterior {h:.5f}   "
          f"nats {0.5*np.log(prior/h):.5f}   static rule would give {min(prior, θ/(2*q)):.5f}")
```

一个面对几乎永久性成分的决策者，花费的纳特数几乎是面对序列独立成分的决策者的两倍，而且他把该成分的条件方差保持在低四分之一的水平。

对 {eq}`ri_dynamic` 做价值迭代，验证了稳态结果并给出策略函数。

```{code-cell} ipython3
def solve_scalar(a, c2, q, θ, β, n_grid=600, tol=1e-12, max_iter=5000):
    """Value iteration for the dynamic program on a log grid of prior variances."""
    lo, hi = 0.05 * c2, 40.0 * c2 / max(1e-3, 1 - min(a**2, 0.999))
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n_grid))
    V = np.zeros(n_grid)
    choice = np.empty(n_grid)
    for _ in range(max_iter):
        V_new = np.empty(n_grid)
        for j, σ2 in enumerate(grid):
            cand = grid[grid <= σ2]
            if cand.size == 0:
                cand = np.array([σ2])
            nxt = np.interp(a**2 * cand + c2, grid, V)
            vals = q * cand + 0.5 * θ * (np.log(σ2) - np.log(cand)) + β * nxt
            k = int(np.argmin(vals))
            V_new[j], choice[j] = vals[k], cand[k]
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return grid, V, choice

grid, V, policy = solve_scalar(0.9, c2, q, θ, β)
h_closed = steady_state(0.9, c2, q, θ, β)
σ2_closed = 0.9**2 * h_closed + c2
print(f"closed-form steady state:        posterior {h_closed:.5f}, prior {σ2_closed:.5f}")
print(f"policy at the closed-form prior: posterior {np.interp(σ2_closed, grid, policy):.5f}")
```

网格搜索的结果落在闭式解的一个网格间距之内。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Attention and persistence
    name: fig-ri-persistence
---
a_grid = np.linspace(0.0, 0.995, 300)
rows = np.array([[steady_state(a, c2, q, θ, β) for a in a_grid],
                 [steady_state(a, c2, q, θ, 0.0) for a in a_grid]])
priors = a_grid**2 * rows + c2

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for k, (lab, style) in enumerate(((rf"$\beta={β}$", "-"), (r"$\beta=0$", "--"))):
    axes[0].plot(a_grid, rows[k], style, lw=2, label=lab)
    axes[1].plot(a_grid, 0.5 * np.log(priors[k] / rows[k]), style, lw=2, label=lab)
axes[0].set_xlabel(r"persistence $a$")
axes[0].set_ylabel("conditional variance")
axes[0].legend()
axes[1].set_xlabel(r"persistence $a$")
axes[1].set_ylabel("nats per period")
plt.tight_layout()
plt.show()
```

{numref}`fig-ri-persistence` 比较了两种贴现因子。

一个完全贴现未来的决策者（即 $\beta = 0$），无论持续性如何都把条件方差保持在 $\theta/2q$，之所以在持续性强的成分上花费更多纳特，仅仅是因为其先验方差更大。

一个不完全贴现未来的决策者，会把持续性强的成分的条件方差保持在低于 $\theta/2q$ 的水平。

持续性、权重 $q$ 以及冲击方差 $c^2$ 各自都会影响某个成分所获得的关注。

```{code-cell} ipython3
specs = [("transitory", 0.2, 1.0, 1.0), ("persistent", 0.95, 1.0, 1.0),
         ("transitory, weighted", 0.2, 1.0, 4.0), ("persistent, small shock", 0.95, 0.2, 1.0)]
print(f"{'component':<24}{'a':>6}{'c2':>7}{'q':>6}{'prior':>9}{'posterior':>11}{'nats':>8}")
for name, a, cc, qq in specs:
    h = steady_state(a, cc, qq, θ, β)
    pr = a**2 * h + cc
    print(f"{name:<24}{a:>6.2f}{cc:>7.2f}{qq:>6.2f}{pr:>9.4f}{h:>11.4f}{0.5*np.log(pr/h):>8.4f}")
```

## 图尔穆哈别托娃的连续时间速率

{cite:t}`Turmuhambetova2005` 在连续时间中工作，在那里隐藏状态遵循 $dz_t = (A_{11} z_t + A_{12}) dt + \sigma^z dB_t^z$，内生信号遵循 $dy_t = G_t z_t \, dt + dB_t^y$。

她关于条件协方差 $\gamma_t$ 的里卡蒂方程带有项 $-\gamma_t G_t^\top G_t \gamma_t$，她在附录 B 中证明了该信号为

```{math}
:label: ri_rate

\frac{d \mathcal{I}_t}{dt} = \tfrac{1}{2} \operatorname{tr} \bigl( G_t^\top G_t \gamma_t \bigr)
```

贡献给决策者获取信息的速率。

迹代替了 {eq}`ri_bill` 中的对数行列式。

这种替代是小增量极限。

长度为 $\Delta$ 的周期贡献精度 $K \Delta$，因此

$$
\frac{1}{\Delta} \cdot \tfrac{1}{2} \log \det ( I + \Sigma K \Delta )
= \tfrac{1}{2} \operatorname{tr}(\Sigma K) + O(\Delta) ,
$$

这是因为 $\log \det (I + \epsilon M) = \epsilon \operatorname{tr}(M) + O(\epsilon^2)$。

{cite:t}`Turmuhambetova2005` 把这称为局部正态性带来的简单性，这使她无需局限于线性二次设定。

```{code-cell} ipython3
rng = np.random.default_rng(1)
root = rng.normal(size=(3, 3))
Σ = root @ root.T + 0.3 * np.eye(3)
K = np.diag([0.7, 0.2, 1.3])

print(f"trace rate (1/2) tr(K Σ) = {0.5 * np.trace(K @ Σ):.8f}")
for Δ in (1e-1, 1e-2, 1e-3, 1e-4):
    rate = 0.5 * np.linalg.slogdet(np.eye(3) + Σ @ K * Δ)[1] / Δ
    print(f"  Δ = {Δ:7.0e}   (1/2) log det(I + Σ K Δ) / Δ = {rate:.8f}")
```

在连续时间中，决策者在约束 $\dot\gamma_t = 2 \bar a \gamma_t + \sigma^2 - k_t \gamma_t^2$ 和 $k_t \geq 0$ 下最小化 $\int_0^\infty e^{-\delta t} \bigl[ q \gamma_t + \tfrac{\theta}{2} k_t \gamma_t \bigr] dt$。

在内点处 $k$ 下，$\gamma$ 的协态变量等于 $\theta / 2\gamma$，稳态协态方程简化为

```{math}
:label: ri_ct_ss

2 q \gamma^2 - \delta \theta \gamma - \theta \sigma^2 = 0 ,
\qquad
\gamma^* = \frac{\delta \theta + \sqrt{\delta^2 \theta^2 + 8 q \theta \sigma^2}}{4 q} .
```

当 $\delta = 0$ 时，稳态为 $\gamma^* = \sigma \sqrt{\theta / 2q}$，与价格的平方根成正比，而非与价格本身成正比。

在长度为 $\Delta$ 的区间内，$z$ 的每个分量在阶为 $\Delta$ 的意义下同样持久，因此 {eq}`ri_ss` 中的持续性效应在 $\Delta \to 0$ 时消失。

一个具有 $\bar a < 0$ 的隐藏状态的无条件方差为 $\sigma^2 / (-2\bar a)$，任何稳态条件方差都不能超过它，尽管一个暂时性的 $\gamma_0$ 可以超过它。

一个 $\gamma^*$ 超过该界限的决策者不购买任何信息，并承担无条件方差。

离散时间稳态 {eq}`ri_ss` 在映射 $a = e^{\bar a \Delta}$、$c^2 = \sigma^2 \Delta$、$q \mapsto q \Delta$、$\beta = e^{-\delta \Delta}$ 下收敛到 {eq}`ri_ct_ss`。

```{code-cell} ipython3
q_c, θ_c, σ2_c, δ, ā = 2.0, 1.0, 3.0, 0.05, -0.4
γ_star = (δ * θ_c + np.sqrt(δ**2 * θ_c**2 + 8 * q_c * θ_c * σ2_c)) / (4 * q_c)
print(f"continuous-time steady state γ* = {γ_star:.6f}")
print(f"  at δ = 0, σ sqrt(θ/2q)        = {np.sqrt(σ2_c * θ_c / (2 * q_c)):.6f}")
print("\ndiscrete-time steady state as Δ → 0:")
for Δ in (0.5, 0.1, 0.02, 0.005, 0.001, 0.0001):
    h = steady_state(np.exp(ā * Δ), σ2_c * Δ, q_c * Δ, θ_c, np.exp(-δ * Δ))
    print(f"  Δ = {Δ:8.4f}   h = {h:.6f}")
```

{ref}`ri_ex_continuous` 推导了超过该价格后决策者停止购买的价格阈值，而只要 {eq}`ri_ct_ss` 可行，漂移项就会消失。

```{code-cell} ipython3
Δ = 1e-4
print(f"γ* = {γ_star:.6f}\n")
print(f"{'ā':>7}{'uncond var':>13}{'h':>11}")
for ā_try in (-2.0, -1.0, -0.5, -0.4, -0.2):
    h = steady_state(np.exp(ā_try * Δ), σ2_c * Δ, q_c * Δ, θ_c, np.exp(-δ * Δ))
    print(f"{ā_try:>7.2f}{σ2_c / (-2 * ā_try):>13.6f}{h:>11.6f}")
```

从 $-1$ 到 $-0.2$ 的每个漂移都给出了 $\gamma^*$。

漂移 $\bar a = -2$ 使隐藏状态的无条件方差为 $0.75$，低于 $\gamma^* = 0.872$，因此决策者什么也不测量，停留在 $0.75$。

## 图尔穆哈别托娃的应用

在二次的 $U$ 和高斯冲击下，{eq}`ri_decomposition` 将注意力计划与已实现的状态分离开来：矩阵 $Q$ 来自一个不涉及数据的里卡蒂方程，决策者在第 0 期就固定了他的注意力计划。

{cite:t}`Turmuhambetova2005` 想让注意力依赖于状态，因此她给她的决策者赋予了恒定的相对风险厌恶。

她的分离定理允许这样做，因为它只要求线性状态演化和高斯条件分布，而不要求二次收益。

她还收取一种凸成本，而非本讲座中的线性价格 $\theta$。

她的定义 2.3 对信息速率 $\kappa_t$ 的某个未明确函数施加惩罚，她的第 8 节收取 $\kappa_t^2 / \vartheta$，她的第 9 节收取指数大于一的 $\kappa_t$ 的幂。

我们用 $\vartheta$ 表示她的成本尺度，其方向与价格 $\theta$ 相反：她的 $\vartheta = 0$ 使信息无限昂贵。

严格凸的成本给她带来了内点一阶条件，而线性价格会把速率推到角点。

在她第 8 节的永久收入模型中，决策者观察不到自己的财富 $W_t$，它遵循 $dW_t = (\rho W_t - C_t) dt + \sigma dB_t$，而他选择信号 $dy_t = \nu_t W_t dt + dB_t^y$ 的精度 $\nu_t$。

购买精度会提高他自身财富估计的波动率，该波动率在她滤波方程中承载扩散系数 $\sqrt{2 \kappa_t \gamma_t}$。

在 $\vartheta = 0$ 附近展开后，她在第 8.1 节报告了，在某个财富阈值 $W_1$ 以下他什么也不买，在其之上则买入正的数量，且他的购买量在区间 $(W_1, W_2)$ 上随财富上升，而在 $W_2$ 之上随财富下降。

她的一阶条件给出 $\kappa^* = \vartheta \gamma (\tfrac{1}{2} V_{\hat W \hat W} - V_\gamma)$，她的价值函数 $V = f(\gamma, t) \hat W^\lambda / \lambda$ 使得当 $\hat W$ 降到零时 $V_{\hat W \hat W}$ 发散。

因此一个估计自己财富较低的决策者，是最不愿意为更波动的自身估计付费的人，他什么也不买。

{cite:t}`Turmuhambetova2005` 从水平而非二阶导数的角度对这种形态作了不同的解读：她写道，在低财富时价值函数非常小，以至于较大的 $\gamma$ 并不会造成太大伤害，而在高财富时它趋近于零，所以较大的 $\gamma$ 同样造成很小的伤害。

此后消费份额 $C_t / W_t$ 随财富下降，对收入冲击的反应也变得不对称：一个负面冲击会提高消费份额，而在 $W_2$ 之上，它也会提高决策者所购买的注意力。

在她第 8.2 节的固定容量模型中，决策者每期获得相同的信息，条件方差确定性地演化，消费份额随财富上升，而不对称性发生逆转。

在她第 9 节的投资组合模型中，决策者观察不到风险资产回报的漂移率 $\mu_t$，他用财富为该信道付费。

同样在 $\vartheta = 0$ 附近展开，她发现当相对风险厌恶超过一时，较富有的投资者购买更多容量。

她对成本指数所保持的限制条件——$\nu < 1 - 1/\lambda$ 以及 $\nu > 1$——把她限定在这一情形下，因此她对风险厌恶低于一时相反符号的陈述，超出了她所维持的参数范围。

在购买更多容量的地方，他们更准确地估计漂移率，持有更大份额的风险资产，且其消费份额随财富下降。

{cite:t}`Gennotte1986` 曾在外生信号下推导出对 $\mu$ 认识不完全所产生的套期保值需求，并发现投资组合份额与财富无关。

内生信号使得份额依赖于财富。

(ri_robustness)=
## 注意力与稳健性

{doc}`lq_robust_smoothing` 和 {doc}`robust_permanent_income` 中一个恶意的自然为其扭曲付费，{doc}`information_projections` 表明所得的最坏情形模型是一个 e-投影。

在稳健控制中，恶意的自然选择决策者模型 $\pi$ 的一个扭曲 $\tilde\pi$，并为此支付 $\theta D(\tilde\pi \| \pi)$，该扭曲使决策者的信念比他的模型更糟。

在理性不关注下，决策者选择一个信号并为此支付 $\theta I(z; y)$，该信号使他的信念比他的先验更好。

两个问题都在 $\theta \to \infty$ 时还原出一个基准，而这两个基准是不同的。

当 $\theta \to \infty$ 时，稳健决策者信任他的模型，表现得如 {doc}`lqcontrol` 中那样，{doc}`robust_permanent_income` 用 $\sigma$ 参数化同样的担忧，而将 $\theta$ 留给另一个对象。

当 $\theta \to \infty$ 时，不关注的决策者什么也不买，并依据他的先验行事，这正是 {cite:t}`Turmuhambetova2005` 在其附近展开的情形 $\vartheta = 0$。

两个问题也都承认一种约束形式，其乘数为 $\theta$，{ref}`ri_ex_capacity` 为注意力问题解出了该约束形式。

两个问题都没有说明 $\theta$ 来自何处。

{doc}`pricing_information` 研究了卖方：拥有数据的垄断者设计一份实验菜单，并对那些自身信息使其最接近于在各行动之间无差异的买家收取最高的费用。

她为菜单上的每个实验设定一个价格，而非每纳特一个价格，该处的符号 $\theta$ 表示买家的类型，而非价格。

```{code-cell} ipython3
θ_range = np.array([0.05, 0.2, 1.0, 5.0, 50.0])
print(f"{'θ':>8}{'posterior':>12}{'nats':>9}{'loss':>9}")
for t in θ_range:
    post, nats_t = water_fill(np.array([4.0]), np.array([1.0]), t)
    print(f"{t:>8.2f}{post[0]:>12.4f}{nats_t[0]:>9.4f}{post[0] + t*nats_t[0]:>9.4f}")
```

在 $\theta = 50$ 时，决策者什么也不测量，并将其先验方差 $4$ 带入他的决策之中。

## 结语

{cite:t}`Sims2003` 提出决策者选择要了解某个状态到何种程度，并以香农互信息为单位为这一选择付费。

{cite:t}`Turmuhambetova2005` 把这个选择写成一个控制问题，证明了条件均值和协方差对其仍是充分统计量，并推导出高斯信道传递信息的速率。

分离性把她的问题简化为关于条件协方差的确定性控制问题。

该解告诉决策者：用先验协方差对状态作白化处理，把 $\Sigma^{1/2} Q \Sigma^{1/2}$ 第 $i$ 个特征向量的条件方差降到 $\theta / 2\lambda_i$，并忽略特征值低于 $\theta/2$ 的特征向量。

一个前瞻的决策者，对持续性成分购买的精度多于静态规则所规定的，因为今天的精度会降低明天的先验方差，从而降低明天的账单。

一个无法根据所学采取行动的决策者什么也不买，因为 {eq}`ri_Q` 在 $B = 0$ 时给出 $Q = 0$。

这些结果受两个限制所约束。

高斯信道是一种限制，其代价无人测量过，因为在所有信道中最优的信道取决于 $U$ 的形状。

{doc}`ramsey_projection` 展示了如何为这类限制标出一个数值：它报告了其结构模型任何参数值都无法消除的散度，并将对中国而言残留部分的 $94$ 百分比归因于描述性族边界处的单一限制。

使问题可计算的二次损失函数也使得注意力独立于已实现的状态，而她那种依赖于财富的注意力需要一个非二次的收益函数。

{cite:t}`MatejkaMcKay2015` 在相同的信息价格下求解了一个离散选择问题，并得到了多项逻辑模型，{doc}`exponential_families` 推导出了其指数形式。

{cite:t}`CsiszarTusnady1984` 分析了用于计算他们解的交替最小化方法。

{doc}`information_projections` 从重复的 e-投影构建出同样的交替方案，并将其应用于熵正则化传输和投入产出表的 RAS 更新。

## 练习

```{exercise}
:label: ri_ex_capacity

{cite:t}`Turmuhambetova2005` 在她的第 8.1 节和第 8.2 节研究了两个问题。

在第一个问题中，决策者为信息付费，其代价她认为是速率的凸函数。

在第二个问题中，他获得一个固定容量 $\kappa$ 并不支付任何费用。

我们用本讲座中的线性价格 $\theta$ 替代她的凸成本，这把两者的比较转化为价格与数量之间的比较。

在 $\Sigma = \operatorname{diag}(\sigma_i^2)$ 和 $Q = \operatorname{diag}(q_i)$ 的情形下，考虑本讲座静态问题的两种形式：

$$
\text{(价格)} \quad \min_{r \geq 0} \ \sum_i q_i \sigma_i^2 e^{-2 r_i} + \theta \sum_i r_i ,
\qquad
\text{(容量)} \quad \min_{r \geq 0} \ \sum_i q_i \sigma_i^2 e^{-2 r_i} \ \text{ 约束于 } \sum_i r_i \leq \kappa .
$$

1. 证明若 $\theta$ 求解 $\sum_i r_i(\theta) = \kappa$，其中 $r(\theta)$ 由规则 {eq}`ri_waterfill` 给出，则 $r(\theta)$ 求解容量问题，且 $\theta$ 是其约束上的乘数。
2. 对于 $\sigma^2 = (5, 2, 1, 0.3)$ 和 $q = (1, 2, 0.5, 4)$，求出对应于每个 $\kappa \in \{0.5, 1.5, 3.0\}$ 的 $\theta$，并报告配置结果。
3. 用约束优化器对容量问题进行验证，检验每个答案。
4. 报告决策者开始测量第三个方向所对应的容量。
```

```{solution-start} ri_ex_capacity
:class: dropdown
```

以下是一种解法。

容量问题的目标函数是凸的，约束是线性的，因此卡罗需-库恩-塔克条件既是必要的又是充分的。

把乘数 $\theta \geq 0$ 附加到 $\sum_i r_i \leq \kappa$，把 $\eta_i \geq 0$ 附加到 $r_i \geq 0$，得到

$$
-2 q_i \sigma_i^2 e^{-2 r_i} + \theta - \eta_i = 0 , \qquad \eta_i r_i = 0 .
$$

这些正是在同一个 $\theta$ 下价格问题的条件，即 {eq}`ri_waterfill`。

在存在任何方向被测量的范围内，随着 $\theta$ 上升，$\sum_i r_i(\theta)$ 从 $\infty$ 连续且严格地降到 $0$，因此对任何 $\kappa > 0$ 都存在唯一的匹配 $\theta$。

```{code-cell} ipython3
σ2_e = np.array([5.0, 2.0, 1.0, 0.3])
q_e = np.array([1.0, 2.0, 0.5, 4.0])

def nats_total(t):
    return water_fill(σ2_e, q_e, t)[1].sum()

def distortion(r):
    return np.sum(q_e * σ2_e * np.exp(-2 * np.asarray(r)))

print(f"{'κ':>6}{'θ':>11}{'rule loss':>12}{'optimizer':>12}   allocation")
for κ in (0.5, 1.5, 3.0):
    θ_κ = brentq(lambda t: nats_total(t) - κ, 1e-12, 1e8, xtol=1e-14)
    r_κ = water_fill(σ2_e, q_e, θ_κ)[1]
    direct = minimize(distortion, np.full(4, κ / 4), bounds=[(0, None)] * 4,
                      constraints=[{"type": "eq", "fun": lambda r: r.sum() - κ}],
                      tol=1e-14)
    print(f"{κ:>6.1f}{θ_κ:>11.5f}{distortion(r_κ):>12.7f}{direct.fun:>12.7f}   {np.round(r_κ, 4)}")
```

随着容量上升乘数下降，规则与优化器在七位数字上保持一致。

某方向进入的容量正是 $\theta$ 下降到 $2 q_i \sigma_i^2$ 时对应的值。

```{code-cell} ipython3
entry = np.sort(2 * q_e * σ2_e)[::-1]
print("prices at which each direction enters:", np.round(entry, 4))
for θ_entry in entry[:3]:
    print(f"  θ = {θ_entry:.4f} corresponds to capacity {nats_total(θ_entry):.5f}")
```

决策者在容量不超过 $0.1116$ 纳特时测量一个方向，在不超过 $1.3155$ 纳特时测量两个方向，之上则测量三个。

```{solution-end}
```

```{exercise}
:label: ri_ex_continuous

连续时间稳态 {eq}`ri_ct_ss` 只在决策者购买某些东西时才成立。

1. 具有 $\bar a < 0$ 的隐藏状态的无条件方差为 $\sigma^2 / (-2\bar a)$。证明决策者在稳态下什么也不购买，当且仅当

$$
q \sigma^2 \leq \theta \bigl( 2 \bar a^2 - \delta \bar a \bigr) ,
$$

并报告超过该门槛后决策者停止购买的价格 $\theta^*$。

2. 说明为什么一个面对更强均值回归状态的决策者在更低的价格处就停止购买，并说明这对多维状态中连续时间决策者应关注哪些分量意味着什么。
3. 一个条件方差从 $\gamma_0 > \gamma^*$ 开始的决策者，通过瞬间取很大的 $k_t$，立即将其驱动到 $\gamma^*$。证明这一瞬间使他付出 $\tfrac{\theta}{2} \log (\gamma_0 / \gamma^*)$，一个有限的量，并证明这正是 $\theta$ 乘以一次将方差从 $\gamma_0$ 降到 $\gamma^*$ 的单次高斯观测的互信息。
4. 用数值方法检验第 1 部分和第 3 部分。
```

```{solution-start} ri_ex_continuous
:class: dropdown
```

以下是一种解法。

**第 1 部分。** {eq}`ri_ct_ss` 中的二次方程 $2q\gamma^2 - \delta\theta\gamma - \theta\sigma^2$ 在其正根 $\gamma^*$ 以下为负，在其之上为正。

决策者在内点目标 $\gamma^*$ 位于或超过无条件方差 $\gamma_\infty = \sigma^2/(-2\bar a)$ 时什么也不买，这恰好发生在 $2q\gamma_\infty^2 - \delta\theta\gamma_\infty - \theta\sigma^2 \leq 0$ 时。

代入 $\gamma_\infty = -\sigma^2/(2\bar a)$ 并除以 $\sigma^2 > 0$，得到 $q\sigma^2/(2\bar a^2) + \delta\theta/(2\bar a) - \theta \leq 0$，再乘以 $2\bar a^2 > 0$ 得到

$$
q \sigma^2 \leq \theta \bigl( 2 \bar a^2 - \delta \bar a \bigr) ,
\qquad \text{因此} \qquad
\theta^* = \frac{q \sigma^2}{2 \bar a^2 - \delta \bar a} .
$$

$\bar a < 0$ 和 $\delta > 0$ 都使 $2\bar a^2 - \delta\bar a$ 为正，因此 $\theta^*$ 为正。

**第 2 部分。** 更强均值回归的状态，即更负的 $\bar a$，具有更小的无条件方差，因此决策者从较少的不确定性出发，从测量中获得的收益更少。

门槛 $\theta^*$ 随 $\bar a^2$ 上升而下降，因此他最先放弃强均值回归的成分。

因此一个面对多个成分的连续时间决策者会关注持续性强的成分，这与 {eq}`ri_ss` 在离散时间中给出的排序一致。

这两条路径有所不同。

如 {eq}`ri_ct_ss` 所示，漂移项不触及内点目标 $\gamma^*$，而是决定 $\gamma^*$ 是否可行，而在离散时间中，持续性 $a$ 通过把精度复利到后续期而直接进入目标本身。

**第 3 部分。** 在一个瞬间内，漂移项 $2\bar a\gamma_t$ 和新信息 $\sigma^2$ 在一阶近似下不作贡献，因此 $\dot\gamma_t = -k_t\gamma_t^2$，$dt = -d\gamma / (k\gamma^2)$。

该路径上的账单为

$$
\int \frac{\theta}{2} k_t \gamma_t \, dt
= \int_{\gamma^*}^{\gamma_0} \frac{\theta}{2} k \gamma \, \frac{d\gamma}{k \gamma^2}
= \frac{\theta}{2} \log \frac{\gamma_0}{\gamma^*} ,
$$

它不依赖于 $k$，无论他移动多快都保持有限。

根据 {eq}`ri_gauss_mi`，一次将方差从 $\gamma_0$ 降到 $\gamma^*$ 的单次高斯观测携带 $\tfrac{1}{2}\log(\gamma_0/\gamma^*)$ 纳特，因此该瞬间所花费的正是 $\theta$ 乘以该互信息。

连续时间问题收取一个速率，该速率积分后得到一次性价格。

**第 4 部分。** 两个检验都通过了。

```{code-cell} ipython3
q_x, σ2_x, δ_x = 2.0, 3.0, 0.05

def γ_star(q, θ, σ2, δ):
    return (δ * θ + np.sqrt(δ**2 * θ**2 + 8 * q * θ * σ2)) / (4 * q)

print(f"{'ā':>7}{'θ*':>10}{'θ':>10}{'γ*':>9}{'uncond':>9}   outcome   check")
for ā_x in (-3.0, -2.0, -1.0, -0.5):
    θ_threshold = q_x * σ2_x / (2 * ā_x**2 - δ_x * ā_x)
    for θ_try in (0.5 * θ_threshold, 1.5 * θ_threshold):
        γ_inf = σ2_x / (-2 * ā_x)
        g = γ_star(q_x, θ_try, σ2_x, δ_x)
        predicted = "nothing" if q_x * σ2_x <= θ_try * (2 * ā_x**2 - δ_x * ā_x) else "buys"
        Δ_x = 1e-5                                  # the discrete-time steady state
        h = steady_state(np.exp(ā_x * Δ_x), σ2_x * Δ_x, q_x * Δ_x, θ_try, np.exp(-δ_x * Δ_x))
        actual = "nothing" if abs(h - γ_inf) < 1e-3 * γ_inf else "buys"
        print(f"{ā_x:>7.2f}{θ_threshold:>10.4f}{θ_try:>10.4f}{g:>9.4f}{γ_inf:>9.4f}"
              f"   {predicted:<9} {'agrees' if predicted == actual else 'DISAGREES'}")
```

沿路径积分该速率，在任何 $k$ 下都能还原出 $\tfrac{\theta}{2}\log(\gamma_0/\gamma_1)$。

```{code-cell} ipython3
θ_j, γ_0, γ_1 = 1.3, 4.0, 0.9

def rate_and_bill(t, y, k):
    """Carry the conditional variance and the accumulated bill together."""
    γ, _ = y
    return [-k * γ**2, 0.5 * θ_j * k * γ]

print(f"closed form (θ/2) log(γ_0/γ_1) = {0.5 * θ_j * np.log(γ_0 / γ_1):.8f}")
print(f"θ times the mutual information = {θ_j * 0.5 * np.log(γ_0 / γ_1):.8f}"
      f"   ({0.5 * np.log(γ_0 / γ_1):.6f} nats)")
for k_j in (50.0, 500.0, 5000.0):
    span = (1 / γ_1 - 1 / γ_0) / k_j          # the time the fall takes
    sol = solve_ivp(rate_and_bill, (0.0, span), [γ_0, 0.0], args=(k_j,),
                    rtol=1e-11, atol=1e-13)
    print(f"  integrating the rate at k = {k_j:6.0f} gives {sol.y[1, -1]:.8f}"
          f"   (γ ends at {sol.y[0, -1]:.6f})")
```

```{solution-end}
```

```{exercise}
:label: ri_ex_directions

根据 {eq}`ri_general` 和 {eq}`ri_rows`，决策者测量的组合为 $(\Sigma^{-1/2} u_i)^\top z$，其中 $u_i$ 为 $\tilde Q = \Sigma^{1/2} Q \Sigma^{1/2}$ 的特征向量。

1. 证明当 $Q = I$ 时他测量的是 $\Sigma$ 的特征向量，当 $\Sigma = I$ 时他测量的是 $Q$ 的特征向量。
2. 设 $n = 2$，设 $\Sigma$ 具有单位方差和相关系数 $\varrho$，设 $Q = e e^\top$，其中 $e = (1, 1)^\top / \sqrt{2}$，使得决策者只关心两个分量之和。计算他所测量的方向和他所花费的纳特数，随 $\varrho$ 在 $(-1, 1)$ 范围内变化，并解释 $\varrho$ 接近 $-1$ 时的行为。
3. 构造一个 $3 \times 3$ 的例子，使得主要被测量的方向既不接近 $\Sigma$ 的主特征向量，也不接近 $Q$ 的主特征向量，并报告夹角。
```

```{solution-start} ri_ex_directions
:class: dropdown
```

以下是一种解法。

**第 1 部分。** 当 $Q = I$ 时，$\tilde Q = \Sigma$，因此 $U$ 对 $\Sigma$ 作对角化。

此时每个 $u_i$ 都是 $\Sigma$ 的一个特征向量，因此 $\Sigma^{-1/2} u_i = w_i^{-1/2} u_i$ 与之平行，其中 $w_i$ 是 $\Sigma$ 中属于 $u_i$ 的特征值，因此决策者测量的是 $\Sigma$ 的特征向量。

当 $\Sigma = I$ 时，$\tilde Q = Q$，$\Sigma^{-1/2} u_i = u_i$，因此他测量的是 $Q$ 的特征向量。

**第 2 部分。** 由于 $Q = ee^\top$ 是秩一矩阵，$\Sigma^{1/2} Q \Sigma^{1/2}$ 只有一个正特征值，因此决策者只测量单一方向。

该特征值为 $e^\top \Sigma e = 1 + \varrho$。

```{code-cell} ipython3
e = np.ones(2) / np.sqrt(2)
Q_2 = np.outer(e, e)
θ_2 = 0.4

print(f"{'ϱ':>7}{'e Σ e':>9}{'nats':>9}   measured direction")
for ϱ in (-0.95, -0.8, -0.6, -0.2, 0.0, 0.5, 0.9):
    Σ_2 = np.array([[1.0, ϱ], [ϱ, 1.0]])
    _, _, nats_2, λ_2, dirs_2 = attention(Σ_2, Q_2, θ_2)
    j = int(np.argmax(nats_2))
    lead = dirs_2[:, j] / np.linalg.norm(dirs_2[:, j])
    shown = np.round(np.sign(lead[0]) * lead, 4) if nats_2[j] > 0 else "none"
    print(f"{ϱ:>7.2f}{e @ Σ_2 @ e:>9.4f}{nats_2[j]:>9.4f}   {shown}")
```

决策者测量的是两个分量之和，这是唯一进入他损失函数的组合。

特征值 $1 + \varrho$ 在 $\varrho \to -1$ 时降至零，因为此时两个分量朝相反方向移动，它们的和几乎没有先验方差。

一旦 $2(1+\varrho) \leq \theta$ 他就停止测量，此处对应 $\varrho \leq -0.8$。

**第 3 部分。** 取一个先验，其最大方差位于一个方向，而损失函数的权重位于另一个方向。

```{code-cell} ipython3
Σ_3 = np.array([[5.52, -2.18, 2.98], [-2.18, 4.76, -5.11], [2.98, -5.11, 6.46]])
Q_3 = np.array([[1.09, 0.06, -0.54], [0.06, 2.70, 1.89], [-0.54, 1.89, 1.65]])
θ_3 = 0.3

_, _, nats_3, λ_3, dirs_3 = attention(Σ_3, Q_3, θ_3)
order = np.argsort(λ_3)[::-1]
lead = dirs_3[:, order[0]] / np.linalg.norm(dirs_3[:, order[0]])
top_Σ = np.linalg.eigh(Σ_3)[1][:, -1]
top_Q = np.linalg.eigh(Q_3)[1][:, -1]

def angle(u, v):
    return np.degrees(np.arccos(min(1.0, abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))))

print(f"measured direction      {np.round(lead, 4)}")
print(f"leading eigvec of Σ     {np.round(top_Σ, 4)}   angle {angle(lead, top_Σ):.1f} degrees")
print(f"leading eigvec of Q     {np.round(top_Q, 4)}   angle {angle(lead, top_Q):.1f} degrees")
print(f"nats on each direction  {np.round(nats_3[order], 4)}")
```

主要被测量的组合几乎与这两者都正交。

该先验使三个分量高度相关，因此用 $\Sigma^{-1/2}$ 作白化处理，把损失矩阵 $Q$ 转化为特征向量指向别处的 $\tilde Q$。

```{solution-end}
```

```{exercise}
:label: ri_ex_coordinates

一个为 $z$ 的每个分量购买一种仪器、各带有独立测量误差的决策者，实现了一个对角的 $K$。

1. 证明每个对角的 $K \succeq 0$ 都能以这种方式实现，并且当 $\Sigma$ 和 $Q$ 都是对角的时，{eq}`ri_general` 已经给出一个对角的 $K^*$，因此该限制只在它们不是对角矩阵时才起作用。
2. 对于 {ref}`ri_directions` 中的 $\Sigma$、$Q$ 以及 $\theta = 0.8$，在 {eq}`ri_general` 下以及在最佳的对角 $K$ 下计算损失，并报告两者的差距。
3. 保持 $G$ 固定，将测量误差堆叠进状态，使决策者读取的内容是 $(z_t, v_t)$ 的一个无噪声线性组合，其状态矩阵为 $\operatorname{diag}(A, 0)$，观测矩阵为 $[\,G \ \ I\,]$。{doc}`var_subsets` 表明这样的组合服从一个无穷阶的向量自回归过程，其系数由稳态卡尔曼增益构建。请说明为什么决策者尽管如此却只需携带 $\hat z_t$ 和 $\hat\Sigma_t$，以及该无穷阶表示对一个观察他的读数却不知道增益的计量经济学家造成了什么代价。
```

```{solution-start} ri_ex_coordinates
:class: dropdown
```

以下是一种解法。

**第 1 部分。** 独立的观测 $y_{it} = z_{it} + v_{it}$，其中 $\operatorname{Var}(v_{it}) = \varsigma_i^2$，贡献精度 $K = \operatorname{diag}(1/\varsigma_1^2, \ldots, 1/\varsigma_n^2)$，选取 $\varsigma_i^2 = 1/k_i$ 即可实现任何具有 $k_i > 0$ 的对角 $K = \operatorname{diag}(k_1, \ldots, k_n)$。

设 $\varsigma_i^2 = \infty$ 可实现 $k_i = 0$。

当 $\Sigma$ 和 $Q$ 都是对角矩阵时，$\tilde Q$ 也是对角矩阵，因此 $U$ 是一个置换矩阵，{eq}`ri_general` 使 $\Pi^*$ 因而 $K^*$ 成为对角矩阵。

**第 2 部分。** 比较这两个最小值可以量化该限制所带来的代价。

```{code-cell} ipython3
rng_4 = np.random.default_rng(5)                 # the Σ and Q of the section on what to measure
root_Q4 = rng_4.normal(size=(3, 3))
Q_4 = root_Q4 @ root_Q4.T
root_Σ4 = rng_4.normal(size=(3, 3))
Σ_4 = root_Σ4 @ root_Σ4.T + 0.5 * np.eye(3)
θ_4 = 0.8

_, K_4, _, _, _ = attention(Σ_4, Q_4, θ_4)

def value_at(K_try):
    """Loss plus information bill at the precision K_try."""
    post = np.linalg.inv(np.linalg.inv(Σ_4) + K_try)
    return (np.trace(Q_4 @ post)
            + 0.5 * θ_4 * np.linalg.slogdet(np.eye(3) + Σ_4 @ K_try)[1])

unrestricted = value_at(K_4)
diag_obj = lambda x: value_at(np.diag(np.exp(x)))
restricted = min(minimize(diag_obj, rng_4.normal(size=3), method="Nelder-Mead",
                          options={"xatol": 1e-12, "fatol": 1e-14,
                                   "maxiter": 20000, "maxfev": 20000}).fun
                 for _ in range(20))

print(f"any linear combinations       : {unrestricted:.6f}")
print(f"one instrument per component  : {restricted:.6f}")
print(f"gap                           : {restricted - unrestricted:.6f}"
      f"   ({100 * (restricted - unrestricted) / unrestricted:.1f} percent)")
```

打印出的差距约为未受限损失的五分之二，它衡量了决策者因读取各分量而非 {eq}`ri_rows` 所指定的组合所放弃的东西。

**第 3 部分。** {doc}`var_subsets` 处理的是精确观察到、没有测量误差的组合，因此其结果只有在误差 $v_t$ 加入状态之后才适用于此处。

把它们堆叠起来，使决策者的读数成为 $(z_t, v_t)$ 的一个无噪声组合，{doc}`var_subsets` 随后给出这些读数一个自回归

$$
y_t = \sum_{j \geq 1} \mathcal{B}_j \, y_{t-j} + a_t ,
\qquad
\mathcal{B}_j = \mathcal{G} (\mathcal{A} - \mathcal{K} \mathcal{G})^{j-1} \mathcal{K} ,
$$

其中 $\mathcal{A} = \operatorname{diag}(A, 0)$ 和 $\mathcal{G} = [\,G \ \ I\,]$ 是堆叠系统的矩阵，$\mathcal{K}$ 是其稳态卡尔曼增益。

我们用 $\mathcal{K}$ 来表示该增益，以便与 {eq}`ri_filter_post` 中的精度 $K$ 区分开来，后者是一个不同的对象。

该表示在一个已稳定的注意力计划的稳态下成立，因为 {doc}`var_subsets` 是从一个稳态里卡蒂方程构建 $\mathcal{K}$ 的，并要求 $\mathcal{A}$ 的特征值都位于单位圆内。

其阶数为无穷，因为除非状态具有 {doc}`var_subsets` 所分离出的特殊结构，否则他过去读数的任何有限列表都不足以概括隐藏状态。

二元组 $(\hat z_t, \hat\Sigma_t)$ 是充分的，{eq}`ri_filter_post` 和 {eq}`ri_filter_pred` 以递归方式推进它，因此决策者只需携带两个对象，而该自回归则需要无穷多个系数。

这一代价落在计量经济学家身上，而非决策者身上。

一个不知道 $\mathcal{K}$、仅对读数自身的滞后项作回归的计量经济学家，要么必须截断滞后长度（从而承受随 $\|\mathcal{A} - \mathcal{K}\mathcal{G}\|$ 衰减的偏误），要么必须估计状态空间系统并从中恢复 $\mathcal{K}$，这正是 {doc}`kalman_filter_var` 所采取的路径。

一个完全无法写出读数似然函数的计量经济学家，可以采用 {doc}`gallant_tauchen` 的路径：先对读数拟合一个描述性模型，然后选择决策者的参数，使该模型基于从注意力问题模拟出的数据所平均的得分趋于零。

```{solution-end}
```