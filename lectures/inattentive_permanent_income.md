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
  title: 一位不专心的永久收入消费者
  headings:
    Overview: 概览
    Overview::Related lectures: 相关讲座
    The consumer as a linear regulator: 作为线性调节器的消费者
    What imprecision costs him: 不精确带来的代价
    What he already knows: 他已经知道的信息
    What he buys: 他购买的内容
    How much he buys: 他购买多少
    How much he buys::The information bill: 信息账单
    How much he buys::The Euler equation for precision: 精度的欧拉方程
    How much he buys::The price at which he stops buying: 他停止购买的价格
    How much he buys::A consumer who starts well informed: 一位最初信息充分的消费者
    Consumption and debt: 消费与债务
    What the plan costs: 计划的代价
    Two forces in the weight on conditional variance: 条件方差权重中的两股力量
    Concluding remarks: 结语
    Exercises: 练习
---

(inattentive_permanent_income)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 一位不专心的永久收入消费者

```{contents} Contents
:depth: 2
```

## 概览

{doc}`lq_permanent_income` 给消费者赋予了一份既有永久成分又有纯粹暂时成分的禀赋以及两种信息结构。

在第一种结构中，他分别看到这两个成分，按永久收入消费，并将每次暂时性冲击中的 $1-\beta$ 永久性地纳入消费，余下部分储蓄起来。

在第二种结构中，即 {cite:t}`Muth1960` 提出的结构，他只看到总和，对其运行卡尔曼滤波，并将每次意外中的比例 $K$ 视为永久性的。

建模者将 $K$ 交给他。

{doc}`rational_inattention` 让决策者以每纳特香农互信息 $\theta$ 的价格购买自身信号的精度。

本讲座将这位消费者置于穆斯的模型之中。

他像自己的预算所要求的那样看到自己的收入，然后决定要花多少钱来了解其中有多少部分会持续下去。

我们报告三个结果。

{doc}`rational_inattention` 中的方程 {eq}`ri_Q_rank` 以控制变量的数目限定了条件方差权重 $Q$ 的秩。

这位消费者只有一个控制变量，因此他只购买一个数值。

这个数值就是他的财富，即扣除债务后的禀赋现值，它以 $1/(1-\beta\rho)$ 对持续性为 $\rho$ 的禀赋成分加权。

他免费读取自己的收入，因此他只为剩余部分付费，该部分以 $\beta\rho/(1-\beta\rho)$ 对该成分加权，而对纯粹暂时成分的权重为零。

面临 $\theta \geq \theta^* = 2\beta K \sigma_2^2 / [1 - \beta(1-K)^2]$ 的消费者什么也不买，成为穆斯的消费者；而面临较低价格的消费者将其后验方差维持在单一欧拉方程的根处。

他的消费对永久性冲击反应迟缓，对暂时性冲击反应过度，而且他的消费增长的方差比完全知情的消费者高出 $(1-\beta^2)$ 乘以他所接受的后验方差。

本讲座的结构如下。

*作为线性调节器的消费者* 描述了 {doc}`lqcontrol` 和 {doc}`perm_income_cons` 用于 {doc}`lq_permanent_income` 模型的矩阵。

*不精确带来的代价* 描述了 $Q$ 的秩界，以及永久收入模型为 $H + \beta \tilde B^\top P \tilde B$、$Q$ 和 $P$ 给出的三个闭式解。

*他已经知道的信息* 描述了他的预算交给他的信息，以及剩下的唯一一维不确定性。

*他购买的内容* 描述了他的信号所报告的禀赋成分的单一组合。

*他购买多少* 描述了他的账单、精度的欧拉方程、他停止购买的价格 $\theta^*$，以及一位最初信息充分的消费者的转变过程。

*消费与债务* 描述了他的脉冲响应及其消费增长。

*计划的代价* 描述了 {doc}`rational_inattention` 的损失分解，并以精确计算进行检验。

*条件方差权重中的两股力量* 描述了 $Q$ 内部的激励与抑制，并将它们与 {cite:t}`Turmuhambetova2005` 在其连续时间模型中发现的两项进行比较。

### 相关讲座

{doc}`lq_permanent_income` 提供了模型、两种信息结构，以及本讲座中消费者所扭曲的脉冲响应。

{doc}`rational_inattention` 提供了信息的价格、损失分解、注水规则，以及精度的欧拉方程。

{doc}`perm_income_cons` 提供了映射到最优线性调节器的方法，包括用来代替横截性条件的债务惩罚项。

{doc}`kalman` 提供了滤波递归式。

{doc}`lq_robust_smoothing` 和 {doc}`robust_permanent_income` 让这位消费者面对一个不同的担忧：他不信任自己的禀赋模型，而不是在对禀赋的度量上精打细算。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
```

## 作为线性调节器的消费者

消费者最小化

```{math}
:label: ipi_criterion

\mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t (c_t - \gamma)^2
```

约束于预算约束

```{math}
:label: ipi_budget

c_t + b_t = \beta b_{t+1} + y_t ,
```

其中 $\gamma$ 是消费的极乐水平，$\beta = R^{-1}$，而 $b_t$ 是在 $t$ 期到期的一期债务。

{doc}`lq_permanent_income` 在收益中加入了一个因子 $\tfrac12$，而 {eq}`ipi_criterion` 省去了它，这只是重新调整了下文引入的信息价格，而不改变其他任何内容。

禀赋具有 {doc}`lq_permanent_income` 中的两个成分，

```{math}
:label: ipi_endowment

z_{t+1} = \check{A} z_t + \check{C} w_{t+1} ,
\qquad
y_t = \check{G} z_t ,
```

其中

$$
\check{A} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix},
\qquad
\check{C} = \begin{bmatrix} \sigma_1 & 0 \\ 0 & \sigma_2 \end{bmatrix},
\qquad
\check{G} = \begin{bmatrix} 1 & 1 \end{bmatrix} ,
$$

因此 $z_{1t}$ 是永久性成分，而 $z_{2t}$ 是纯粹暂时性成分。

按照 {doc}`perm_income_cons`，状态为

$$
x_t = \begin{bmatrix} z_t \\ b_t \end{bmatrix}
$$

而控制变量为 $u_t = c_t - \gamma$。

极乐水平 $\gamma$ 从 $c_t$ 的规则中消去，正如 {doc}`perm_income_cons` 所指出的，{doc}`lq_permanent_income` 的消费函数 {eq}`eq:lccf` 也表明了这一点，因为它从未进入他的欧拉方程。

因此 $u_t = c_t - \gamma$ 的规则带有截距 $-\gamma$。

若保留 $\gamma$，会在状态中加入一个常数，这会使 $\tilde A$ 成为块上三角矩阵，并使里卡蒂方程的右下方块保持原样，因此乘以 $z_t$ 和 $b_t$ 的 $P$、$F$ 和 $Q$ 的各块结果相同。

这些块正是关注问题的全部内容，因此我们设 $\gamma = 0$，写作 $u_t = c_t$。

预算约束 {eq}`ipi_budget` 和禀赋 {eq}`ipi_endowment` 给出运动法则 $x_{t+1} = \tilde A x_t + \tilde B u_t + \tilde C w_{t+1}$，其中

$$
\tilde A = \begin{bmatrix} \check{A} & 0 \\ -R \check{G} & R \end{bmatrix},
\qquad
\tilde B = \begin{bmatrix} 0 \\ R \end{bmatrix},
\qquad
\tilde C = \begin{bmatrix} \check{C} \\ 0 \end{bmatrix} .
$$

收益 {eq}`ipi_criterion` 对状态赋予权重 $R_{\mathrm{LQ}} = 0$，对控制变量赋予权重 $H = 1$。

$R_{\mathrm{LQ}} = 0$ 的问题承认解 $u_t = 0$，这将消费永久维持在极乐水平，但违反了横截性条件

$$
\mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t b_t^2 < \infty .
$$

{doc}`perm_income_cons` 通过对 $b_t^2$ 施加一个微小权重 $\varepsilon > 0$ 来满足该条件，我们也采取同样做法。

当 $\varepsilon \downarrow 0$ 时解的极限，正是 {doc}`lq_permanent_income` 中消费者所使用的，下文的 {eq}`ipi_F` 报告了该极限。

```{code-cell} ipython3
β = 0.95
σ1, σ2 = 0.15, 0.30
R = 1 / β
ε = 1e-10                                   # stands in for transversality

A_check = np.array([[1.0, 0.0],
                    [0.0, 0.0]])
C_check = np.array([[σ1, 0.0],
                    [0.0, σ2]])
G_check = np.array([[1.0, 1.0]])

A_lq = np.block([[A_check,         np.zeros((2, 1))],
                 [-R * G_check,    np.array([[R]])]])
B_lq = np.array([[0.0], [0.0], [R]])
C_lq = np.vstack([C_check, np.zeros((1, 2))])
R_lq = np.diag([0.0, 0.0, ε])
H_lq = np.array([[1.0]])
```

```{code-cell} ipython3
def riccati(A, B, R, H, β, tol=1e-16, max_iter=200_000):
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


P, F = riccati(A_lq, B_lq, R_lq, H_lq, β)
```

禀赋流的现值为 $\check{G}(I - \beta \check{A})^{-1} z_t$，因此总财富为 $\omega^\top x_t$，其中

```{math}
:label: ipi_w

\omega^\top = \begin{bmatrix} \check{G}(I - \beta \check{A})^{-1} & -1 \end{bmatrix} .
```

{doc}`lq_permanent_income` 中的消费函数 {eq}`eq:lccf` 设定 $c_t = (1 - \beta) \omega^\top x_t$，因此

```{math}
:label: ipi_F

F = -(1 - \beta) \omega^\top .
```

```{code-cell} ipython3
ω = np.append(G_check @ np.linalg.inv(np.eye(2) - β * A_check), -1.0)

print(f"present-value weights ω = {ω}")
print(f"F from the Riccati eq  = {F.ravel()}")
print(f"-(1-β) ω'              = {-(1 - β) * ω}")
```

永久性成分承载权重 $1/(1-\beta) = 20$，而暂时性成分承载权重 $1$：永久性一美元禀赋的现值是暂时性一美元禀赋现值的二十倍。

## 不精确带来的代价

记 $\hat x_t = \mathbb{E}[x_t \mid \mathcal{F}_t]$ 为在他自身信息下状态的均值。

{doc}`rational_inattention` 指出，只观察自身信号的消费者设定 $u_t = -F \hat x_t$，并承担损失

```{math}
:label: ipi_decomposition

L_{\text{full}} + \sum_{t \geq 0} \beta^t \operatorname{tr}(Q \hat\Sigma_t) ,
\qquad
Q = R_{\mathrm{LQ}} + \beta \tilde A^\top P \tilde A - P .
```

这里的 $P$ 满足该讲座中的里卡蒂方程 {eq}`ri_riccati`。

矩阵 $F = \beta(H + \beta \tilde B^\top P \tilde B)^{-1} \tilde B^\top P \tilde A$ 是 $P$ 给出的反馈矩阵。

权重 $R_{\mathrm{LQ}} = 0$ 和 $H = 1$ 是 {eq}`ipi_criterion` 分别赋予状态和控制变量的权重。

矩阵 $\hat\Sigma_t$ 是在他的信息下 $x_t$ 的条件协方差。

我们用 $H$ 来表示 {doc}`lqcontrol` 所称的 $Q$，正如 {doc}`rational_inattention` 所做的那样，因为这里的 $Q$ 是条件协方差上的权重。

对于给定的 $\Sigma_0$，项 $L_{\text{full}}$ 不涉及他的关注计划，关于计划代价的那一节会再次谈到这一限定。

该讲座指出，当 $\beta \rho(\tilde A)^2 < 1$ 时该求和收敛，而这里并不满足：$\tilde A$ 的特征值为 $1$、$0$ 和 $R$，因此 $\beta \rho(\tilde A)^2 = 1/\beta$。

下一节中的免费收入观测挽救了这一点，它将 $\Sigma_t$ 维持在 $\operatorname{diag}(h_{t-1} + \sigma_1^2, \sigma_2^2, 0)$，因而有界。

{doc}`rational_inattention` 中的方程 {eq}`ri_Q_rank` 写道

```{math}
:label: ipi_rank

Q = F^\top (H + \beta \tilde B^\top P \tilde B) F
```

并以控制变量的数目来限定 $Q$ 的秩，因为 $H + \beta \tilde B^\top P \tilde B$ 是正定的，且携带控制变量的维数。

一个只有一个控制变量的消费者，无论其禀赋有多少个成分，最多只会购买关于状态的一种线性组合的信息，而这种组合正是他的决策规则所使用的组合。

永久收入模型使 {eq}`ipi_rank` 变得显式。

当 $H = 1$ 且 $\tilde B = (0, 0, R)^\top$ 时，

```{math}
:label: ipi_closed

H + \beta \tilde B^\top P \tilde B = \frac{1}{\beta},
\qquad
Q = \frac{1}{\beta} F^\top F = \frac{(1-\beta)^2}{\beta} \omega \omega^\top ,
\qquad
P = \frac{1}{1 - \beta} F^\top F ,
```

在 $\varepsilon \downarrow 0$ 的极限下成立。

$Q$ 和 $P$ 都是 $\omega\omega^\top$ 的倍数，因此 $Q = \tfrac{1-\beta}{\beta} P$。

```{code-cell} ipython3
S = H_lq + β * B_lq.T @ P @ B_lq
Q = R_lq + β * A_lq.T @ P @ A_lq - P

print(f"H + β B'PB                     = {S.item():.10f}   (1/β = {1/β:.10f})")
print(f"max |Q - F'(H + β B'PB)F|      = {np.max(np.abs(Q - F.T @ S @ F)):.2e}")
print(f"max |Q - F'F/β|                = {np.max(np.abs(Q - F.T @ F / β)):.2e}")
print(f"max |Q - (1-β)²/β · ωω'|       = {np.max(np.abs(Q - (1-β)**2/β * np.outer(ω, ω))):.2e}")
print(f"max |P - F'F/(1-β)|            = {np.max(np.abs(P - F.T @ F / (1-β))):.2e}")
print(f"rank of Q                      = {np.linalg.matrix_rank(Q, tol=1e-8)}")
```

恒等式 {eq}`ipi_rank` 对任意 $\varepsilon$ 都成立，因为里卡蒂方程蕴含了它。

三个闭式解 {eq}`ipi_closed` 仅在极限下成立，因此它们的残差随 $\varepsilon = 10^{-10}$ 而非舍入误差变化，相应常数可达数百。

由于 $Q$ 与 $\omega \omega^\top$ 成比例，

```{math}
:label: ipi_cost_var

\operatorname{tr}(Q \hat\Sigma_t) = \frac{(1-\beta)^2}{\beta} \, \omega^\top \hat\Sigma_t \omega
= \frac{1}{\beta} \operatorname{Var}_t \bigl( (1 - \beta) \omega^\top x_t \bigr) .
```

量 $(1-\beta) \omega^\top x_t$ 正是一位完全知情的消费者处在同一位置时会选择的消费。

因此他在 $t$ 期因不精确造成的损失，等于若他知道自己处境时本会选择的消费的条件方差乘以 $\beta^{-1}$。

## 他已经知道的信息

消费者的债务满足 $b_{t+1} = R(b_t + c_t - y_t)$。

他选择 $c_t$，并从上一期携带 $b_t$，因此当且仅当他知道 $y_t$ 时他才知道 $b_{t+1}$。

一位对两者都一无所知的消费者将不知道自己的债务，条件协方差 $\hat\Sigma_t$ 将向 $b$ 方向扩散。

我们让他读取自己的收入，这保持其账目准确，而他只需为分解这笔收入而付费。

记 $p_t$ 为在他直到 $t-1$ 期的信息下 $z_{1t}$ 的方差，$g_t$ 为他读取 $y_t$ 之后的该方差，$h_t$ 为他购买任何信息之后的该方差。

读取 $y_t = z_{1t} + z_{2t}$ 确定了两个成分的和，因此他剩余的不确定性沿着唯一方向 $(1, -1)$：

```{math}
:label: ipi_sigmahat

\hat\Sigma_t = h_t \begin{bmatrix} 1 \\ -1 \\ 0 \end{bmatrix} \begin{bmatrix} 1 & -1 & 0 \end{bmatrix} .
```

标准的更新公式给出

```{math}
:label: ipi_recursions

K_t = \frac{p_t}{p_t + \sigma_2^2},
\qquad
g_t = \frac{p_t \sigma_2^2}{p_t + \sigma_2^2} = K_t \sigma_2^2 = (1 - K_t) p_t ,
\qquad
p_{t+1} = h_t + \sigma_1^2 ,
```

其中 $K_t$ 是他对收入意外 $y_t - \hat z_{1,t-1}$ 所施加的增益，$p_{t+1}$ 来自 $z_1$ 中的随机游走。

穆斯的消费者什么也不买，因此 $h_t = g_t$，我们将他所落定的方差记为 $g^{\mathrm{M}}$ 和 $p^{\mathrm{M}}$。

方程 {eq}`ipi_recursions` 具有不动点

$$
p^{\mathrm{M}} = \frac{\sigma_1^2 + \sqrt{\sigma_1^4 + 4 \sigma_1^2 \sigma_2^2}}{2} ,
$$

{doc}`lq_permanent_income` 中的方程 {eq}`eq:kalmangain` 将其记为 $\Sigma$；此处我们记为 $p^{\mathrm{M}}$，因为这里的 $\Sigma$ 是状态的协方差矩阵。

将 {eq}`ipi_sigmahat` 和 {eq}`ipi_w` 代入 {eq}`ipi_cost_var`，并利用 $\omega^\top(1, -1, 0)^\top = \beta/(1-\beta)$，得到

```{math}
:label: ipi_beta_h

\operatorname{tr}(Q \hat\Sigma_t) = \frac{(1-\beta)^2}{\beta} \cdot \frac{\beta^2}{(1-\beta)^2} \, h_t = \beta h_t .
```

```{code-cell} ipython3
p_muth = (σ1**2 + np.sqrt(σ1**4 + 4 * σ1**2 * σ2**2)) / 2
K_muth = p_muth / (p_muth + σ2**2)
g_muth = K_muth * σ2**2

e = np.array([1.0, -1.0, 0.0])
print(f"Muth's prior variance  p = {p_muth:.6f}")
print(f"Muth's gain            K = {K_muth:.6f}")
print(f"Muth's posterior       g = {g_muth:.6f}")
print(f"consumption response 1 - β(1-K) = {1 - β*(1 - K_muth):.6f}")
print(f"\ntr(Q Σ̂) at h = g      = {np.trace(Q @ (g_muth * np.outer(e, e))):.8f}")
print(f"β h                    = {β * g_muth:.8f}")
```

## 他购买的内容

{doc}`rational_inattention` 让决策者通过先验协方差对状态进行白化，并度量 $\Sigma^{1/2} Q \Sigma^{1/2}$ 的特征向量。

对于秩一的 $Q = q \omega \omega^\top$（其中 $q = (1-\beta)^2/\beta$），该矩阵为 $q (\Sigma^{1/2}\omega)(\Sigma^{1/2}\omega)^\top$，其唯一具有正特征值的特征向量为 $\Sigma^{1/2}\omega$。

因此消费者度量的方向为 $\Sigma^{-1/2} \Sigma^{1/2}\omega = \omega$，无论他的非奇异先验协方差如何。

他购买对 $\omega^\top x_t$（即自身财富）的有噪声读数。

免费读取 $y_t$ 将问题缩小到收入未能确定的方向子空间，但不改变答案。

将 $N$ 的列取为该子空间的一组基，将权重变为 $N^\top Q N = q (N^\top\omega)(N^\top\omega)^\top$，仍为秩一，子空间内同样的论证得到方向 $N^\top\omega$。

对 $(N^\top\omega)^\top\zeta$ 的读数（其中 $\zeta$ 持有 $x_t$ 在该子空间中的坐标），在消费者已经知道的量之外，就是对 $\omega^\top x_t$ 的读数。

设

$$
\check{A} = \operatorname{diag}(\rho_1, \ldots, \rho_n),
\qquad
\check{G} = \begin{bmatrix} 1 & \cdots & 1 \end{bmatrix} ,
$$

使得 $y_t = \sum_i z_{it}$，而成分 $z_i$ 具有持续性 $\rho_i$。

此时 $\omega$ 的前 $n$ 个分量为 $1/(1 - \beta \rho_i)$，其最后一个分量仍为 $-1$。

消费者已经知道 $\sum_i z_{it}$，因此对 $\sum_i \omega_i z_{it}$ 的读数与对

```{math}
:label: ipi_persistence

\sum_{i=1}^n \Bigl( \frac{1}{1 - \beta \rho_i} - 1 \Bigr) z_{it}
= \sum_{i=1}^n \frac{\beta \rho_i}{1 - \beta \rho_i} \, z_{it}
```

的读数，告诉他的是同样的信息。

他唯一的信道报告的是其禀赋成分的持续性加权和，而对纯粹暂时性成分的权重完全为零。

他对暂时性成分已经知道他所需要知道的一切：它只在本期增加他的收入，而对其他期没有任何影响。

```{code-cell} ipython3
def measured_combination(ρ, Σ_z):
    """Directions a consumer with endowment persistences ρ would measure.

    He reads y = z_1 + ... + z_n for free, so the problem lives in the
    subspace orthogonal to the vector of ones.  Σ_z is his prior covariance
    over z.  Which directions carry positive eigenvalues does not depend on
    the price; how many he buys does.
    """
    n = len(ρ)
    q = (1 - β)**2 / β
    ω_z = 1.0 / (1.0 - β * np.asarray(ρ))
    Q_z = q * np.outer(ω_z, ω_z)

    ones = np.ones(n)                                   # y = ones' z, read for free
    Σ_y = Σ_z - np.outer(Σ_z @ ones, Σ_z @ ones) / (ones @ Σ_z @ ones)
    N = np.linalg.svd(ones.reshape(1, -1))[2][1:].T      # basis for {v : ones'v = 0}
    L = np.linalg.cholesky(N.T @ Σ_y @ N)                # whiten inside the subspace
    λ, U = np.linalg.eigh(L.T @ (N.T @ Q_z @ N) @ L)
    λ = np.maximum(λ, 0.0)

    order = np.argsort(λ)[::-1]
    combos = np.column_stack([N @ np.linalg.solve(L.T, U[:, j]) for j in order])
    return ω_z, λ[order], combos


def canonical(a):
    """Shift a combination by the multiple of the vector of ones that zeroes its
    last weight, then scale it.  Adding a multiple of the vector of ones changes
    no information, because the consumer reads the sum of the components."""
    a = a - a[-1]
    a = a / np.abs(a).max()
    a = a if a[0] > 0 else -a
    return a + 0.0                                      # clear negative zeros


for ρ in [(1.0, 0.0), (1.0, 0.8, 0.0), (1.0, 0.8, 0.5, 0.0)]:
    n = len(ρ)
    Σ_prior = np.diag(np.linspace(0.02, 0.09, n))       # an arbitrary prior
    ω_z, λ, combos = measured_combination(ρ, Σ_prior)
    pers = np.array([β * r / (1 - β * r) for r in ρ])
    print(f"persistences ρ          = {np.array(ρ)}")
    print(f"  present-value ω       = {np.round(ω_z, 4)}")
    print(f"  combination he measures = {np.round(canonical(combos[:, 0]), 4)}")
    print(f"  βρ/(1-βρ), normalized = {np.round(pers / np.abs(pers).max(), 4)}")
    print(f"  positive eigenvalues  = {int((λ > 1e-12).sum())} of {n - 1}\n")
```

消费者所度量的组合与持续性权重 {eq}`ipi_persistence` 在该组合被移动了一个使其对纯粹暂时性成分权重归零的全一向量的倍数后保持一致。

按全一向量平移对他来说不花任何代价，因为他免费读取各成分之和。

正特征值的数目印证了 {eq}`ipi_rank`：无论他的禀赋有多少个成分，值得购买的数值只有一个。

该单元格中的先验是任意选取的，答案并不依赖于它。

随机游走无论如何都没有平稳先验可用，因此下面的单元格随机抽取先验协方差，并每次都恢复出相同的组合。

```{code-cell} ipython3
rng_prior = np.random.default_rng(7)
ρ_test = (1.0, 0.8, 0.0)

for trial in range(4):
    root = rng_prior.normal(size=(3, 3))
    Σ_prior = root @ root.T + 0.2 * np.eye(3)
    _, λ, combos = measured_combination(ρ_test, Σ_prior)
    print(f"prior {trial}: combination {np.round(canonical(combos[:, 0]), 6)}   "
          f"positive eigenvalues {int((λ > 1e-12).sum())}")

pers = np.array([β * r / (1 - β * r) for r in ρ_test])
print(f"\nβρ/(1-βρ), normalized:  {np.round(pers / np.abs(pers).max(), 6)}")
```

按先验进行白化决定了他度量的精细程度，而秩一的 $Q$ 决定了他度量的内容。

## 他购买多少

消费者选择序列 $\{h_t\}$ 以最小化

```{math}
:label: ipi_dynamic

\sum_{t \geq 0} \beta^t \Bigl[ \beta h_t + \frac{\theta}{2} \bigl( \log g_t - \log h_t \bigr) \Bigr]
\qquad \text{subject to} \quad
0 < h_t \leq g_t = \mathcal{G}(h_{t-1}) ,
```

其中 {eq}`ipi_beta_h` 给出损失，下文的 {eq}`ipi_bill` 给出账单，而 {eq}`ipi_recursions` 给出

```{math}
:label: ipi_G

\mathcal{G}(h) = \frac{(h + \sigma_1^2)\sigma_2^2}{h + \sigma_1^2 + \sigma_2^2} .
```

{doc}`rational_inattention` 中的方程 {eq}`ri_dynamic` 将先验方差取为后验方差的仿射函数 $a^2 h + c^2$。

而这里，免费的收入观测介入两者之间，因此 $\mathcal{G}$ 是非线性的。

### 信息账单

{doc}`rational_inattention` 将信号定价为 $\tfrac12\log\det(I + \Sigma_t G_t^\top G_t)$ 纳特，其中 $G_t$ 持有决策者所度量的组合。

该讲座还补充说，同时看到一个外生信号的决策者支付相同的账单，只是将 $\Sigma_t$ 替换为仅由该外生信号得到的后验。

这里收入就是那个外生信号，因此该规则将 $\Sigma_t$ 替换为 $g_t$，给出

```{math}
:label: ipi_bill

\frac{\theta}{2} \log \frac{g_t}{h_t} ,
```

即消费者购买的信号与永久性成分之间、以他的历史和他刚读取的收入为条件的互信息。

他为其信号在收入数据基础上新增的信息而付费，而不为两者的重叠部分付费。

### 精度的欧拉方程

将 {eq}`ipi_dynamic` 中含 $h_t$ 的项收集起来，得到

$$
\beta^t \Bigl[ \beta h_t - \frac{\theta}{2}\log h_t + \frac{\beta\theta}{2} \log \mathcal{G}(h_t) \Bigr] ,
$$

因为对数将 $t$ 期的账单拆分为含 $h_t$ 的一项和含 $h_{t-1}$ 的一项。

因此该目标是各期仅含一个 $h_t$ 的函数之和，只有约束 $h_t \leq \mathcal{G}(h_{t-1})$ 将各个日期联系起来。

对 $h_t$ 求导得到欧拉方程

```{math}
:label: ipi_euler

\beta - \frac{\theta}{2 h_t} + \frac{\beta \theta}{2} \frac{\mathcal{G}'(h_t)}{\mathcal{G}(h_t)} = 0,
\qquad
\frac{\mathcal{G}'(h)}{\mathcal{G}(h)} = \frac{\sigma_2^2}{(h + \sigma_1^2)(h + \sigma_1^2 + \sigma_2^2)} ,
```

它推广了 {eq}`ri_euler`，且只涉及 $h_t$。

以 $p$ 和 $K$ 分别表示由 $h$ 得出的下一期先验方差和增益，则 $\mathcal{G}'(h)/\mathcal{G}(h) = (1-K)/p$。

第三项是今天精度为明天带来的节省：今天更精确的后验就是明天更精确的先验，因此明天对任何给定后验的账单都会降低。

日期 $t$ 的项 $\Phi(h) = \beta h - \tfrac{\theta}{2}\log h + \tfrac{\beta\theta}{2}\log\mathcal{G}(h)$ 是严格凸的，因为

$$
\Phi''(h) = \frac{\theta}{2}\Bigl[ \frac{1}{h^2} - \frac{\beta \sigma_2^2 (2 p + \sigma_2^2)}{p^2 (p + \sigma_2^2)^2} \Bigr]
\geq \frac{\theta}{2} \cdot \frac{1 - \beta}{h^2} > 0 ,
$$

其中 $p = h + \sigma_1^2 \geq h$ 且 $\sigma_2^2(2p + \sigma_2^2) \leq (p + \sigma_2^2)^2$。

因此方程 {eq}`ipi_euler` 只有一个根，且 $\Phi$ 在其附近先降后升。

在 $\sigma_1 > 0$ 的条件下，将 $h_t$ 提高到 $h^*$ 以上以放松明天的约束并无益处。

此时 $\mathcal{G}$ 的斜率为 $\sigma_2^4/(p+\sigma_2^2)^2 < 1$，且存在严格为正的不动点 $g^{\mathrm{M}}$，因此对任意 $h < g^{\mathrm{M}}$ 都有 $\mathcal{G}(h) > h$，特别地 $\mathcal{G}(h^*) > h^*$。

因此只要他今天设定 $h_t = h^*$，明天的约束就必然是松弛的。

而在约束绑定的情形下，即 $h_t = \mathcal{G}(h_{t-1}) < h^*$ 时，目标仍随 $h_t$ 下降，而更大的 $h_t$ 也会放松明天的约束，因此两种动机都推动他趋向同一个上界。

在这两种情形下，逐期最小化都是最优的。

方程 {eq}`ipi_euler` 不涉及 $t$，因此其根 $h^*$ 是一个常数，最优计划为

```{math}
:label: ipi_policy

h_t = \min \bigl( h^*, \mathcal{G}(h_{t-1}) \bigr) .
```

从他的收入数据本身就使他比 $h^*$ 更模糊的第一个日期起，消费者将其后验方差维持在 $h^*$。

### 他停止购买的价格

在穆斯的不动点 $h = g = K \sigma_2^2$（此处 $\mathcal{G}'/\mathcal{G} = (1-K)^2/g$）处评估 {eq}`ipi_euler`，得到价格

```{math}
:label: ipi_theta_star

\theta^* = \frac{2 \beta K \sigma_2^2}{1 - \beta (1 - K)^2}
```

在该价格处消费者停止购买。

当 $\theta \geq \theta^*$ 时他什么也不买，是穆斯的消费者；当 $\theta < \theta^*$ 时他购买信息，并将其后验方差维持在低于穆斯消费者的水平。

```{code-cell} ipython3
θ_star = 2 * β * g_muth / (1 - β * (1 - K_muth)**2)


def G(h):
    """Posterior variance that reading income alone delivers, given yesterday's h."""
    return (h + σ1**2) * σ2**2 / (h + σ1**2 + σ2**2)


def euler(h, θ):
    """Left side of the Euler equation for the posterior variance."""
    return β - θ / (2 * h) + β * θ / 2 * σ2**2 / ((h + σ1**2) * (h + σ1**2 + σ2**2))


def h_star(θ):
    """Posterior variance that the consumer holds."""
    if θ <= 0:
        return 0.0
    if euler(g_muth, θ) <= 0:                    # the corner: he buys nothing
        return g_muth
    return brentq(lambda h: euler(h, θ), 1e-16, g_muth, xtol=1e-18, rtol=8.9e-16)


print(f"θ* = {θ_star:.6f}\n")
print(" θ/θ*        h*       nats/period     K      fall in h below Muth")
for r in (0.02, 0.05, 0.2, 0.5, 0.8, 0.99, 1.0, 2.0):
    h = h_star(r * θ_star)
    nats = 0.5 * np.log(G(h) / h)
    K = (h + σ1**2) / (h + σ1**2 + σ2**2)
    print(f" {r:5.2f}   {h:.6f}     {nats:.4f}     {K:.4f}      "
          f"{1 - h/g_muth:6.1%}")
```

面临 $0.99\theta^*$ 的消费者将其后验方差维持在比穆斯的低 0.9%，而面临 $0.02\theta^*$ 的消费者将其维持在低 97%，并为此每期支付 1.44 纳特。

{numref}`fig-ipi-hstar` 描绘了 $h^*$ 以及他在不同价格下购买的纳特数。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Posterior variance and nats bought
    name: fig-ipi-hstar
---
ratios = np.linspace(0.005, 1.6, 400)
hs = np.array([h_star(r * θ_star) for r in ratios])
nats = 0.5 * np.log(G(hs) / hs)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(ratios, hs, lw=2, color='C0')
axes[0].axhline(g_muth, color='C3', linestyle='--', lw=1, label="Muth's posterior")
axes[0].axvline(1.0, color='k', linestyle=':', lw=1, label=r'$\theta^*$')
axes[0].set_xlabel(r'$\theta / \theta^*$')
axes[0].set_ylabel(r'posterior variance $h^*$')
axes[0].legend()

axes[1].plot(ratios, nats, lw=2, color='C0')
axes[1].axvline(1.0, color='k', linestyle=':', lw=1, label=r'$\theta^*$')
axes[1].set_xlabel(r'$\theta / \theta^*$')
axes[1].set_ylabel('nats per period')
axes[1].legend()

fig.tight_layout()
plt.show()
```

对 {eq}`ipi_dynamic` 的值迭代印证了策略 {eq}`ipi_policy`。

```{code-cell} ipython3
def dynamic_program(θ, n_grid=1200, tol=1e-14, max_iter=40_000):
    """Value iteration on the attention problem, with yesterday's h as the state."""
    grid = np.linspace(1e-7, g_muth, n_grid)
    feasible = grid[None, :] <= G(grid)[:, None] + 1e-15
    bill = θ / 2 * np.log(np.where(feasible, G(grid)[:, None] / grid[None, :], 1.0))
    stage = np.where(feasible, β * grid[None, :] + bill, np.inf)
    V = np.zeros(n_grid)
    for _ in range(max_iter):
        total = stage + β * V[None, :]
        choice = np.argmin(total, axis=1)
        V_new = total[np.arange(n_grid), choice]
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return grid, grid[choice]


for r in (0.1, 0.5, 0.9, 1.3):
    θ = r * θ_star
    grid, policy = dynamic_program(θ)
    print(f"θ/θ* = {r:4.1f}:  Euler h* = {h_star(θ):.6f},  "
          f"max |policy − min(h*, G(h_prev))| = "
          f"{np.max(np.abs(policy - np.minimum(h_star(θ), G(grid)))):.1e}")
```

### 一位最初信息充分的消费者

一位最初就知道 $z_{1,-1}$ 的消费者，在他的收入数据本身就使他比 $h^*$ 更模糊之前，不花一分钱；在 $\theta = 0.98\theta^*$ 时这需要四期，在 $\theta = 0.20\theta^*$ 时则无需等待。

{numref}`fig-ipi-transition` 追踪了三位这样的消费者。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Posterior variance from a sharp start
    name: fig-ipi-transition
---
fig, ax = plt.subplots()

for r, color in ((0.98, 'C0'), (0.60, 'C3'), (0.20, 'C4')):
    θ = r * θ_star
    h = 0.0
    path = []
    for t in range(12):
        h = min(h_star(θ), G(h))
        path.append(h)
    ax.plot(range(12), path, 'o-', ms=4, lw=2, color=color,
            label=rf'$\theta = {r:.2f}\,\theta^*$')

ax.axhline(g_muth, color='k', linestyle='--', lw=1, label='Muth')
ax.set_xlabel('period $t$')
ax.set_ylabel(r'posterior variance $h_t$')
ax.set_ylim(bottom=0.0)
ax.set_xlim(-0.4, 13.5)
ax.legend(loc='lower right')
plt.show()
```

## 消费与债务

因为他无噪声地读取 $y_t$，所以 $\hat z_{1t} + \hat z_{2t} = y_t$，消费函数 $c_t = (1-\beta) \omega^\top \hat x_t$ 坍缩为

```{math}
:label: ipi_consumption

c_t = \beta \hat z_{1t} + (1 - \beta)(y_t - b_t) .
```

消费者支出其扣除到期债务后的收入的 $1-\beta$，以及他对其收入中将持续部分所持信念的 $\beta$。

关注仅通过 $\hat z_{1t}$ 进入 {eq}`ipi_consumption`。

他分两步形成 $\hat z_{1t}$。

读取 $y_t$ 将他的估计移至 $\hat z_{1,t-1} + K_t(y_t - \hat z_{1,t-1})$，而他购买的信号 $s_t = z_{1t} + e_t$（其误差方差 $\nu_t = g_t h_t / (g_t - h_t)$ 给出后验方差 $h_t$）将其进一步移动：

```{math}
:label: ipi_update

\hat z_{1t} = (1 - \kappa_t) \bigl[ \hat z_{1,t-1} + K_t (y_t - \hat z_{1,t-1}) \bigr] + \kappa_t s_t ,
\qquad
\kappa_t = 1 - \frac{h_t}{g_t} .
```

购买信号上的权重 $\kappa_t$ 从穆斯消费者的 $0$ 变化到每纳特不花钱消费者的 $1$。

```{code-cell} ipython3
def gains(θ, full_information=False):
    """Coefficients of ẑ₁ on z₁, on yesterday's estimate and on the transitory
    shock, with the posterior variance h, the gain K on the income surprise,
    and the weight κ on the purchased signal."""
    h = 0.0 if full_information else h_star(θ)
    p = h + σ1**2
    g = G(h)
    K = p / (p + σ2**2)
    κ = 1.0 if h <= 0 else (0.0 if g <= h * (1 + 1e-14) else 1 - h / g)
    return (1 - κ) * K + κ, (1 - κ) * (1 - K), (1 - κ) * K * σ2, h, K, κ


def impulse_response(θ, T=30, full_information=False):
    """Paths of c and b after a unit permanent or transitory shock at t = 0."""
    c_z, c_m, c_w, h, K, κ = gains(θ, full_information)
    out = {}
    for name, (d1, d2) in (('permanent', (1.0, 0.0)), ('transitory', (0.0, 1.0))):
        z1, m, b = 0.0, 0.0, 0.0
        cs, bs = [], []
        for t in range(T):
            if t == 0:
                z1 += σ1 * d1
            w2 = d2 if t == 0 else 0.0
            z1_hat = c_z * z1 + c_m * m + c_w * w2
            y = z1 + σ2 * w2
            c = β * z1_hat + (1 - β) * (y - b)
            cs.append(c)
            bs.append(b)
            m, b = z1_hat, R * (b + c - y)
        out[name] = (np.array(cs), np.array(bs))
    return out, h, K, κ
```

```{code-cell} ipython3
specs = ((0.05, 'C0', r'$\theta = 0.05\,\theta^*$'),
         (0.40, 'C2', r'$\theta = 0.40\,\theta^*$'),
         (1.00, 'C3', 'Muth'))
full, *_ = impulse_response(0.0, full_information=True)
paths = {r: impulse_response(r * θ_star)[0] for r, _, _ in specs}
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Impulse responses of consumption and debt
    name: fig-ipi-irf
---
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

for col, shock in enumerate(('permanent', 'transitory')):
    for row, (series, symbol) in enumerate(((0, 'c'), (1, 'b'))):
        ax = axes[row, col]
        ax.plot(full[shock][series], color='k', linestyle='--', lw=1,
                label='full information')
        for r, color, label in specs:
            ax.plot(paths[r][shock][series], lw=2, color=color, label=label)
        ax.set_xlabel('periods after the shock')
        ax.set_ylabel(f'response of ${symbol}$, {shock} shock')
        if row == 0 and col == 0:
            ax.legend()

fig.tight_layout()
plt.show()
```

```{code-cell} ipython3
idx = [0, 1, 2, 5, 10, 29]
print("response of consumption at t = 0, 1, 2, 5, 10, 29\n")
print(f"full information  permanent  {np.round(full['permanent'][0][idx], 4)}")
print(f"                  transitory {np.round(full['transitory'][0][idx], 4)}\n")
for r, _, _ in specs:
    out = paths[r]
    h, K, κ = gains(r * θ_star)[3:]
    name = 'Muth' if r >= 1 else f'θ = {r:.2f} θ*'
    print(f"{name:17s}  h = {h:.5f}  K = {K:.4f}  κ = {κ:.3f}")
    print(f"                   permanent  {np.round(out['permanent'][0][idx], 4)}")
    print(f"                   transitory {np.round(out['transitory'][0][idx], 4)}\n")
```

$\sigma_1 = 0.15$ 的永久性冲击使一位完全知情的消费者移动 $0.15$，而 $\sigma_2 = 0.30$ 的暂时性冲击使他移动 $(1-\beta)\sigma_2 = 0.015$。

穆斯的消费者移动 $0.063$ 和 $0.126$。

这两个数值都等于 $1 - \beta(1-K)$ 乘以收入意外，这正是 {doc}`lq_permanent_income` 中的公式 {eq}`eq:consexample2`。

他对真正重要的冲击只应对了不到一半，而对无关紧要的冲击反应强度超过八倍。

后续的收入数据会纠正他。

{numref}`fig-ipi-irf` 中的债务面板显示了他资产状况中相同的误差。

一位完全知情的消费者在永久性冲击之后保持债务不变，并将整个暂时性冲击存入银行，这正是 {doc}`lq_permanent_income` 中的 {eq}`eq:consexample1a`。

穆斯的消费者在永久性冲击之后积累资产，因为他对此消费得太少；而在暂时性冲击之后，他耗散掉了此前存入的资产。

由于对永久性冲击储蓄过多，他最终持有的资产支撑的消费为 $0.162$，高于该冲击所应保证的 $0.150$。

由于对暂时性冲击消费过多，他最终的长期消费反应为 $0$，而一位完全知情的消费者携带的则是 $0.015$。

每纳特支付 $0.05 \theta^*$ 的消费者，其对永久性冲击的冲击响应与完全知情消费者的响应相差不到十个百分点，但对暂时性冲击的反应仍过度了一半。

不专心并不会使他的消费平滑。

他的消费增长为 $\Delta c_{t+1} = (1-\beta)\omega^\top \eta_{t+1}$，其中新信息 $\eta_{t+1}$ 具有协方差 $\Sigma_{t+1} - \hat\Sigma_{t+1}$，这是 {doc}`rational_inattention` 由全方差公式推导出的。

将 $\Sigma_{t+1} = \operatorname{diag}(p_{t+1}, \sigma_2^2, 0)$ 和 {eq}`ipi_sigmahat` 代入，并再次利用 $\omega^\top(1,-1,0)^\top = \beta/(1-\beta)$，得到

```{math}
:label: ipi_var_dc

\operatorname{Var}(\Delta c) = \sigma_1^2 + (1-\beta)^2 \sigma_2^2 + (1 - \beta^2) h .
```

前两项是完全知情的消费者所承受的，因此任何 $h > 0$ 都会在任何价格和任何校准下提高消费增长的方差。

```{code-cell} ipython3
var_full = σ1**2 + (1 - β)**2 * σ2**2

print(f"full information  Var(Δc) = {var_full:.8f}\n")
print(" θ/θ*      h*       Var(Δc)     ratio to full information")
for r in (0.05, 0.3, 0.7, 1.0):
    h = h_star(r * θ_star)
    var = var_full + (1 - β**2) * h
    print(f" {r:5.2f}   {h:.6f}   {var:.8f}   {var/var_full:.4f}")

h_m = h_star(2 * θ_star)
print(f"\nat Muth's corner, from {var_full + (1 - β**2) * h_m:.10f}")
print(f"and from [1 - β(1-K)]²(p + σ2²) {(1 - β*(1 - K_muth))**2 * (p_muth + σ2**2):.10f}")
```

穆斯的消费者在其消费增长方差上比完全知情的消费者高出百分之十五。

方程 {eq}`ipi_var_dc` 与 {eq}`eq:consexample2` 中的响应 $1 - \beta(1-K)$（后者乘以方差为 $p^{\mathrm{M}} + \sigma_2^2$ 的收入创新）在穆斯的角点处一致到打印出的最后一位数字。

他的修正在完全知情消费者所响应的新信息之上又添加了噪声，而购买关注可以消除其中的大部分：超额部分随价格从 $\theta^*$ 降到 $0.05\theta^*$ 而从百分之十五降到百分之一。

在他自身的信息下，消费在任何价格下都仍是一个鞅。

他的估计满足 $\hat x_{t+1} = (\tilde A - \tilde B F)\hat x_t + \eta_{t+1}$ 且 $\mathbb{E}_t \eta_{t+1} = 0$，因此若 $\omega^\top(\tilde A - \tilde B F) = \omega^\top$，则 $c_t = (1-\beta)\omega^\top \hat x_t$ 是一个鞅。

```{code-cell} ipython3
print(f"ω'(A - BF) = {ω @ (A_lq - B_lq @ F)}")
print(f"ω'         = {ω}")
```

现值权重是闭环矩阵关于特征值一的左特征向量。

该陈述与消费者知道多少无关，这正是为什么 {doc}`lq_permanent_income` 中的 {eq}`eq:sprob5` 能在他不专心的情况下依然成立。

## 计划的代价

分解式 {eq}`ipi_decomposition` 和每期代价 {eq}`ipi_beta_h` 给出损失

```{math}
:label: ipi_total

L_{\text{full}} + \frac{\beta h^*}{1 - \beta} ,
\qquad
L_{\text{full}} = \operatorname{tr}(P \Sigma_0) + \frac{\beta}{1-\beta} \operatorname{tr}(P \tilde C \tilde C^\top) ,
```

对于从零期起就保持 $h_t = h^*$ 的消费者而言。

此处日期零的均值 $\bar x_0$ 为零，这去掉了 {doc}`rational_inattention` 中方程 {eq}`ri_full_info` 所携带的项 $\bar x_0^\top P \bar x_0$。

我们让消费者从自身计划所维持的日期零条件方差开始，即 $\Sigma_0 = \operatorname{diag}(h^* + \sigma_1^2, \sigma_2^2, 0)$，因此 $\Sigma_0$ 随 $\theta$ 变化，并将第二个 $h^*$ 带入下表。

当 $P = (1-\beta)\omega\omega^\top$ 时，这两部分为

```{math}
:label: ipi_split

\operatorname{tr}(P \Sigma_0) + \frac{\beta}{1-\beta}\operatorname{tr}(P \tilde C \tilde C^\top)
= \underbrace{\frac{1}{1-\beta}\operatorname{tr}(P \tilde C \tilde C^\top)}_{\text{free of the plan}}
+ \frac{h^*}{1-\beta} ,
```

因为 $\Sigma_0 = \tilde C \tilde C^\top + \operatorname{diag}(h^*, 0, 0)$。

花括号下方的项是完全知情消费者所承受的，因为 $h^* = 0$ 使他拥有 $\Sigma_0 = \tilde C \tilde C^\top$，在此校准下其数值为 $9.09$。

相对于一位完全知情的消费者，他承受的是 $(1+\beta) h^* / (1-\beta)$，在 $\beta = 0.95$ 时为 $39 h^*$，因为他的计划不仅恶化了此后每一期的后验，也恶化了他零期的先验。

相对于他自身零期的问题（把 $\Sigma_0$ 视为给定），他的计划是在 {eq}`ipi_total` 的信息项 $\beta h^*/(1-\beta) = 19 h^*$ 与他的账单之间权衡，{ref}`ipi_ex3` 绘制了两者之间的前沿。

这两种度量回答的是不同的问题，下表报告的是第一种。

下面的单元格通过传播 {eq}`ipi_consumption` 和 {eq}`ipi_update` 所生成线性系统的二阶矩，直接计算 $\mathbb{E}_0 \sum_t \beta^t c_t^2$，并将其与 {eq}`ipi_total` 比较。

```{code-cell} ipython3
def exact_loss(θ, T=4000):
    """E Σ βᵗ c_t² from the second moments of (z₁, ẑ₁ carried in, b)."""
    c_z, c_m, c_w, h, K, κ = gains(θ)
    p, g = h + σ1**2, G(h)
    ν = np.inf if κ == 0 else g * h / (g - h)
    s_ξ = 0.0 if κ == 0 else κ * np.sqrt(ν)

    # ẑ₁ = c_z z₁ + c_m m + c_w w₂ + s_ξ ξ ;  c = β ẑ₁ + (1−β)(z₁ + σ₂ w₂ − b)
    G_c = np.array([β * c_z + (1 - β), β * c_m, -(1 - β)])
    H_c = np.array([β * c_w + (1 - β) * σ2, β * s_ξ])
    A_v = np.vstack([[1.0, 0.0, 0.0],
                     [c_z, c_m, 0.0],
                     R * (np.array([0.0, 0.0, 1.0]) + G_c - np.array([1.0, 0.0, 0.0]))])
    B_v = np.array([[0.0, 0.0, σ1],
                    [c_w, s_ξ, 0.0],
                    [R * (H_c[0] - σ2), R * H_c[1], 0.0]])

    M, total, disc = np.diag([p, 0.0, 0.0]), 0.0, 1.0
    for _ in range(T):
        total += disc * (G_c @ M @ G_c + H_c @ H_c)
        disc *= β
        M = A_v @ M @ A_v.T + B_v @ B_v.T
    return total, h, p


shock_term = β / (1 - β) * np.trace(P @ C_lq @ C_lq.T)
free_of_plan = σ1**2 / (1 - β) + (1 - β) * σ2**2 + shock_term
gaps = []

print(f"part of the loss free of the plan: {free_of_plan:.6f}\n")
print(" θ/θ*      h*       exact loss   decomposition   cost of imprecision   share")
for r in (0.02, 0.05, 0.3, 0.7, 1.0):
    total, h, p = exact_loss(r * θ_star)
    L_full = np.trace(P @ np.diag([p, σ2**2, 0.0])) + shock_term
    info = β * h / (1 - β)
    gaps.append(abs(total - L_full - info))
    print(f" {r:5.2f}   {h:.6f}  {total:11.7f}  {L_full + info:11.7f}       "
          f"{(1 + β) * h / (1 - β):9.6f}       {(1 + β) * h / (1 - β) / free_of_plan:6.2%}")
print(f"\nlargest discrepancy between the first two: {max(gaps):.1e}")
```

两种计算结果在九位数字上一致。

该残差反映的是 $\varepsilon = 10^{-10}$，而不是对该求和在 $T = 4000$ 处截断所带来的误差，后者的贡献约为 $\beta^{4000} \approx 10^{-89}$。

函数 `exact_loss` 从不涉及 $P$，因此这一差距衡量的是 $\varepsilon$ 引入到 $P$ 中的误差，而 $(P_\varepsilon - P)/\varepsilon$ 的对角线为 $(0, 19, 20)$，相对于 {eq}`ipi_closed` 中精确的 $P$。

因此该差距约为 $34\varepsilon$，且不随 $\theta$ 变化，因为 $\Sigma_0$ 和 $\tilde C \tilde C^\top$ 都是对角阵，所以只有该对角线参与计算，而计划只在其消失的那一项上改变 $\Sigma_0$。

穆斯的消费者比完全知情的消费者多承受百分之十五，而 $\theta = 0.3\theta^*$ 处的消费者多承受百分之五。

这些份额正是 {eq}`ipi_var_dc` 的超额方差，并非巧合。

{eq}`ipi_split` 中花括号下方的项等于完全知情下 $\operatorname{Var}(\Delta c)$ 除以 $(1-\beta)^2$，而 $(1+\beta)h/(1-\beta)$ 等于 $(1-\beta^2)h$ 除以 $(1-\beta)^2$，因此这两个比率在任何校准下都是同一个数字。

他的损失中由不精确所占的份额，正是他消费增长过度波动的那个份额。

## 条件方差权重中的两股力量

{doc}`rational_inattention` 中的方程 {eq}`ri_Q` 使 $Q$ 在 $\tilde B = 0$ 时消失。

一位无法根据所学采取行动的消费者什么也不买，而这里的消费者通过债务采取行动，这正是 $\tilde B$ 所携带的。

定义 $Q = R_{\mathrm{LQ}} + \beta \tilde A^\top P \tilde A - P$ 将激励与抑制区分开，{doc}`rational_inattention` 中对 {eq}`ipi_decomposition` 的推导揭示了每一项的来源。

$R_{\mathrm{LQ}}$ 项是单位条件方差直接通过收益所带来的代价，此处为零。

$-P$ 项是抑制项：$t$ 期更精确的后验会使 $t$ 期到来的新信息 $\eta_t$ 更具波动性，因为全方差公式赋予 $\eta_t$ 协方差 $\Sigma_t - \hat\Sigma_t$，而这种波动性使消费者付出代价 $\operatorname{tr}(P(\Sigma_t - \hat\Sigma_t))$。

$\beta \tilde A^\top P \tilde A$ 项是激励项：$t$ 期更精确的后验就是 $t+1$ 期更精确的先验。

```{code-cell} ipython3
print(f"R_LQ            diag  {np.diag(R_lq)}")
print(f"−P              diag  {np.diag(-P)}")
print(f"+β A'PA         diag  {np.diag(β * A_lq.T @ P @ A_lq)}")
print(f"Q = the sum     diag  {np.diag(Q)}")
print(f"\neigenvalues of Q      {np.round(np.linalg.eigvalsh(Q), 12) + 0.0}")
```

激励胜过抑制，因为 {doc}`rational_inattention` 中的方程 {eq}`ri_Q` 将 $Q$ 写成一个半正定形式。

在 $R_{\mathrm{LQ}} = 0$ 的情况下，他为永久性成分的精度所愿意支付的金额等于这两个矩阵 $(1,1)$ 项之差，在 $\beta = 0.95$ 时分别为 $21.05$ 和 $20$。

{cite:t}`Turmuhambetova2005` 在连续时间中以一个非常不同的收益函数发现了这两种力量。

她的主体具有幂效用 $C^\lambda / \lambda$，看不到自己的财富 $W_t$，并以超比例上升的速率 $\kappa_t$ 为精度付费。

{doc}`rational_inattention` 报告了她的一阶条件

$$
\kappa^* = \vartheta \gamma \Bigl( \tfrac{1}{2} V_{\hat W \hat W} - V_\gamma \Bigr) ,
$$

其中 $\gamma$ 是他对财富的后验方差，$\vartheta$ 对他的精度成本进行缩放。

她的 $\gamma$ 是后验方差，而非 {eq}`ipi_criterion` 中的极乐消费，她的 $\kappa_t$ 是信息速率，而非 {eq}`ipi_update` 对购买信号所施加的权重。

她的条件设定 $\kappa^* > 0$，因此 $-V_\gamma$ 超过 $-\tfrac12 V_{\hat W \hat W} > 0$，而这一激励对应着这里的 $\beta \tilde A^\top P \tilde A$。

她的 $\tfrac12 V_{\hat W \hat W} < 0$ 是抑制项，对应着这里的 $-P$：购买精度使他对自身财富的估计更具波动性，而一位凹性主体会拒绝这种额外的波动性。

在这里，对任何线性二次问题都有 $Q \succeq 0$ 成立，因此抑制项从不会取胜，对任何其行动能够影响状态的消费者而言，精度总是有价值的。

她的价值函数 $V = f(\gamma, t)\hat W^\lambda / \lambda$ 使 $V_{\hat W \hat W}$ 在 $\hat W$ 降至零时发散，因此抑制项可以取胜，一位估计自己财富很低的主体便什么也不买。

因此她的主体的关注程度随其财富而变化。

而这里的消费者无需参照自己的财富就能规划他的关注，因为 $Q$ 是一个常数矩阵，{eq}`ipi_policy` 不依赖于任何实现的数据。

他的消费正是 {cite:t}`Hall1978` 所推导出的鞅，{doc}`lq_permanent_income` 中的 {eq}`eq:sprob5` 由他的一阶条件得出该鞅。

该鞅并不意味着他对不精确漠不关心，因为 $Q$ 通过行动渠道为条件方差定价。

## 结语

我们围绕秩界 {eq}`ipi_rank` 来组织本讲座。

一个拥有 $m$ 个控制变量的决策者，最多只会花钱学习状态的 $m$ 种线性组合，无论状态的维数如何，也无论其各成分的持续性如何，因为不精确只能通过他所采取的行动触及他的目标。

对永久收入消费者而言 $m = 1$，他购买的是对其财富 $\omega^\top x_t$ 的读数，这对持续性为 $\rho$ 的禀赋成分以 $1/(1-\beta\rho)$ 加权。

他已经知道 $b_t$ 以及各成分之和，因此他所付费购买的是持续性加权的组合 {eq}`ipi_persistence`，它对该成分以 $\beta\rho/(1-\beta\rho)$ 加权，而对纯粹暂时性成分权重为零。

{ref}`ipi_ex2` 表明，加入一种耐用品和第二个控制变量并不会给他第二个值得购买的数值，因为他的禀赋仍然只通过他唯一预算约束中的那一个现值触及他。

而一个直接进入其收益的第二隐藏状态，确实会给他第二个数值。

{cite:t}`Sims2003` 希望在没有调整成本或错误预期的情况下，得到对冲击迟缓且不完全的响应。

每纳特支付 $\theta$ 的消费者正是迟缓而不完全地作出响应，正如 {numref}`fig-ipi-irf` 所示；而当价格高于 $\theta^*$ 时，他便满足于 {cite:t}`Muth1960` 交给他的那个滤波器。

## 练习

```{exercise-start}
:label: ipi_ex1
```

本练习探讨消费者对关注的支付意愿如何取决于其禀赋中永久性变化与暂时性变化的组合。

1. 利用穆斯不动点处的 $g = K\sigma_2^2 = (1-K)p$，从 {eq}`ipi_euler` 推导出 {eq}`ipi_theta_star`。

2. 在 $\sigma_2$ 保持不变的情况下，绘制 $\theta^*/\sigma_2^2$ 对 $\sigma_1/\sigma_2$ 的关系图。

3. 求出当 $\sigma_1/\sigma_2 \to 0$ 和 $\sigma_1/\sigma_2 \to \infty$ 时的两个极限，并解释为什么一位禀赋几乎全是暂时性的消费者不会为关注付费。

```{exercise-end}
```

```{solution-start} ipi_ex1
:class: dropdown
```

以下是一种解法。

**第一部分。** 在穆斯的不动点处 $h = g$，因此 {eq}`ipi_euler` 读作

$$
\beta - \frac{\theta}{2g} + \frac{\beta\theta}{2}\frac{1-K}{p} = 0 .
$$

将 $g = (1-K)p$ 代入第三项，把 $(1-K)/p$ 变成 $(1-K)^2/g$，于是

$$
\theta \Bigl[ \frac{1}{2g} - \frac{\beta(1-K)^2}{2g} \Bigr] = \beta ,
$$

将其重新整理即得 {eq}`ipi_theta_star`，其中 $g = K\sigma_2^2$。

当 {eq}`ipi_euler` 左边在 $h = g$ 处非正时消费者什么也不买，这发生在 $\theta \geq \theta^*$ 时。

**第二和第三部分。**

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The threshold price of information
    name: fig-ipi-threshold
---
def threshold(s1, s2):
    """The price at which a consumer with these volatilities stops buying."""
    p = (s1**2 + np.sqrt(s1**4 + 4 * s1**2 * s2**2)) / 2
    K = p / (p + s2**2)
    return 2 * β * K * s2**2 / (1 - β * (1 - K)**2), K


ratios = np.logspace(-2, 2, 400)
thresholds = np.array([threshold(r * σ2, σ2)[0] for r in ratios]) / σ2**2

fig, ax = plt.subplots()
ax.semilogx(ratios, thresholds, lw=2, color='C0')
ax.axhline(2 * β, color='C3', linestyle='--', lw=1, label=r'$2\beta$')
ax.set_xlabel(r'$\sigma_1 / \sigma_2$')
ax.set_ylabel(r'$\theta^* / \sigma_2^2$')
ax.legend()
plt.show()

for r in (0.01, 0.1, 0.5, 1.0, 10.0, 100.0):
    t, K = threshold(r * σ2, σ2)
    print(f"σ1/σ2 = {r:6.2f}:  K = {K:.6f}   θ*/σ2² = {t/σ2**2:.6f}")
```

{numref}`fig-ipi-threshold` 显示 $\theta^*$ 随 $\sigma_1/\sigma_2$ 的增大而单调上升，从 $0$ 增至 $2\beta\sigma_2^2$。

当 $\sigma_1/\sigma_2 \to \infty$ 时，$K \to 1$，$g^{\mathrm{M}} \to \sigma_2^2$，因此 {eq}`ipi_theta_star` 趋向 $2\beta\sigma_2^2$。

暂时性方差限定了支付意愿的上限，因为暂时性成分是唯一掩盖永久性成分的东西。

当 $\sigma_1/\sigma_2 \to 0$ 时，$K \to 0$，$g^{\mathrm{M}} \to 0$，因此 $\theta^* \to 0$。

一位禀赋几乎全是暂时性的消费者，其永久性成分接近于零，而穆斯的滤波器早已告诉了他这一点。

支付意愿随永久性变化所占份额的上升而上升，并逼近其上限 $2\beta\sigma_2^2$，因此一位永久性成分占主导的消费者支付最多。

```{solution-end}
```

```{exercise-start}
:label: ipi_ex2
```

本练习将秩界 {eq}`ipi_rank` 应用于一位拥有两个控制变量的消费者。

给消费者配备一种耐用品。

他以固定价格 $q_d$ 购买 $i_t$ 单位的耐用品，其存量满足 $d_{t+1} = (1-\delta)d_t + i_t$，而他每期的损失为

$$
(c_t - \gamma)^2 + \psi (d_t - \bar d)^2 + \chi i_t^2 ,
$$

其中 $\bar d$ 是他想要持有的存量，$\chi$ 向他收取调整该存量的一项小成本。

他的预算约束变为 $c_t + q_d i_t + b_t = \beta b_{t+1} + y_t$，他的状态为 $(z_{1t}, z_{2t}, z_{3t}, b_t, d_t)$，其中禀赋有三个成分，而他的控制变量为 $(c_t - \gamma, i_t)$。

他观测 $y_t$、$b_t$ 和 $d_t$，因此三个禀赋成分是他唯一的隐藏状态。

取禀赋的持续性为 $(1, 0.8, 0)$，并令 $\delta = 0.10$，$q_d = 1$，$\psi = 0.5$，$\chi = 0.02$。

第一和第二部分询问 $P$、$F$ 和 $Q$，冲击方差不会进入其中。

常数 $\bar d$ 的表现与 $\gamma$ 相同：它只移动他决策规则的截距，而不改变乘以禀赋、债务和他的存量的 $P$、$F$、$Q$ 各块，因此下面的代码将两个常数都设为零。

1. 建立矩阵，求解里卡蒂方程，并验证 {eq}`ipi_rank`。$Q$ 的秩是多少？

2. 乘以隐藏禀赋成分的 $Q$ 的块的秩是多少？消费者购买了多少个数值？

3. 通过检视 $F$ 的各行来解释第二部分的答案，并找出一种对该问题的修改方式，使消费者获得第二个值得购买的数值。

```{exercise-end}
```

```{solution-start} ipi_ex2
:class: dropdown
```

以下是一种解法。

```{code-cell} ipython3
ρ_3 = np.array([1.0, 0.8, 0.0])
δ_d, q_d, ψ, χ = 0.10, 1.0, 0.5, 0.02

A_d = np.zeros((5, 5))
A_d[:3, :3] = np.diag(ρ_3)
A_d[3, :3] = -R
A_d[3, 3] = R
A_d[4, 4] = 1 - δ_d

B_d = np.zeros((5, 2))
B_d[3, 0], B_d[3, 1], B_d[4, 1] = R, R * q_d, 1.0

R_d = np.diag([0.0, 0.0, 0.0, ε, ψ])
H_d = np.diag([1.0, χ])

P_d, F_d = riccati(A_d, B_d, R_d, H_d, β)
S_d = H_d + β * B_d.T @ P_d @ B_d
Q_d = R_d + β * A_d.T @ P_d @ A_d - P_d

print(f"max |Q - F'(H + β B'PB)F| = {np.max(np.abs(Q_d - F_d.T @ S_d @ F_d)):.2e}")
print(f"rank of Q                 = {np.linalg.matrix_rank(Q_d, tol=1e-8)}")
print(f"rank of the endowment block = "
      f"{np.linalg.matrix_rank(Q_d[:3, :3], tol=1e-9)}")
print(f"\nF =\n{np.round(F_d, 6)}")
print(f"\nratio of the two rows over the endowment components: "
      f"{np.round(F_d[1, :3] / F_d[0, :3], 6)}")
```

**第一和第二部分。** $Q$ 的秩为二，这与两个控制变量下 {eq}`ipi_rank` 所允许的一致，但乘以三个禀赋成分的 $Q$ 的块秩为一。

消费者仍然只购买一个数值。

**第三部分。** $F$ 的两行在禀赋成分上成比例，精确到该单元格所打印的六位数字。

两个控制变量都只通过现值 $\check G(I - \beta\check A)^{-1}z_t$ 对禀赋作出响应，因为禀赋只通过唯一的预算约束进入消费者的问题，而该约束只包含那一个数值。

增加物品和增加资产只会增加控制变量，而不会增加信道。

而一个直接进入收益的第二隐藏状态确实会增加一个信道。

将常数 $\bar d$ 替换为一个隐藏且变动的量，于是损失变为 $(c_t - \gamma)^2 + \psi(d_t - \tau_t)^2 + \chi i_t^2$，其中 $\tau_{t+1} = \rho_\tau \tau_t + \sigma_\tau w_{t+1}$，取 $\rho_\tau = 0.85$ 和 $\sigma_\tau = 0.25$。

消费者不再知道他想要多大的存量，他不得不去弄清楚。

下面的单元格将禀赋简化为两个成分，以使隐藏状态保持三维，这样收入便免费揭示 $z_{1t} + z_{2t}$，而对 $\tau_t$ 则毫无揭示。

```{code-cell} ipython3
ρ_τ, σ_τ = 0.85, 0.25

A_2 = np.zeros((5, 5))
A_2[0, 0], A_2[1, 1], A_2[2, 2] = 1.0, 0.0, ρ_τ        # z1, z2, τ
A_2[3, 0], A_2[3, 1], A_2[3, 3] = -R, -R, R            # debt
A_2[4, 4] = 1 - δ_d                                    # durable stock

B_2 = np.zeros((5, 2))
B_2[3, 0], B_2[3, 1], B_2[4, 1] = R, R * q_d, 1.0

R_2 = np.zeros((5, 5))
R_2[3, 3], R_2[4, 4], R_2[2, 2] = ε, ψ, ψ
R_2[2, 4] = R_2[4, 2] = -ψ                             # the cross term in (d − τ)²

P_2, F_2 = riccati(A_2, B_2, R_2, H_d, β)
Q_2 = R_2 + β * A_2.T @ P_2 @ A_2 - P_2
Q_h = Q_2[:3, :3]

print(f"rank of the hidden block = {np.linalg.matrix_rank(Q_h, tol=1e-9)}")

Σ_h = np.diag([σ1**2, σ2**2, σ_τ**2 / (1 - ρ_τ**2)])  # τ at its stationary variance
D = np.array([1.0, 1.0, 0.0])                          # income reveals z1 + z2
Σ_y = Σ_h - np.outer(Σ_h @ D, Σ_h @ D) / (D @ Σ_h @ D)
N_2 = np.linalg.svd(D.reshape(1, -1))[2][1:].T
L_2 = np.linalg.cholesky(N_2.T @ Σ_y @ N_2)
λ_2 = np.linalg.eigvalsh(L_2.T @ (N_2.T @ Q_h @ N_2) @ L_2)
λ_2 = np.sort(np.maximum(λ_2, 0.0))[::-1]

print(f"2λ in the residual subspace = {np.round(2 * λ_2, 6)}")
for θ in (0.0005, 0.003, 0.02, 0.06, 0.2):
    bought = int((2 * λ_2 > θ).sum())
    nats = np.sum(np.where(2 * λ_2 > θ, 0.5 * np.log(2 * np.maximum(λ_2, 1e-300) / θ), 0.0))
    print(f"  θ = {θ:7.4f}:  numbers bought = {bought}   nats = {nats:.4f}")
```

隐藏块现在的秩为二，一旦 $\theta$ 降到两个白化特征值中较小的那个以下，即单元格打印出的 $2\lambda_2 = 0.032$，消费者便购买第二个数值。

他既花钱弄清楚自己有多富有，也花钱弄清楚他想要多大的存量，而 {doc}`rational_inattention` 中的注水规则对这两者进行了排序。

这里的先验是模型自身的先验，其中 $\tau$ 处于其平稳方差，入场价格和两个方向都随之变化。

而隐藏块的秩则不随之变化，这正是本练习所询问的。

该单元格还应用了静态注水规则，而非动态欧拉方程 {eq}`ipi_euler`，因此低估了一位前瞻性消费者会购买多少。

```{solution-end}
```

```{exercise-start}
:label: ipi_ex3
```

本练习描绘了消费者为信息所支付的代价与他所承受的损失之间的前沿，这正是 {doc}`rational_inattention` 中关于静态问题前沿那一节所绘制的曲线。

该讲座发现前沿的斜率为 $-\theta$。

消费者自己的问题所权衡的损失为 $\sum_t \beta^t \beta h_t$，而一个常数计划使之成为 $\beta h/(1-\beta)$。

与之相伴的纳特数是他实际支付的那些。

他在 $t$ 期的账单为 $\tfrac{\theta}{2}[\log \mathcal{G}(h_{t-1}) - \log h_t]$，因此给定 $h_{-1}$ 且每期 $h_t = h$，他所购买的纳特数折现为

```{math}
:label: ipi_nats

\mathcal{N}(h) = \tfrac{1}{2}\log \mathcal{G}(h_{-1})
+ \frac{\beta}{1-\beta} \cdot \tfrac{1}{2}\log \mathcal{G}(h)
- \frac{1}{1-\beta} \cdot \tfrac{1}{2}\log h ,
```

其中含 $\mathcal{G}(h)$ 的项携带 $\beta/(1-\beta)$ 而非 $1/(1-\beta)$，因为 $t$ 期更精确的后验会使 $t+1$ 期的账单变便宜，而不是 $t$ 期的账单。

取 $h_{-1} = g^{\mathrm{M}}$，这使穆斯的消费者位于原点。

1. 对低于 $\theta^*$ 的一组价格，绘制 $\beta h^*/(1-\beta)$ 对 $\mathcal{N}(h^*)$ 的关系图。

2. 对两个坐标轴分别关于 $h$ 求导，利用欧拉方程 {eq}`ipi_euler`，证明斜率为 $-\theta$，正如静态问题中那样。用数值方法加以验证。

3. 一位比较稳态的读者可能会改为将纳特数度量为 $\tfrac{1}{2}\log(\mathcal{G}(h)/h) \big/ (1-\beta)$，即一位始终持有 $h$ 的消费者的每期账单。证明这一度量使前沿看起来比 $-\theta$ 更陡峭，陡峭的倍数为

$$
\frac{1/h^* - \beta\, \mathcal{G}'(h^*)/\mathcal{G}(h^*)}{1/h^* - \mathcal{G}'(h^*)/\mathcal{G}(h^*)} ,
$$

报告该因子在此处的数值大小，并说明第二种度量将哪一项重复计算了一次。

```{exercise-end}
```

```{solution-start} ipi_ex3
:class: dropdown
```

以下是一种解法。

**第二部分。** 对 {eq}`ipi_nats` 和损失求导，得到

$$
\frac{d\,\mathcal{N}}{dh} = \frac{1}{2(1-\beta)}\Bigl( \beta\frac{\mathcal{G}'(h)}{\mathcal{G}(h)} - \frac{1}{h} \Bigr) ,
\qquad
\frac{d}{dh}\frac{\beta h}{1-\beta} = \frac{\beta}{1-\beta} .
$$

欧拉方程 {eq}`ipi_euler` 重排后为 $\beta = \tfrac{\theta}{2}\bigl(1/h - \beta \mathcal{G}'/\mathcal{G}\bigr)$，将其代入这两个导数之比，得到

$$
\frac{d\,\text{loss}}{d\,\mathcal{N}} = \frac{-2\beta}{1/h - \beta \mathcal{G}'/\mathcal{G}} = -\theta .
$$

**第三部分。** 第二种度量求导得到 $\tfrac{1}{2(1-\beta)}(\mathcal{G}'/\mathcal{G} - 1/h)$，它将 $\beta\mathcal{G}'/\mathcal{G}$ 替换为 $\mathcal{G}'/\mathcal{G}$，因此两个斜率之比即为所述因子。

它重复计算的那一项是 $\log\mathcal{G}(h)$，它对该项的权重为 $1/(1-\beta)$，而 {eq}`ipi_nats` 对其的权重为 $\beta/(1-\beta)$。

一位始终持有 $h$ 的消费者也享有更便宜的零期参考方差 $\mathcal{G}(h)$，而第二种度量未经折现就将这一节省归功于他的计划。

而在零期选择 $h$ 的消费者继承的则是 $\mathcal{G}(h_{-1})$，并且无法改变它。

**第一和第三部分。** {numref}`fig-ipi-frontier` 绘制了带有两条切线的前沿。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Nats bought against loss borne
    name: fig-ipi-frontier
---
def nats_paid(h):
    """Discounted nats a consumer buys who holds h from date zero, with h₋₁ = gᴹ."""
    return (0.5 * np.log(G(g_muth)) + β / (1 - β) * 0.5 * np.log(G(h))
            - 0.5 * np.log(h) / (1 - β))


def plan_loss(h):
    """Discounted loss that his plan trades against the bill."""
    return β * h / (1 - β)


grid = np.linspace(0.004, 1.0, 400) * θ_star
hs = np.array([h_star(θ) for θ in grid])

fig, ax = plt.subplots()
ax.plot(nats_paid(hs), plan_loss(hs), lw=2, color='C0')

for j, θ in enumerate((0.25 * θ_star, 0.7 * θ_star)):
    h = h_star(θ)
    span = np.array([-6.0, 6.0])
    ax.plot(nats_paid(h) + span, plan_loss(h) - θ * span,
            color='C3', linestyle='--', lw=1,
            label=r'slope $-\theta$' if j == 0 else None)
    ax.plot([nats_paid(h)], [plan_loss(h)], 'o', color='C3', ms=5)

ax.plot([0.0], [plan_loss(g_muth)], 's', color='k', ms=6)
ax.annotate('Muth', xy=(0.0, plan_loss(g_muth)), xytext=(0.9, plan_loss(g_muth) * 0.96))
ax.set_xlabel('discounted nats bought')
ax.set_ylabel('discounted loss from imprecision')
ax.set_xlim(-0.4, nats_paid(hs).max())
ax.set_ylim(0, plan_loss(g_muth) * 1.08)
ax.legend()
plt.show()
```

```{code-cell} ipython3
def G_ratio(h):
    """𝒢'(h) / 𝒢(h)."""
    return σ2**2 / ((h + σ1**2) * (h + σ1**2 + σ2**2))


def nats_stationary(h):
    """Nats per period of a consumer who has always held h, discounted."""
    return 0.5 * np.log(G(h) / h) / (1 - β)


print("   θ/θ*      slope      −θ      stationary slope   factor")
for r in (0.1, 0.2, 0.4, 0.6, 0.8, 0.95):
    θ = r * θ_star
    h, e = h_star(θ), 1e-7
    h0, h1 = h_star(θ * (1 - e)), h_star(θ * (1 + e))
    d_loss = plan_loss(h1) - plan_loss(h0)
    slope = d_loss / (nats_paid(h1) - nats_paid(h0))
    stationary = d_loss / (nats_stationary(h1) - nats_stationary(h0))
    factor = (1 / h - β * G_ratio(h)) / (1 / h - G_ratio(h))
    print(f"  {r:5.2f}  {slope:+.7f}  {-θ:+.7f}     {stationary:+.7f}   {factor:.4f}")
```

斜率与 $-\theta$ 吻合到七位数字，因此动态前沿与 {doc}`rational_inattention` 中静态前沿具有相同的斜率。

而稳态度量使其看起来更陡峭，在 $\theta = 0.1\theta^*$ 时陡峭百分之0.8，在 $\theta = 0.95\theta^*$ 时陡峭百分之2.9，该单元格打印出的因子解释了这一差异的全部。

穆斯的消费者位于横轴的原点，承受 $\beta g^{\mathrm{M}}/(1-\beta) = 0.668$。

随着价格上升斜率变陡，因此前沿是凸的，一位已经购买了许多纳特的消费者再多买一个所能降低的损失也就越少。

面临 $\theta \to 0$ 的消费者会一路向右延伸，使其损失趋于零，并无限制地购买信息。

```{solution-end}
```