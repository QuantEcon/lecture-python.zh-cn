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
  title: 信息投影
  headings:
    Overview: 概览
    A three-point identity: 一个三点恒等式
    Two kinds of straight lines: 两种直线
    Two projections and two Pythagorean theorems: 两种投影与两个毕达哥拉斯定理
    Two projections and two Pythagorean theorems::The e-projection onto a linear family: 线性族上的 e-投影
    Two projections and two Pythagorean theorems::The m-projection onto an exponential family: 指数族上的 m-投影
    Maximum likelihood is an m-projection: 最大似然是一种 m-投影
    Maximum likelihood is an m-projection::Correct specification: 正确设定
    Maximum likelihood is an m-projection::Misspecification: 误设定
    Independence and mutual information: 独立性与互信息
    Maximum entropy and large deviations: 最大熵与大偏差
    Worst-case models in robust control: 鲁棒控制中的最坏情形模型
    'Matrix balancing: RAS and Sinkhorn': 矩阵平衡：RAS 和辛克霍恩
    'Matrix balancing: RAS and Sinkhorn::Updating an input–output table': 更新投入产出表
    'Matrix balancing: RAS and Sinkhorn::Entropy-regularized optimal transport': 熵正则化最优传输
    'Matrix balancing: RAS and Sinkhorn::Shadow prices and logit choice': 影子价格与 logit 选择
    'Matrix balancing: RAS and Sinkhorn::An exponential family of plans': 方案的指数族
    'Matrix balancing: RAS and Sinkhorn::A cost of information': 信息成本
    Chernoff information: 切尔诺夫信息
    Concluding remarks: 结语
    Exercises: 练习
---

(information_projections)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 信息投影

```{contents} Contents
:depth: 2
```

## 概览

在欧几里得几何中，一个点在某个集合上的投影，是该集合中与这个点最接近的点。

当集合是一条直线或一个平面时，投影是唯一的，连接该点与其投影的线段与集合成直角相交，并且满足毕达哥拉斯定理。

本讲描述了概率分布的类似结果，用库尔贝克-莱布勒（Kullback–Leibler，KL）散度代替平方距离。

由于 KL 散度不是对称的，一个分布在集合 $\mathcal{S}$ 上有两种投影：

* $q$ 在 $\mathcal{S}$ 上的 **e-投影** 是使 $D_{KL}(p \| q)$ 最小化的 $p \in \mathcal{S}$，因此被投影的分布是第二个参数；且
* $p$ 在 $\mathcal{S}$ 上的 **m-投影** 是使 $D_{KL}(p \| q)$ 最小化的 $q \in \mathcal{S}$，因此被投影的分布是第一个参数。

两种"平坦"的分布集合起到直线和平面的作用：

* **线性族**，例如给某个统计量规定均值的分布集合；线性族包含其任意两个分布的每个混合 $(1 - a) p_0 + a p_1$，对于使该混合为概率分布的每个实数 $a$；且
* **指数族**，在 {doc}`exponential_families` 中描述；指数族包含其任意两个模型的每个归一化几何混合，对于使该几何混合可以归一化的每个实数 $a$。

线性族上的 e-投影和指数族上的 m-投影都是唯一的，并且每个都满足毕达哥拉斯定理。

这两种投影具有简单的形式：

* $q$ 在由矩条件定义的线性族上的 e-投影是 $q$ 的一个**指数倾斜**，即与 $q(x) e^{\theta \cdot t(x)}$ 成比例的分布，其中向量 $\theta$ 满足矩条件；且
* $p$ 在指数族上的 m-投影**匹配矩**：它是该族中使充分统计量的均值与 $p$ 下的均值相同的模型。

这两个事实组织了经济学家使用的几个概念：

* 正确设定与误设定下的最大似然估计（m-投影）；
* 衡量随机变量间依赖关系的互信息（一个 m-投影）；
* 最大熵、萨诺夫定理与大偏差（e-投影）；
* 鲁棒控制中的最坏情形模型（e-投影）；
* 用于更新投入产出表的 RAS 方法，以及用于熵正则化最优传输的辛克霍恩算法（重复的 e-投影）；以及
* 支配基于似然比检验错误率的切尔诺夫信息（同时对两个分布的 e-投影）。

鲁棒控制的最坏情形模型以及 RAS 和辛克霍恩问题的解，都是达到 {doc}`exponential_families` 的 logit 公式 {eq}`ef_logit_base` 的那种指数倾斜。

熵正则化传输问题的乘子收敛于 {doc}`opt_transport` 中线性规划的影子价格，其熵项为起点和终点之间的互信息计费。

本讲建立在 {doc}`exponential_families` 和 {doc}`divergence_measures` 的基础之上。

{cite:t}`Csiszar1975` 发展了 e-投影的理论，他称之为 I-投影。

{cite:t}`CsiszarShields2004` 综述了该理论及其统计应用。

{cite:t}`Nielsen2018` 是关于信息投影的简短介绍，{cite:t}`amari_nagaoka2000` 将其作为信息几何的一部分来处理。

我们使用以下导入项。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.optimize import brentq, linprog, minimize, minimize_scalar
from scipy.special import logsumexp, betaln, digamma
from scipy.stats import norm, poisson, chi2
import warnings
```

我们用 $D(p \| q)$ 表示 KL 散度 $D_{KL}(p \| q)$，并且和 {doc}`exponential_families` 中一样，读作"$p$ 相对于 $q$ 的散度"。

我们用 $q_\theta$ 表示指数族中的模型，因为它们通常出现在 $D$ 的第二个参数中。

我们的大多数例子使用有限集合上的分布。

下面的函数计算 KL 散度，构造使每个结果 $x$ 的概率按 $e^{\theta \cdot t(x)}$ 的比例提高的指数倾斜，并找到使标量统计量具有规定均值的倾斜。

这些函数推广了 {doc}`exponential_families` 中同名的函数：`tilt` 还接受向量值的统计量，`match_mean` 接受其求根器的一个区间。

```{code-cell} ipython3
def kl(p, q):
    """KL divergence of distributions (or arrays) p and q of equal shape."""
    p, q = np.ravel(p), np.ravel(q)
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("probabilities must be nonnegative")
    mask = p > 0                       # use the convention 0 log 0 = 0
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))


def tilt(q, t, θ):
    """The distribution proportional to q(x) exp(θ · t(x)).

    t is either a vector of values t(x) or an array whose rows are t(x).
    """
    T = np.reshape(t, (len(q), -1))
    log_w = np.log(q) + T @ np.atleast_1d(θ)
    return np.exp(log_w - logsumexp(log_w))


def match_mean(q, t, c, bracket=(-50, 50)):
    """Find θ such that the tilt of q has E[t(X)] = c, for scalar t."""
    θ = brentq(lambda θ: tilt(q, t, θ) @ t - c, *bracket)
    return θ, tilt(q, t, θ)


rng = np.random.default_rng(1234)
```

## 一个三点恒等式

设 $p$、$q$ 和 $r$ 是有限集合上的三个概率分布，其中 $q$ 和 $r$ 对每个结果都赋予正概率。

展开 KL 散度的定义可得恒等式

$$
D(p \| r) = D(p \| q) + D(q \| r) + \sum_x \left( p(x) - q(x) \right) \left( \log q(x) - \log r(x) \right) .
$$ (ip_three_point)

其欧几里得类比为

$$
\lVert p - r \rVert^2 = \lVert p - q \rVert^2 + \lVert q - r \rVert^2 + 2 (p - q) \cdot (q - r) .
$$

欧几里得交叉项是两个位移的内积，当从 $q$ 到 $p$ 的线段与从 $q$ 到 $r$ 的线段垂直时，它为零。

在 {eq}`ip_three_point` 中，交叉项是用不同坐标度量的两个位移的内积：$p - q$ 是概率中的位移，而 $\log q - \log r$ 是对数概率中的位移。

用 {doc}`exponential_families` 的语言来说，有限集合 $\{x_0, x_1, \ldots\}$ 上具有全支持的分布构成一个指数族，其期望参数是概率 $p(x)$，自然参数是对数比值 $\log(p(x)/p(x_0))$（对 $x \neq x_0$）。

概率是期望参数；对数概率在归一化的意义上是自然参数。

当交叉项为零时，KL 散度满足**毕达哥拉斯定理**，

$$
D(p \| r) = D(p \| q) + D(q \| r) .
$$

我们用随机抽取的分布来检验 {eq}`ip_three_point`。

```{code-cell} ipython3
p, q, r = rng.dirichlet(np.ones(5), size=3)
lhs = kl(p, r)
rhs = kl(p, q) + kl(q, r) + (p - q) @ (np.log(q) - np.log(r))
print(f"D(p || r) = {lhs:.10f}")
print(f"right side = {rhs:.10f}")
```

本讲的其余部分讨论交叉项为零的那些分布集合。

我们针对有限集合上的分布陈述并证明以下定理。

恒等式 {eq}`ip_three_point`，以及我们由此导出的一切，对密度也同样成立，只需将求和换成积分，只要这些散度是有限的即可。

## 两种直线

从分布 $p_0$ 到分布 $p_1$ 有两条自然的路径。

**混合路径**沿概率中的直线移动：

$$
p_a = (1 - a) \, p_0 + a \, p_1 .
$$

**指数路径**沿对数概率中的直线移动，然后归一化：

$$
\log p_a = (1 - a) \log p_0 + a \log p_1 - F(a),
$$

其中 $F(a) = \log \sum_x p_0(x)^{1 - a} p_1(x)^a$。

$a$ 在 $[0, 1]$ 中取值时描绘出从 $p_0$ 到 $p_1$ 的路径；其他的 $a$ 值将路径延伸到其端点之外——对指数路径而言适用于每个实数 $a$，对混合路径而言只要 $p_a$ 保持非负即可。

指数路径是一个带有充分统计量 $\log(p_1 / p_0)$ 和自然参数 $a$ 的单参数指数族。

**测地线**是几何学中直线的类比。

信息几何学家称这些路径为 **m-测地线**（代表混合）和 **e-测地线**（代表指数）。

在 {eq}`ip_three_point` 之后描述的坐标中，m-测地线是期望参数中的直线，e-测地线是自然参数中的直线。

一个分布集合是 **m-平坦的**，如果只要它包含 $p_0$ 和 $p_1$，它就包含混合路径上的 $p_a$（对于使 $p_a$ 成为概率分布的每个实数 $a$，不仅仅是 $a \in [0, 1]$）；它是 **e-平坦的**，如果对指数路径同样成立。

一个仅包含 $a \in [0, 1]$ 的混合线段、但不一定包含其分布所在整条直线的集合，只是通常意义上的凸集。

闭凸集上的 e-投影仍然是唯一的，但下面的毕达哥拉斯恒等式 {eq}`ip_pythagoras_e` 弱化为不等式 $D(p \| q) \geq D(p \| p^*) + D(p^* \| q)$ {cite}`Csiszar1975`。

有两类集合是主要的例子。

* **线性族** $\mathcal{L} = \{ p : E_p[t(X)] = c \}$，即给统计量 $t$ 规定均值的分布集合，是 m-平坦的，因为如果 $p_0$ 和 $p_1$ 都满足 $E[t(X)] = c$，那么对每个实数 $a$，$(1 - a) p_0 + a p_1$ 也满足。
* **指数族** $\mathcal{E} = \{ q_\theta : q_\theta(x) \propto h(x) \exp(\theta \cdot t(x)) \}$ 是 e-平坦的，因为 $q_{\theta_0}$ 和 $q_{\theta_1}$ 的归一化几何混合的对数是 $\log h + ((1 - a) \theta_0 + a \theta_1) \cdot t$ 加上一个常数，对于使归一化几何混合存在的每个实数 $a$ 都成立。

线性族在期望参数（即概率）中是一条直线或平面。

当 $h$ 处处为正时，指数族在自然参数中是一条直线或平面，因为 $\log(q_\theta(x) / q_\theta(x_0)) = \log(h(x)/h(x_0)) + \theta \cdot (t(x) - t(x_0))$ 是 $\theta$ 的仿射函数。

三个结果上的分布生活在一个三角形中，即概率单纯形，我们可以在其中画出这两种集合。

下面的函数将三个结果上的分布映射到一个等边三角形中的一点，三角形的角分别代表这三个结果。

每个角是将概率 1 赋给某个结果的分布，中心是均匀分布，点 $p$ 赋予结果 $x$ 的概率与 $p$ 到结果 $x$ 所对边的距离成比例。

```{code-cell} ipython3
corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def to_triangle(p):
    """Map distributions on three outcomes (rows of p) to the plane."""
    return np.atleast_2d(p) @ corners


def draw_simplex(ax, labels=("$x = 0$", "$x = 1$", "$x = 2$")):
    ax.plot(*np.vstack([corners, corners[0]]).T, color="0.6", lw=1)
    offsets = [(-0.07, -0.05), (0.02, -0.05), (-0.03, 0.03)]
    for corner, label, (dx, dy) in zip(corners, labels, offsets):
        ax.text(corner[0] + dx, corner[1] + dy, label)
    ax.set_aspect("equal")
    ax.axis("off")


def mixture_path(p0, p1, a):
    return (1 - a)[:, None] * p0 + a[:, None] * p1


def exponential_path(p0, p1, a):
    log_w = (1 - a)[:, None] * np.log(p0) + a[:, None] * np.log(p1)
    return np.exp(log_w - logsumexp(log_w, axis=1, keepdims=True))


def fisher_rao_path(p0, p1, a):
    """Shortest path for the Fisher–Rao distance: a great circle in √p."""
    φ = np.arccos(np.sum(np.sqrt(p0 * p1)))
    z = (np.sin((1 - a)[:, None] * φ) * np.sqrt(p0)
         + np.sin(a[:, None] * φ) * np.sqrt(p1)) / np.sin(φ)
    return z**2
```

该图绘制了两个分布之间的两条路径，以及我们下面描述的第三条路径。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Mixture, exponential, and Fisher–Rao paths
    name: fig-ip-paths
---
p0 = np.array([0.80, 0.15, 0.05])
p1 = np.array([0.05, 0.15, 0.80])
a = np.linspace(0, 1, 200)

fig, ax = plt.subplots(figsize=(6, 5.5))
draw_simplex(ax)
ax.plot(*to_triangle(mixture_path(p0, p1, a)).T, lw=2, label="mixture path")
ax.plot(*to_triangle(exponential_path(p0, p1, a)).T, lw=2,
        label="exponential path")
ax.plot(*to_triangle(fisher_rao_path(p0, p1, a)).T, lw=2, ls="--",
        label="Fisher–Rao path")
ax.plot(*to_triangle(np.vstack([p0, p1])).T, "ko")
ax.text(*to_triangle(p0)[0] + [0.02, 0.0], "$p_0$")
ax.text(*to_triangle(p1)[0] + [0.02, 0.0], "$p_1$")
ax.legend(loc="upper right")
plt.show()
```

我们在概率坐标中绘制单纯形，所以混合路径是直的。

指数路径朝中间那个结果弯曲。

只要两个概率中有一个很小，两个概率的几何平均就会很小，这就惩罚了结果 $0$ 和 $2$，它们各自在两个分布之一下都是不太可能的。

第三条路径是 {doc}`exponential_families` 中费舍-拉奥距离的最短路径。

映射 $p \mapsto 2 \sqrt{p}$ 将单纯形映射到半径为 $2$ 的球面的一部分，并且，如 {eq}`ef_fisher_rao_all` 所述，最短路径是一段大圆弧，长度为 $2 \arccos \sum_x \sqrt{p_0(x) p_1(x)}$。

函数 `fisher_length` 用费舍信息度量来度量每条路径的长度，在该度量下，从 $p$ 出发的小步 $dp$ 的平方长度是 $\sum_x dp(x)^2 / p(x)$。

```{code-cell} ipython3
def fisher_length(path):
    """Fisher–Rao length of a path whose rows are distributions."""
    dp = np.diff(path, axis=0)
    mid = (path[1:] + path[:-1]) / 2
    return np.sum(np.sqrt(np.sum(dp**2 / mid, axis=1)))


a_fine = np.linspace(0, 1, 2001)
for name, path in (("mixture", mixture_path), ("exponential", exponential_path),
                   ("Fisher–Rao", fisher_rao_path)):
    points = path(p0, p1, a_fine)
    print(f"{name:12} path: length {fisher_length(points):.4f}, "
          f"midpoint {np.round(points[1000], 3)}")
print(f"2 arccos of the Bhattacharyya coefficient: "
      f"{2 * np.arccos(np.sum(np.sqrt(p0 * p1))):.4f}")
```

混合路径和指数路径在各自的坐标系中都是直线，但没有一个是费舍-拉奥距离的最短路径。

费舍-拉奥路径的中点将概率 $0.194$ 赋予中间结果，介于混合路径的 $0.15$ 和指数路径的 $0.273$ 之间。

## 两种投影与两个毕达哥拉斯定理

### 线性族上的 e-投影

设 $q$ 是具有全支持的分布，设 $\mathcal{L} = \{ p : E_p[t(X)] = c \}$ 是一个包含具有全支持分布的线性族。

这恰好在 $c$ 位于点 $t(x)$ 凸包的**相对内部**时成立，即在包含它的最小仿射子空间中作为子集的内部。

同样的条件保证了下面定理中的倾斜存在。

```{prf:theorem} e-投影
:label: ip_thm_e_projection

使 $D(p \| q)$ 在 $p \in \mathcal{L}$ 上最小化的分布 $p^* \in \mathcal{L}$ 是指数倾斜

$$
p^*(x) = q(x) \exp\left( \theta \cdot t(x) - F(\theta) \right),
\qquad
F(\theta) = \log \sum_x q(x) \exp(\theta \cdot t(x)) ,
$$

其中选择 $\theta$ 使得 $E_{p^*}[t(X)] = c$。

此外，对每个 $p \in \mathcal{L}$，

$$
D(p \| q) = D(p \| p^*) + D(p^* \| q) .
$$ (ip_pythagoras_e)
```

```{prf:proof}
将 {eq}`ip_three_point` 中的 $(p, q, r)$ 替换为 $(p, p^*, q)$。

交叉项为

$$
\sum_x \left( p(x) - p^*(x) \right) \left( \theta \cdot t(x) - F(\theta) \right) = \theta \cdot (c - c) - F(\theta) (1 - 1) = 0 ,
$$

这就证明了 {eq}`ip_pythagoras_e`。

由于除非 $p = p^*$ 否则 $D(p \| p^*) > 0$，所以倾斜 $p^*$ 是唯一的最小化点。
```

当 $\mathcal{L}$ 中的每个分布都在某些结果上赋予零概率时，比如一个均值为 $6$ 的骰子，e-投影仍然存在且唯一。

它位于倾斜族之外，是 $\theta$ 发散的倾斜序列的极限。

$q$ 的 e-投影位于由 $q$ 和统计量 $t$ 生成的指数族上，位于该族与 $\mathcal{L}$ 相交的点处。

在证明中，交叉项将沿 $\mathcal{L}$ 方向、在概率中的位移 $p - p^*$，与沿从 $q$ 到 $p^*$ 的 e-测地线、在对数概率中的位移 $\log p^* - \log q$ 配对。

这种配对恰好是由 $p^*$ 处的费舍信息定义的内积。

对于在 $p^*$ 处以概率表示的切向量 $u$ 和 $v$，该内积为 $\sum_x u(x) v(x) / p^*(x)$。

取 $u = p - p^*$，即 $\mathcal{L}$ 朝向 $p$ 的方向，取 $v$ 为 e-测地线 $p_s \propto q^{1 - s} (p^*)^s$ 在 $p^*$ 处的切向量。

那么 $v(x)/p^*(x) = \log p^*(x) - \log q(x) - D(p^* \| q)$，常数 $D(p^* \| q)$ 从内积中消去，因为 $\sum_x u(x) = 0$。

交叉项消失正是从 $q$ 出发的 e-测地线与 $\mathcal{L}$ 成直角相交的精确意义。

我们称 $p^*$ 为 e-投影，因为 $q$ 沿着一条 e-测地线到达 $\mathcal{L}$。

当 $q$ 是 $m$ 个结果上的均匀分布时，$D(p \| q) = \log m - H(p)$。

此时均匀分布的 e-投影就是 {doc}`exponential_families` 中的最大熵分布，{eq}`ip_pythagoras_e` 就变成了那里证明的熵缺口公式。

对一般的 $q$，e-投影使相对于 $q$ 的熵最大化：它使 $D(p \| q)$ 最小化，即 $p$ 相对于 $q$ 的**相对熵**。

### 指数族上的 m-投影

现在设 $\mathcal{E} = \{ q_\theta \}$ 是具有充分统计量 $t$ 和基测度 $h$ 的指数族，设 $p$ 是在 $h$ 为零处也为零的任意分布。

若无此条件，对每个 $\theta$，$D(p \| q_\theta)$ 都将是无穷大。

```{prf:theorem} m-投影
:label: ip_thm_m_projection

如果 $q_{\theta^*} \in \mathcal{E}$ 使充分统计量的均值匹配，

$$
E_{q_{\theta^*}}[t(X)] = E_p[t(X)] ,
$$

那么 $q_{\theta^*}$ 是 $D(p \| q_\theta)$ 关于 $\theta$ 的唯一最小化点，并且对每个 $\theta$，

$$
D(p \| q_\theta) = D(p \| q_{\theta^*}) + D(q_{\theta^*} \| q_\theta) .
$$ (ip_pythagoras_m)
```

```{prf:proof}
将 {eq}`ip_three_point` 中的 $(p, q, r)$ 替换为 $(p, q_{\theta^*}, q_\theta)$。

因为 $\log q_{\theta^*}(x) - \log q_\theta(x) = (\theta^* - \theta) \cdot t(x) - F(\theta^*) + F(\theta)$，所以交叉项为

$$
(\theta^* - \theta) \cdot \left( E_p[t(X)] - E_{q_{\theta^*}}[t(X)] \right) = 0 ,
$$

这就证明了 {eq}`ip_pythagoras_m`。

由于除非 $\theta = \theta^*$ 否则 $D(q_{\theta^*} \| q_\theta) > 0$，所以 $q_{\theta^*}$ 是唯一的最小化点。
```

反过来，每个最小化点都匹配矩。

写出定义可知 $D(p \| q_\theta) = F(\theta) - \theta \cdot E_p[t(X)]$ 加上不依赖于 $\theta$ 的项，因此最小值的一阶条件是 $\nabla F(\theta) = E_p[t(X)]$。

当且仅当 $E_p[t(X)]$ 位于 $\nabla F$ 的值域中时，m-投影才存在。

例如，一个将全部概率赋予 $1$ 的分布在伯努利族上的 m-投影并不存在。

出于同样的原因，没有失败观测的伯努利样本不存在自然参数的最大似然估计。

$p$ 的 m-投影位于与 $p$ 共享 $t$ 均值的分布所构成的线性族上，位于该线性族与 $\mathcal{E}$ 相交的点处。

这里角色互换了：交叉项将沿从 $p$ 到 $q_{\theta^*}$ 的 m-测地线（它停留在该线性族内）在概率中的位移，与沿 $\mathcal{E}$ 的、在自然参数中的位移配对。

从 $p$ 出发的 m-测地线与 $\mathcal{E}$ 成直角相交。

我们称 $q_{\theta^*}$ 为 m-投影，因为 $p$ 沿一条 m-测地线到达 $\mathcal{E}$。

在这两个定理中，投影都是直角处的顶点，是出现在等式右边两项中的那个点。

```{note}
不同文献中的约定有所不同。

要检查一个来源最小化的是 KL 散度的哪个参数，以及它将哪个正交条件附加到哪个毕达哥拉斯恒等式上。

设 $p$、$q$ 和 $r$ 是指数族中的模型，具有对数配分函数 $F$ 和布雷格曼散度 $B_F$，如 {doc}`exponential_families` 中所述，自然参数为 $\theta_p$、$\theta_q$、$\theta_r$，期望参数为 $\eta_p$、$\eta_q$、$\eta_r$。

那么

$$
B_F(\theta_p, \theta_r) = B_F(\theta_p, \theta_q) + B_F(\theta_q, \theta_r)
\iff (\theta_p - \theta_q) \cdot (\eta_q - \eta_r) = 0
$$

以及

$$
D(p \| r) = D(p \| q) + D(q \| r)
\iff (\eta_p - \eta_q) \cdot (\theta_q - \theta_r) = 0 .
$$

这两个恒等式是同一个命题，只是把 $p$ 和 $r$ 互换了：由 {doc}`exponential_families` 中的 {eq}`ef_kl_bregman`，第一个式子说的是 $D(r \| p) = D(r \| q) + D(q \| p)$。

以相同的字母顺序写在两种记号中，会附加不同的正交条件。

{cite:t}`Nielsen2018`（正文第 322–323 页以及图 2 所示公式中）和 {cite:t}`Nielsen2020`（图 6 的面板标签中）将每个恒等式与另一个的条件配对；他们对 e-投影和 m-投影的定义，以及 {cite:t}`Nielsen2020` 的定理 6，都是正确的。
```

让我们对三个结果上的分布、取 $t(x) = x$ 计算这两种投影。

对于 e-投影，我们取 $q = (0.6, 0.3, 0.1)$ 以及均值为 $1.2$ 的分布线性族。

对于 m-投影，我们取 $p = (0.5, 0.1, 0.4)$ 以及由 $h = (0.2, 0.5, 0.3)$ 和 $t$ 生成的指数族。

```{code-cell} ipython3
outcomes = np.arange(3.0)

# e-projection of q onto {p : E_p[X] = 1.2}
q_e = np.array([0.6, 0.3, 0.1])
θ_e, p_star = match_mean(q_e, outcomes, 1.2)

# distributions in the linear family: p_star plus multiples of (1, -2, 1),
# small enough to keep every probability positive
s_lo, s_hi = -min(p_star[0], p_star[2]), p_star[1] / 2
print("e-projection: D(p || q) and D(p || p*) + D(p* || q)")
for s in np.linspace(0.9 * s_lo, 0.9 * s_hi, 4):
    p = p_star + s * np.array([1.0, -2.0, 1.0])
    print(f"  {kl(p, q_e):.8f}   {kl(p, p_star) + kl(p_star, q_e):.8f}")

# m-projection of p onto the exponential family generated by h
h = np.array([0.2, 0.5, 0.3])
p_m = np.array([0.5, 0.1, 0.4])
θ_m, q_star = match_mean(h, outcomes, p_m @ outcomes)
print("\nm-projection: D(p || q_θ) and D(p || q*) + D(q* || q_θ)")
for θ in (-1.0, 0.0, 0.5, 2.0):
    q_θ = tilt(h, outcomes, θ)
    print(f"  {kl(p_m, q_θ):.8f}   {kl(p_m, q_star) + kl(q_star, q_θ):.8f}")
```

该图展示了这两种投影。

在左侧面板中，直线是线性族，经过 $q$ 的曲线是由 $q$ 生成的指数族；e-投影 $p^*$ 是它们相交的位置。

细曲线是 $D(p \| q)$ 作为 $p$ 的函数的等高线；线性族与经过 $p^*$ 的等高线相切。

在右侧面板中，曲线是由 $h$ 生成的指数族，经过 $p$ 的直线是与 $p$ 共享均值的分布线性族；m-投影 $q^*$ 是它们相交的位置。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The e-projection and the m-projection
    name: fig-ip-projections
---
θ_grid = np.linspace(-6, 6, 400)


def family_curve(base, t, θ_grid):
    """Models in the exponential family generated by base and t."""
    return np.vstack([tilt(base, t, θ) for θ in θ_grid])


def linear_family(c, n=400):
    """Distributions on {0, 1, 2} with mean c."""
    lo, hi = max(0, c - 1), min(1, c / 2)   # range of p(2)
    p2 = np.linspace(lo, hi, n)
    p1 = c - 2 * p2
    return np.column_stack([1 - p1 - p2, p1, p2])


fig, axes = plt.subplots(1, 2, figsize=(11, 5))

ax = axes[0]
draw_simplex(ax)
# a barycentric grid of distributions with full support
k = 300
i, j = np.meshgrid(np.arange(1, k), np.arange(1, k))
inside = i + j < k
grid = np.column_stack([i[inside], j[inside], k - i[inside] - j[inside]]) / k
xy = to_triangle(grid)
ax.tricontour(xy[:, 0], xy[:, 1],
              np.sum(grid * np.log(grid / q_e), axis=1),
              levels=kl(p_star, q_e) * np.array([0.25, 0.5, 1.0, 1.5, 2.0]),
              colors="0.75", linewidths=0.8)
ax.plot(*to_triangle(linear_family(1.2)).T, lw=2,
        label=r"linear family $E[X] = 1.2$")
ax.plot(*to_triangle(family_curve(q_e, outcomes, θ_grid)).T, lw=2,
        label="exponential family through $q$")
for point, name in ((q_e, "$q$"), (p_star, "$p^*$")):
    ax.plot(*to_triangle(point)[0], "ko")
    ax.text(*to_triangle(point)[0] + [0.02, 0.01], name)
ax.set_title("e-projection", pad=18)
ax.legend(loc="upper left", fontsize=9, frameon=False)

ax = axes[1]
draw_simplex(ax)
ax.plot(*to_triangle(family_curve(h, outcomes, θ_grid)).T, lw=2, color="C1",
        label="exponential family through $h$")
ax.plot(*to_triangle(linear_family(p_m @ outcomes)).T, lw=2, color="C0",
        label=rf"linear family $E[X] = {p_m @ outcomes:.1f}$")
for point, name in ((p_m, "$p$"), (q_star, "$q^*$"), (h, "$h$")):
    ax.plot(*to_triangle(point)[0], "ko")
    ax.text(*to_triangle(point)[0] + [0.02, 0.01], name)
ax.set_title("m-projection", pad=18)
ax.legend(loc="upper left", fontsize=9, frameon=False)
plt.tight_layout()
plt.show()
```

## 最大似然是一种 m-投影

### 正确设定

设 $x_1, \ldots, x_n$ 是独立同分布的抽样，假设我们通过最大似然拟合一个指数族 $\{ q_\theta \}$。

{doc}`exponential_families` 表明最大似然估计量 $\hat \theta$ 匹配充分统计量的样本均值。

当结果是离散的，设 $\hat p$ 是样本的经验分布。

那么平均对数似然为 $\sum_x \hat p(x) \log q_\theta(x) = -H(\hat p) - D(\hat p \| q_\theta)$。

因此，最大化似然就是最小化 $D(\hat p \| q_\theta)$，因为 $H(\hat p)$ 不依赖于 $\theta$。

由 {prf:ref}`ip_thm_m_projection`，*最大似然估计是经验分布在模型上的 m-投影*。

对 $\hat p$ 扮演 $p$ 的角色应用毕达哥拉斯定理 {eq}`ip_pythagoras_m`，得到 $D(\hat p \| q_\theta) - D(\hat p \| q_{\hat \theta}) = D(q_{\hat\theta} \| q_\theta)$，因此对每个 $\theta$，

$$
\frac{1}{n} \left[ \ell_n(\hat \theta) - \ell_n(\theta) \right] = D(q_{\hat\theta} \| q_\theta) ,
$$ (ip_lr_kl)

其中 $\ell_n$ 是对数似然。

恒等式 {eq}`ip_lr_kl` 对连续结果同样成立：由 {doc}`exponential_families` 的公式，左边等于 $(\hat\theta - \theta) \cdot \bar t - F(\hat\theta) + F(\theta)$，由于 $\bar t = \nabla F(\hat \theta)$，这就是布雷格曼散度 $B_F(\theta, \hat\theta) = D(q_{\hat\theta} \| q_\theta)$。

对一个指数族而言，只要最大似然估计存在，*似然比统计量 $2[\ell_n(\hat\theta) - \ell_n(\theta_0)]$ 就精确地等于 $2 n D(q_{\hat\theta} \| q_{\theta_0})$*。

由威尔克斯定理，当 $\theta_0$ 是真实参数时，该统计量近似服从自由度等于参数个数的 $\chi^2$ 分布。

我们用泊松数据来检验这一点，对此 $\hat \lambda = \bar x$，$D(q_{\hat\lambda} \| q_{\lambda_0}) = \hat\lambda \log(\hat\lambda/\lambda_0) - \hat\lambda + \lambda_0$。

```{code-cell} ipython3
λ0, n, R = 3.0, 50, 20_000
x = rng.poisson(λ0, size=(R, n))
λ_hat = x.mean(axis=1)

lr = 2 * (poisson.logpmf(x, λ_hat[:, None]).sum(axis=1)
          - poisson.logpmf(x, λ0).sum(axis=1))
two_n_kl = 2 * n * (λ_hat * np.log(λ_hat / λ0) - λ_hat + λ0)
print(f"max |LR - 2n KL| = {np.max(np.abs(lr - two_n_kl)):.2e}")
print(f"P(LR > 3.84) = {np.mean(lr > chi2.ppf(0.95, 1)):.4f}  (χ²_1: 0.05)")
```

{doc}`likelihood_ratio_process` 这一讲比较了两个固定的模型；由 {eq}`ip_lr_kl`，在一个指数族内，拟合最优的模型与任何其他模型之间的 KL 散度支配着它们之间的似然比。

### 误设定

现在假设数据来自模型之外的分布 $p_0$。

如 {doc}`divergence_measures` 所解释的，在正则性条件下，最大似然估计量此时收敛于使 $D(p_0 \| q_\theta)$ 最小化的**伪真实**参数 $\theta^*$ {cite}`White1982`。

{prf:ref}`ip_thm_m_projection` 揭示了它的身份：对一个指数族而言，伪真实参数匹配充分统计量的总体均值。

例如，当我们用正态分布去拟合来自正态分布混合的数据时，伪真实的正态分布具有该混合分布的均值和方差。

让我们通过数值积分来验证这一点，以及毕达哥拉斯定理 {eq}`ip_pythagoras_m`。

```{code-cell} ipython3
w, (μa, σa), (μb, σb) = 0.3, (-2.0, 0.7), (1.0, 1.0)


def log_mixture_pdf(x):
    return np.logaddexp(np.log(w) + norm.logpdf(x, μa, σa),
                        np.log(1 - w) + norm.logpdf(x, μb, σb))


def mixture_pdf(x):
    return np.exp(log_mixture_pdf(x))


def kl_mixture_normal(μ, σ):
    def integrand(x):
        log_p = log_mixture_pdf(x)
        return np.exp(log_p) * (log_p - norm.logpdf(x, μ, σ))
    return integrate.quad(integrand, -np.inf, np.inf, limit=200)[0]


def kl_normal(μ1, σ1, μ2, σ2):
    return np.log(σ2 / σ1) + (σ1**2 + (μ1 - μ2)**2) / (2 * σ2**2) - 0.5


μ_star = w * μa + (1 - w) * μb
σ_star = np.sqrt(w * (σa**2 + μa**2) + (1 - w) * (σb**2 + μb**2) - μ_star**2)
print(f"moment-matched normal: μ* = {μ_star:.4f}, σ* = {σ_star:.4f}")

print("\n   μ     σ    D(p0 || N)   D(p0 || N*) + D(N* || N)")
for μ, σ in ((0.0, 1.5), (μ_star, 1.0), (1.0, 2.0), (μ_star, σ_star)):
    lhs = kl_mixture_normal(μ, σ)
    rhs = kl_mixture_normal(μ_star, σ_star) + kl_normal(μ_star, σ_star, μ, σ)
    print(f"{μ:6.2f} {σ:5.2f} {lhs:12.6f} {rhs:16.6f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Moment-matched normal for a bimodal mixture
    name: fig-ip-mixture
---
x_vals = np.linspace(-5, 5, 400)
fig, ax = plt.subplots()
ax.plot(x_vals, mixture_pdf(x_vals), lw=2, label="mixture $p_0$")
ax.plot(x_vals, norm.pdf(x_vals, μ_star, σ_star), lw=2, ls="--",
        label=rf"m-projection $N(\mu^*, \sigma^{{*2}})$")
ax.set_xlabel("$x$")
ax.legend()
plt.show()
```

匹配矩的正态分布，在 $D(p_0 \| q)$ 的意义下，是最佳的正态近似，即便它在两个峰之间（混合分布在那里概率很小）赋予了相当大的概率。

{doc}`mix_model` 这一讲研究了使用错误模型的贝叶斯学习者的行为方式。

{doc}`加朗和陶臣的有效矩方法 <gallant_tauchen>` 利用辅助模型的期望得分在伪真实值处消失这一事实构建估计量。

## 独立性与互信息

设 $p(x, y)$ 是两个取有限多个值的随机变量的联合分布，边缘分布为 $p_X$ 和 $p_Y$。

$X$ 和 $Y$ 独立的联合分布集合，

$$
\mathcal{E}_{\text{ind}} = \{ q_1(x) q_2(y) \} ,
$$

是一个指数族：它的充分统计量分别是 $x$ 和 $y$ 各自取值的指示变量，这些统计量的均值是这两个边缘分布。

由 {prf:ref}`ip_thm_m_projection`，$p$ 在 $\mathcal{E}_{\text{ind}}$ 上的 m-投影是边缘分布的乘积 $p_X p_Y$。

所最小化的散度是**互信息**

$$
I(X; Y) = D(p \| p_X p_Y) = \min_{q_1, q_2} D(p \| q_1 q_2) ,
$$

即 $p$ 相对于最接近的、使 $X$ 和 $Y$ 独立的联合分布的 KL 散度。

对任意边缘分布 $q_1$ 和 $q_2$，毕达哥拉斯定理 {eq}`ip_pythagoras_m` 给出

$$
D(p \| q_1 q_2) = D(p \| p_X p_Y) + D(p_X p_Y \| q_1 q_2) ,
$$

因为乘积的对数是求和，最后一项分解为 $D(p_X \| q_1) + D(p_Y \| q_2)$。

于是

$$
D(p \| q_1 q_2) = I(X; Y) + D(p_X \| q_1) + D(p_Y \| q_2) ,
$$

这将 $p$ 相对于独立模型的散度分解为依赖性造成的一部分和边缘分布造成的部分。

```{code-cell} ipython3
p_xy = np.array([[0.20, 0.05, 0.05],
                 [0.05, 0.25, 0.05],
                 [0.02, 0.08, 0.25]])
p_x, p_y = p_xy.sum(axis=1), p_xy.sum(axis=0)
mutual_info = kl(p_xy, np.outer(p_x, p_y))
print(f"I(X; Y) = {mutual_info:.6f}")

for _ in range(3):
    q1, q2 = rng.dirichlet(np.ones(3), size=2)
    lhs = kl(p_xy, np.outer(q1, q2))
    rhs = mutual_info + kl(p_x, q1) + kl(p_y, q2)
    print(f"D(p || q1 q2) = {lhs:.6f},  decomposition = {rhs:.6f}")
```

互信息是西姆斯发起的理性无知理论中衡量信息流的度量 {cite:t}`Sims2003`。

{ref}`ip_ex_interactions` 将这一分解扩展到三个随机变量。

## 最大熵与大偏差

均值为 $4.5$ 的骰子的最大熵分布 $p^*$，是均匀分布 $q$ 在线性族 $\{ p : E_p[X] = 4.5 \}$ 上的 e-投影。

我们重新计算它，因为下面要用到。

```{code-cell} ipython3
faces = np.arange(1.0, 7.0)
q_die = np.full(6, 1 / 6)
θ_die, p_die = match_mean(q_die, faces, 4.5)
print("e-projection of the uniform distribution:", np.round(p_die, 4))
print(f"D(p* || q) = {kl(p_die, q_die):.4f}")
```

大偏差理论解释了为什么 e-投影能回答杰恩斯的问题。

**萨诺夫定理**关注来自 $q$ 的 $n$ 个独立同分布抽样的经验分布 $\hat p_n$。

它指出，对满足温和正则性条件（例如 $\mathcal{S}$ 是其内部的闭包）的分布集合 $\mathcal{S}$，

$$
\lim_{n \to \infty} -\frac{1}{n} \log P\left( \hat p_n \in \mathcal{S} \right) = \min_{p \in \mathcal{S}} D(p \| q) = D(p_{\mathcal{S}} \| q) ,
$$

其中 $p_{\mathcal{S}}$ 是 $q$ 在 $\mathcal{S}$ 上的 e-投影。

经验分布落入 $\mathcal{S}$ 的概率以速率 $D(p_{\mathcal{S}} \| q)$ 指数衰减。

当我们掷一个公平的骰子 $n$ 次时，平均值至少为 $4.5$ 的事件就是 $\hat p_n$ 落在半空间 $\mathcal{S} = \{ p : E_p[X] \geq 4.5 \}$ 中的事件。

因为 $q$ 的均值是 $3.5$，所以 $q$ 在该半空间上的 e-投影位于其边界上，即线性族 $\{ p : E_p[X] = 4.5 \}$ 上。

沿从任何均值更大的 $p$ 通向 $q$ 的直线，$D(\cdot \| q)$ 下降，因为它是凸的且在 $q$ 处为零；该直线经过一个均值为 $4.5$ 的点。

因此 e-投影是 $p^*$，且

$$
\lim_{n \to \infty} -\frac{1}{n} \log P\left( \frac{1}{n} \sum_{i=1}^n X_i \geq 4.5 \right) = D(p^* \| q) .
$$

同样的计算也说明了这个稀有事件最可能发生的方式：在 $n$ 次公平掷骰可以产生平均值 $4.5$ 的所有方式中，压倒性最可能的是各个面出现的频率与 $p^*$ 相似。

**条件极限定理**使这一点精确化。

假设我们掷一个公平的骰子 $n$ 次，只得知点数的平均值恰好是 $4.5$，这要求 $n$ 为偶数。

给定这个信息，当 $n \to \infty$ 时，第一次掷骰点数的分布收敛于 e-投影 $p^*$ {cite}`VanCampenhoutCover1981,Csiszar1984`。

{cite:t}`CoverThomas2006` 的第 11 章证明了这两个定理。

我们可以精确地检验它们。

$n$ 次掷骰之和 $S_n$ 的分布是一个 $n$ 重卷积，并且

$$
P(X_1 = k \mid S_n = s) = \frac{P(X_1 = k) \, P(S_{n - 1} = s - k)}{P(S_n = s)} ,
$$

这正是 {cite:t}`VanCampenhoutCover1981` 证明所依据的公式。

```{code-cell} ipython3
def sum_distribution(pmf, n):
    """Distribution of the sum of n IID draws from pmf on {1, ..., m}.

    Entry j of the result is the probability that the sum equals j + n.
    """
    dist = np.array([1.0])
    for _ in range(n):
        dist = np.convolve(dist, pmf)
    return dist


print("    n   P(X_1 = k | average = 4.5), k = 1, ..., 6     "
      "-log P(average ≥ 4.5)/n")
n_vals = [10, 20, 40, 80, 160, 320, 640]
rates = []
for n in n_vals:
    s = int(4.5 * n)
    dist_n1 = sum_distribution(q_die, n - 1)
    dist_n = np.convolve(dist_n1, q_die)
    cond = np.array([q_die[k - 1] * dist_n1[s - k - (n - 1)]
                     for k in range(1, 7)]) / dist_n[s - n]
    rates.append(-np.log(dist_n[s - n:].sum()) / n)
    print(f"{n:5d}   {np.round(cond, 4)}   {rates[-1]:.4f}")
print(f"  p* = {np.round(p_die, 4)}   D(p* || q) = {kl(p_die, q_die):.4f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Decay rate converges to $D(p^* \| q)$
    name: fig-ip-sanov
---
fig, ax = plt.subplots()
ax.plot(n_vals, rates, "o-", label=r"$-\frac{1}{n}\log P(\bar X_n \geq 4.5)$")
ax.axhline(kl(p_die, q_die), color="k", ls="--", lw=1,
           label=r"$D(p^* \| q)$")
ax.set_xscale("log")
ax.set_xlabel("number of rolls $n$")
ax.legend()
plt.show()
```

条件分布很快收敛于 $p^*$；衰减速率收敛得更慢，因为这些概率中还含有 $n$ 的多项式因子。

{doc}`likelihood_ratio_process` 和 {doc}`观点融合讲座 <merging_of_opinions>` 中的大偏差结果建立在相同的数学基础之上。

## 鲁棒控制中的最坏情形模型

设 $\pi$ 是关于状态 $x$ 的基准概率分布，设 $u(x)$ 是决策者的效用。

一个担心 $\pi$ 设定错误的决策者可以通过在各个备选分布 $q$ 上取最坏期望效用来评估前景，并根据备选分布相对于 $\pi$ 的 KL 散度对其施加惩罚：

$$
\min_q \left\{ E_q[u(X)] + \lambda \, D(q \| \pi) \right\} ,
$$ (ip_multiplier)

其中 $\lambda > 0$ 衡量决策者对 $\pi$ 的信心。

这些是 {cite:t}`HansenSargent2001` 的乘子偏好。

为了求解 {eq}`ip_multiplier`，定义指数倾斜

$$
q^*_\lambda(x) = \frac{\pi(x) \exp(-u(x)/\lambda)}{E_\pi \exp(-u(X)/\lambda)} .
$$

因为 $\log q^*_\lambda(x) = \log \pi(x) - u(x)/\lambda - \log E_\pi \exp(-u(X)/\lambda)$，我们有

$$
\lambda \, D(q \| q^*_\lambda) = \lambda \, D(q \| \pi) + E_q[u(X)] + \lambda \log E_\pi \exp\left( -u(X)/\lambda \right) ,
$$

或者，对每个 $q$，

$$
E_q[u(X)] + \lambda \, D(q \| \pi) = \lambda \, D(q \| q^*_\lambda) - \lambda \log E_\pi \exp\left( -u(X)/\lambda \right) ,
$$

因此最坏情形分布是 $q^*_\lambda$，{eq}`ip_multiplier` 的值是 $-\lambda \log E_\pi \exp(-u(X)/\lambda)$。

每个最坏情形模型 $q^*_\lambda$ 同样是 $\pi$ 在线性族 $\{ q : E_q[u(X)] = E_{q^*_\lambda}[u(X)] \}$ 上的 e-投影：在所有能产生该期望效用的分布中，它最接近 $\pi$。

值 $-\lambda \log E_\pi \exp(-u(X)/\lambda)$ 是 {cite:t}`Whittle_1990` 和 {cite:t}`HansenSargent2008` 的风险敏感值函数。

它也是 {doc}`exponential_families` 的 logit 公式 {eq}`ef_logit_base` 的一个实例，取 $v = -u$、$\tau = \lambda$。

字母的位置互换了：这里的基准 $\pi$ 对应那里的基分布 $q$，这里所选的分布 $q$ 对应那里的向量 $\pi$。

最小化 $E_q[u] + \lambda D(q \| \pi)$ 等价于最大化 $E_q[-u] - \lambda D(q \| \pi)$，所以 {eq}`ip_multiplier` 的值是 {eq}`ef_logit_base` 左边的相反数。

最坏情形模型形成一个经过 $\pi$ 的单参数指数族，充分统计量为 $u$，自然参数为 $-1/\lambda$。

随着 $\lambda$ 下降，决策者对 $\pi$ 的信任减少，最坏情形沿该族移动，将更多概率赋予低效用状态。

下面的例子假设消费的对数效用 $u(x) = \log x$，在 $\pi$ 下消费的对数服从 $N(0, 0.2^2)$ 分布。

记 $z = \log x$；用 $\exp(-z/\lambda)$ 倾斜 $z$ 的 $N(0, 0.2^2)$ 密度得到 $N(-0.2^2/\lambda, 0.2^2)$ 密度，所以每个最坏情形仍然是对数正态的。

那么 $E_{q^*_\lambda}[u] = -0.2^2/\lambda$，$D(q^*_\lambda \| \pi) = 0.2^2/(2 \lambda^2)$。

我们在一个足够宽、能容纳我们所考虑的最坏情形的网格上离散化对数消费，并将结果与这些公式进行比较。

```{code-cell} ipython3
σ_c = 0.2
log_c = np.linspace(-2.8, 0.8, 91)
π_base = norm.pdf(log_c, 0, σ_c)
π_base /= π_base.sum()
u_c = log_c                                # u(c) = log c


def worst_case(λ):
    return tilt(π_base, u_c, -1 / λ)


def multiplier_value(λ):
    return -λ * logsumexp(-u_c / λ, b=π_base)


λ_shown = (0.2, 0.05, 0.02)
print("    λ   E_q[u]  exact   D(q || π)   exact   E_q[u] + λ D   "
      "-λ log E exp(-u/λ)")
for λ in λ_shown:
    q = worst_case(λ)
    print(f"{λ:5.2f} {q @ u_c:8.4f} {-σ_c**2 / λ:6.2f} {kl(q, π_base):10.4f} "
          f"{σ_c**2 / (2 * λ**2):7.2f} {q @ u_c + λ * kl(q, π_base):12.4f} "
          f"{multiplier_value(λ):16.4f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Worst-case distributions under multiplier preferences
    name: fig-ip-worst-case
---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(log_c, π_base, "k", lw=2, label=r"baseline $\pi$")
for λ in λ_shown:
    ax.plot(log_c, worst_case(λ), label=rf"worst case, $\lambda$ = {λ}")
ax.set_xlabel("log consumption")
ax.set_ylabel("probability")
ax.legend()

ax = axes[1]
λ_vals = np.geomspace(0.02, 2, 100)
rel_entropies = [kl(worst_case(λ), π_base) for λ in λ_vals]
utilities = [worst_case(λ) @ u_c for λ in λ_vals]
ax.plot(rel_entropies, utilities, lw=3, alpha=0.5, label="on the grid")
D_vals = np.linspace(0, max(rel_entropies), 200)
ax.plot(D_vals, -σ_c * np.sqrt(2 * D_vals), "k--", lw=1,
        label=r"exact, $-0.2\sqrt{2D}$")
ax.set_xlabel(r"$D(q^*_\lambda \| \pi)$")
ax.set_ylabel(r"$E_{q^*_\lambda}[u(X)]$")
ax.set_title("worst-case expected utility and relative entropy")
ax.legend()
plt.tight_layout()
plt.show()
```

右侧面板描绘了最坏情形期望效用与最坏情形相对熵的关系；从以上两个公式中消去 $\lambda$ 得到 $E_{q^*_\lambda}[u] = -0.2 \sqrt{2 D(q^*_\lambda \| \pi)}$。

这条曲线上的每一点也都是以下问题的解：在约束 $D(q \| \pi) \leq \kappa$ 下最小化期望效用，其中 $\kappa$ 等于该点的横坐标；{ref}`ip_ex_constraint` 要求你验证这一点。

这些就是 {doc}`advanced:five_preferences` 这一讲中研究的约束偏好，该讲用 $\theta$ 表示我们这里的 $\lambda$，用 $\eta$ 表示我们这里的 $\kappa$。

{doc}`另一讲高级内容 <advanced:risk_aversion_or_mistaken_beliefs>` 用这类最坏情形模型来探讨资产价格反映的是风险厌恶还是错误信念。

指数倾斜也出现在 {doc}`imp_sample` 中，它在那里提供了高效的重要性抽样器。

## 矩阵平衡：RAS 和辛克霍恩

### 更新投入产出表

投入产出分析师经常需要更新一张表。

{doc}`intro:input_output` 描述了这样的表。

某个基年的产业间商品流动表 $Q$ 是已知的。

对于后续的某一年，分析师只知道行总计 $r$（每个产业对其他产业的销售）和列总计 $c$（每个产业对其他产业的采购）。

在本节中，$r$ 和 $c$ 表示总计向量。

**矩阵平衡**找到一张具有给定总计、且与基表保持接近的表。

新表的一个自然估计是具有这些总计、且使 $D(P \| Q)$ 最小化的矩阵 $P^*$。

因为 $P$ 和 $Q$ 的总和不必相同，我们对非负数组使用**广义 KL 散度**，

$$
D(P \| Q) = \sum_{i, j} \left[ P_{ij} \log \frac{P_{ij}}{Q_{ij}} - P_{ij} + Q_{ij} \right] ,
$$

它是非负的，且仅当 $P = Q$ 时为零，三点恒等式 {eq}`ip_three_point` 对它依然成立。

具有行总计 $r$ 的矩阵集合是一个线性族，具有列总计 $c$ 的矩阵集合也是如此。

矩阵 $P^*$ 是 $Q$ 在它们交集上的 e-投影。

证明 {prf:ref}`ip_thm_e_projection` 的论证，以行和列的指示变量作为统计量 $t$，适用于此处。

它表明，如果**双比例**形式的矩阵

$$
P_{ij} = a_i \, Q_{ij} \, b_j ,
$$

（带有正向量 $a$ 和 $b$）具有所要求的总计，那么它就是 $P^*$，因为 {eq}`ip_three_point` 中的交叉项变为 $\sum_i \log a_i \, (r_i - r_i) + \sum_j \log b_j \, (c_j - c_j) = 0$。

当 $Q$ 的每个元素都为正，$r$ 和 $c$ 都为正，且 $\sum_i r_i = \sum_j c_j$ 时，这样的矩阵存在 {cite}`Bacharach1970`。

**RAS 方法**通过交替地重新调整当前表的行使其匹配 $r$，以及调整列使其匹配 $c$ 来求出 $a$ 和 $b$；每次重新调整都是当前表在两个线性族之一上的 e-投影。

{cite:t}`DemingStephan1940` 提出了这种算法，统计学家称之为**迭代比例拟合**，用于将人口普查表调整到已知的边际总计。

{cite:t}`StoneBrown1962` 用它来更新投入产出表。

{cite:t}`IrelandKullback1968` 确认了它的极限是使与基表的 KL 散度最小化的那张表，但他们对收敛性的证明并不完整。

{cite:t}`Bacharach1970` 研究了它在投入产出分析中的性质。

{cite:t}`Csiszar1975` 给出了它收敛的完整证明。

毕达哥拉斯定理解释了为什么该算法会收敛。

设 $P$ 是任意具有这两组总计、且在 $Q$ 为零处也为零的矩阵，这样 $D(P \| Q) < \infty$。

因为每次重新调整都是对包含 $P$ 的线性族的 e-投影，由 {eq}`ip_pythagoras_e` 得到

$$
D(P \| P^{(k)}) = D(P \| P^{(k + 1)}) + D(P^{(k + 1)} \| P^{(k)}) ,
$$

其中 $P^{(k)}$ 是经过 $k$ 次重新调整后的表，行重新调整和列重新调整各算一步。

特别地，$P^*$ 与迭代值之间的散度在每一步都会下降。

求和得到 $D(P \| Q) = D(P \| P^{(k)}) + \sum_{j < k} D(P^{(j + 1)} \| P^{(j)})$，其中这个和不依赖于 $P$。

取 $P = P^*$ 表明 $\sum_k D(P^{(k + 1)} \| P^{(k)}) \leq D(P^* \| Q)$，所以相继的迭代值变得任意接近，并且迭代值的每个极限点 $\bar P$ 都具有这两组总计。

沿着一个收敛于 $\bar P$ 的子序列取 $k \to \infty$，取 $P = \bar P$，得到 $D(\bar P \| Q) = \sum_k D(P^{(k + 1)} \| P^{(k)})$，由同样的恒等式，对于每个可行的 $P$，它至多等于 $D(P \| Q)$。

所以每个极限点都是最小化点 $P^*$，迭代值收敛于它 {cite}`Csiszar1975`。

该论证不需要双比例形式；当 $Q$ 有零元素时，双比例解可能不存在。

例如，设 $Q$ 的行为 $(1, 1)$ 和 $(0, 1)$，并设所有总计都等于 $1$。

唯一可行的表是单位矩阵。

它不是 $a_i Q_{ij} b_j$（带有正的 $a$ 和 $b$）的形式，但 RAS 仍然收敛于它。

```{code-cell} ipython3
def gen_kl(P, Q):
    """Generalized KL divergence of nonnegative arrays."""
    mask = P > 0
    return np.sum(P[mask] * np.log(P[mask] / Q[mask])) - P.sum() + Q.sum()


def ras(Q, r, c, tol=1e-12, max_iter=10_000):
    """Rescale rows and columns of Q to match totals r and c."""
    if not np.isclose(r.sum(), c.sum()):
        raise ValueError("row and column totals must have the same sum")
    P = Q.copy()
    history = [P.copy()]
    for _ in range(max_iter):
        P = P * (r / P.sum(axis=1))[:, None]
        history.append(P.copy())
        P = P * (c / P.sum(axis=0))[None, :]
        history.append(P.copy())
        if np.max(np.abs(P.sum(axis=1) - r)) < tol * r.sum():
            break
    else:
        warnings.warn("RAS did not converge")
    return P, history


Q_io = np.array([[20.0, 10.0, 5.0],
                 [8.0, 30.0, 12.0],
                 [6.0, 9.0, 25.0]])
r_new = np.array([40.0, 55.0, 45.0])
c_new = np.array([38.0, 52.0, 50.0])

P_io, history = ras(Q_io, r_new, c_new)
print("base table:\n", Q_io)
print("updated table:\n", np.round(P_io, 3))
print("row totals:", np.round(P_io.sum(axis=1), 6),
      " column totals:", np.round(P_io.sum(axis=0), 6))
```

比值 $P^*_{ij} / Q_{ij} = a_i b_j$ 分解为一个行效应乘以一个列效应。

RAS 这个名字描述了这一点：更新后的表是 $R A S$，其中 $A$ 是基表，$R$ 和 $S$ 是行与列乘子的对角矩阵，即我们的 $a$ 和 $b$。

如果比值 $R_{ij} = P^*_{ij}/Q_{ij}$ 分解为 $a_i b_j$，那么 $R_{ij} = R_{i1} R_{1j} / R_{11}$，所以用 $R_{i1} R_{1j} / R_{11}$ 除 $R_{ij}$ 会剩下一个元素全为一的矩阵。

```{code-cell} ipython3
ratio = P_io / Q_io
print("P*/Q divided by its first column and first row:")
print(np.round(ratio / np.outer(ratio[:, 0], ratio[0, :] / ratio[0, 0]), 10))
```

$P^*$ 与迭代值之间的散度单调下降，直到降到舍入误差的水平；该图省略了低于此水平的值。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Convergence of the RAS algorithm
    name: fig-ip-ras
---
divergences = np.array([gen_kl(P_io, P) for P in history])
steps = np.arange(len(divergences))
keep = divergences > 1e-12
fig, ax = plt.subplots()
ax.semilogy(steps[keep], divergences[keep], "o-")
ax.set_xlabel("rescaling step $k$")
ax.set_ylabel(r"$D(P^* \| P^{(k)})$")
plt.show()
```

我们对具有相同总计的其他表检验毕达哥拉斯定理 {eq}`ip_pythagoras_e`。

```{code-cell} ipython3
# add multiples of a pattern with zero row and column sums
pattern = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
for s in (-3.0, 2.0, 5.0):
    P_other = P_io + s * pattern
    print(f"D(P || Q) = {gen_kl(P_other, Q_io):.6f},  "
          f"D(P || P*) + D(P* || Q) = "
          f"{gen_kl(P_other, P_io) + gen_kl(P_io, Q_io):.6f}")
```

(ip_entropic_ot)=
### 熵正则化最优传输

{doc}`opt_transport` 研究了选择一个具有行总计 $p$ 和列总计 $q$（沿用该讲的记号）的传输方案 $P$，使总成本 $\sum_{i, j} C_{ij} P_{ij}$ 最小化的问题。

加上 $\varepsilon$ 乘以方案负熵的项，得到**熵正则化**问题

$$
\min_{P} \sum_{i, j} C_{ij} P_{ij} + \varepsilon \sum_{i, j} P_{ij} \left( \log P_{ij} - 1 \right) .
$$

令 $K_{ij} = \exp(-C_{ij}/\varepsilon)$，目标函数等于 $\varepsilon \, D(P \| K) - \varepsilon \sum_{ij} K_{ij}$。

因此，正则化问题就是求矩阵 $K$ 在具有所要求总计的方案集合上的 e-投影。

该方案具有双比例形式 $P_{ij} = a_i K_{ij} b_j = a_i \exp(-C_{ij}/\varepsilon) b_j$，与 {doc}`exponential_families` 中求解 {eq}`ef_logit_base` 的指数倾斜相同。

RAS 的重新调整算法可以求解它；在这个背景下，该算法被称为**辛克霍恩算法** {cite}`Sinkhorn1964`。

{cite:t}`Cuturi2013` 表明辛克霍恩算法使大型最优传输问题变得可处理。

{cite:t}`Galichon_2016` 和 {cite:t}`GalichonSalanie2022` 解释了 {cite:t}`ChooSiow2006` 的匹配模型（其中代理人对伴侣具有 logit 偏好）如何导致这类问题。

当每个代理人都被匹配时，Choo-Siow 模型恰好就是一个具有固定总计的熵正则化传输问题。

当 $\varepsilon$ 很小时，$K$ 的元素非常小，所以我们在对数空间中进行重新调整。

我们使用 {doc}`opt_transport` 的例子，用 `linprog` 求解线性规划，并将其解与 $\varepsilon$ 递减时正则化问题的解进行比较。

```{code-cell} ipython3
def sinkhorn(C, p, q, ε, tol=1e-10, max_iter=100_000):
    """Entropy-regularized optimal transport by rescaling in logs.

    Returns the plan and the vectors α = ε log a and β = ε log b.
    """
    log_K = -C / ε
    log_a, log_b = np.zeros(len(p)), np.zeros(len(q))
    for _ in range(max_iter):
        log_a = np.log(p) - logsumexp(log_K + log_b[None, :], axis=1)
        log_b = np.log(q) - logsumexp(log_K + log_a[:, None], axis=0)
        P = np.exp(log_a[:, None] + log_K + log_b[None, :])
        if np.max(np.abs(P.sum(axis=1) - p)) < tol * p.sum():
            break
    else:
        warnings.warn("Sinkhorn's algorithm did not converge")
    return P, ε * log_a, ε * log_b


p_ot = np.array([50.0, 100.0, 150.0])
q_ot = np.array([25.0, 115.0, 60.0, 30.0, 70.0])
C_ot = np.array([[10.0, 15.0, 20.0, 20.0, 40.0],
                 [20.0, 40.0, 15.0, 30.0, 30.0],
                 [30.0, 35.0, 40.0, 55.0, 25.0]])
m, n = C_ot.shape

# the linear program of the optimal transport lecture
A_eq = np.vstack([np.kron(np.ones((1, n)), np.identity(m)),
                  np.kron(np.identity(n), np.ones((1, m)))])
res_lp = linprog(C_ot.reshape(-1, order="F"), A_eq=A_eq[:-1],
                 b_eq=np.hstack([p_ot, q_ot])[:-1])
P_lp = res_lp.x.reshape((m, n), order="F")

print(f"linear program: cost = {res_lp.fun:.3f}")
for ε in (10.0, 3.0, 1.0, 0.1):
    P_ε, _, _ = sinkhorn(C_ot, p_ot, q_ot, ε)
    print(f"ε = {ε:5.1f}: cost = {np.sum(C_ot * P_ε):9.3f}")
```

当 $\varepsilon \to 0$ 时，正则化解的成本收敛于最小成本。

正则化方案不必收敛于 `linprog` 报告的那个方案。

```{code-cell} ipython3
P_small, _, _ = sinkhorn(C_ot, p_ot, q_ot, 0.05)
print("linprog plan:\n", np.round(P_lp, 2))
print("limit of regularized plans:\n", np.round(P_small, 2))


def plan_entropy(P):
    """Entropy of the plan, normalized to be a probability distribution."""
    P = P[P > 1e-12] / P.sum()
    return -np.sum(P * np.log(P))


print(f"costs: {np.sum(C_ot * P_lp):.3f} and {np.sum(C_ot * P_small):.3f}")
print(f"entropies: {plan_entropy(P_lp):.4f} and {plan_entropy(P_small):.4f}")
```

这个问题有许多最优方案。

`linprog` 通常返回最优方案集合的一个顶点。

正则化方案收敛于熵最大的最优方案 {cite}`CominettiSanMartin1994`。

这个极限本身也是一个 e-投影。

由互补松弛性，最优方案恰好是具有所要求总计、且仅使用某个最优方案所用单元格的那些方案。

熵最大的最优方案是将 RAS 方法应用于在这些单元格处为 1、其他地方为 0 的矩阵所得的结果。

```{code-cell} ipython3
support = (P_small > 1e-6 * p_ot.sum()).astype(float)
P_maxent, _ = ras(support, p_ot, q_ot)
print("RAS applied to the optimal support:\n", np.round(P_maxent, 2))
print(f"cost = {np.sum(C_ot * P_maxent):.3f}, "
      f"entropy = {plan_entropy(P_maxent):.4f}")
```

### 影子价格与 logit 选择

将正则化方案写成

$$
P_{ij} = \exp\left( \frac{\alpha_i + \beta_j - C_{ij}}{\varepsilon} \right),
\qquad \alpha_i = \varepsilon \log a_i, \quad \beta_j = \varepsilon \log b_j .
$$ (ip_sinkhorn_plan)

向量 $\alpha$ 和 $\beta$ 是行总计和列总计的拉格朗日乘子：将拉格朗日函数对 $P_{ij}$ 的导数设为零，得到 $C_{ij} + \varepsilon \log P_{ij} = \alpha_i + \beta_j$，这正是 {eq}`ip_sinkhorn_plan`。

在 {doc}`opt_transport` 中，线性规划的对偶变量 $u_i$ 和 $v_j$ 是总计 $p_i$ 和 $q_j$ 的影子价格。

当总供给等于总需求时，给每个 $u_i$ 加一个常数并从每个 $v_j$ 减去该常数不会改变对偶目标函数，所以我们将 $u - u_1$ 和 $v + u_1$ 与 $\alpha - \alpha_1$ 和 $\beta + \alpha_1$ 进行比较。

在这个例子中，对偶解在相差一个常数的意义下是唯一的。

```{code-cell} ipython3
res_dual = linprog(-np.hstack([p_ot, q_ot]), A_ub=A_eq.T,
                   b_ub=C_ot.reshape(-1, order="F"), bounds=[(None, None)] * (m + n))
u_lp, v_lp = res_dual.x[:m], res_dual.x[m:]
print(f"linear program: u - u_1 = {np.round(u_lp - u_lp[0], 3)}, "
      f"v + u_1 = {np.round(v_lp + u_lp[0], 3)}")
for ε in (1.0, 0.1, 0.03):
    _, α, β = sinkhorn(C_ot, p_ot, q_ot, ε)
    print(f"ε = {ε:4}:         α - α_1 = {np.round(α - α[0], 3)}, "
          f"β + α_1 = {np.round(β + α[0], 3)}")
```

当 $\varepsilon \to 0$ 时，正则化问题的乘子收敛于线性规划的影子价格。

{eq}`ip_sinkhorn_plan` 中的指数是**折减成本** $C_{ij} - \alpha_i - \beta_j$ 除以 $\varepsilon$ 再取负号。

在线性规划中，折减成本 $c_{ij} - u_i - v_j$ 是非负的，互补松弛性使得它在某个最优方案运送正数量的地方为零。

当 $\varepsilon \to 0$ 时，正则化方案对折减成本保持为正的每个单元格赋予消失的权重。

```{code-cell} ipython3
print("reduced costs of the linear program:\n",
      np.round(C_ot - u_lp[:, None] - v_lp[None, :], 2))
print("cells used by the limit of the regularized plans:\n",
      (P_small > 1e-6 * p_ot.sum()).astype(int))
```

正则化方案的极限恰好使用了那些折减成本为零的单元格。

用其总计 $p_i$ 除以 {eq}`ip_sinkhorn_plan` 的第 $i$ 行，得到从起点 $i$ 运出的一个单位的目的地分布：

$$
\frac{P_{ij}}{p_i} = \frac{\exp\left( (\beta_j - C_{ij}) / \varepsilon \right)}{\sum_k \exp\left( (\beta_k - C_{ik}) / \varepsilon \right)} .
$$

这是一个效用为 $\beta_j - C_{ij}$、尺度为 $\varepsilon$ 的多项 logit。

如果从起点 $i$ 运出的每个单位都按照这个 logit 规则选择目的地，将目的地 $j$ 的价值估为 $\beta_j$ 减去到达那里的成本，那么 $\beta_j$ 就是使得每个终点的到达量都等于 $q_j$ 的价格。

在 {cite:t}`ChooSiow2006` 的匹配模型中，市场双方的代理人都按照这类 logit 规则选择伴侣。

辛克霍恩算法的行更新设置为

$$
\alpha_i = \varepsilon \log p_i - \varepsilon \log \sum_j \exp\left( \frac{\beta_j - C_{ij}}{\varepsilon} \right) .
$$

第二项是这个 logit 的包容值 {eq}`ef_logit`（取 $\tau = \varepsilon$）的相反数。

当 $\varepsilon \to 0$ 时，包容值收敛于最大效用，所以更新收敛于 $\alpha_i = \min_j (C_{ij} - \beta_j)$。

线性规划具有相同的关系：对偶约束 $u_i + v_j \leq c_{ij}$ 对每个 $j$ 都成立，其中一个是紧的，因为起点 $i$ 向某个目的地运货，所以 $u_i = \min_j (c_{ij} - v_j)$。

最优传输将此操作称为 **c-变换**；在成本为 $c(x, y) = -x \cdot y$ 时，这就是 {doc}`exponential_families` 的勒让德变换，只是相差一些符号 {cite}`KhanZhang2022`。

辛克霍恩算法将 c-变换中的最小值替换为一个 logit 包容值。

### 方案的指数族

用方案的总计 $M = \sum_i p_i$ 除以该方案，将它转化为单元格 $(i, j)$ 上的概率分布。

对固定的成本矩阵和 $\varepsilon$，对所有向量 $\alpha$ 和 $\beta$，方案 {eq}`ip_sinkhorn_plan` 在各单元格上形成一个指数族。

它的基测度是 $K_{ij} = \exp(-C_{ij} / \varepsilon)$，充分统计量是行 $i$ 和列 $j$ 的指示向量对，自然参数是 $\alpha / \varepsilon$ 和 $\beta / \varepsilon$，期望参数是归一化方案的行总计和列总计 {cite}`AmariKarakidaOizumi2018`。

正则化方案是该族中期望参数等于所要求总计 $p / M$ 和 $q / M$ 的模型，所以辛克霍恩算法将期望参数映射为自然参数。

因此该方案同时是两种投影。

它是 $K$ 在具有所要求总计的方案线性族上的 e-投影，并且，由 {prf:ref}`ip_thm_m_projection`，它也是任何具有这些总计的方案在该指数族上的 m-投影。

线性族和指数族在一点相交，如同两种投影那幅图中的右侧面板。

我们用具有所要求总计的两个方案——线性规划的方案和独立方案 $p q^\top / M$——以及该族中带有任意乘子的一个模型来检验毕达哥拉斯定理 {eq}`ip_pythagoras_m`。

```{code-cell} ipython3
M = p_ot.sum()
P_1, _, _ = sinkhorn(C_ot, p_ot, q_ot, 1.0)
rng_ot = np.random.default_rng(7)
log_w = rng_ot.normal(size=m)[:, None] + rng_ot.normal(size=n)[None, :] - C_ot
other = np.exp(log_w - logsumexp(log_w))
for name, P in (("linear program", P_lp), ("independent plan", np.outer(p_ot, q_ot) / M)):
    print(f"{name:16}: D(P || other) = {kl(P / M, other):.6f}, "
          f"D(P || P_ε) + D(P_ε || other) = {kl(P / M, P_1 / M) + kl(P_1 / M, other):.6f}")
```

### 信息成本

{cite:t}`KhanZhang2022` 指出，正则化问题的熵项实际上是一个披着伪装的 KL 散度。

设 $\pi = P / M$，设 $r = p / M$ 和 $c = q / M$ 是它的边缘分布。

对于每个具有所要求总计的方案，

$$
\sum_{i, j} P_{ij} \log P_{ij} = M \left[ I(\pi) - H(r) - H(c) + \log M \right] ,
$$

其中 $I(\pi) = D(\pi \| r c^\top)$ 是起点和终点之间的互信息，如同独立性与互信息一节所述。

只有 $I(\pi)$ 依赖于方案，所以正则化问题等价于

$$
\min_{\pi} \; E_\pi [C] + \varepsilon \, I(\pi) ,
$$ (ip_ot_information)

在具有边缘分布 $r$ 和 $c$ 的起点和终点联合分布 $\pi$ 上进行最小化。

一个为目的地所携带的、关于其起点的每纳特信息付费 $\varepsilon$ 的调度者会选择正则化方案。

{cite:t}`Sims2003` 用互信息来衡量注意力的成本，{cite:t}`MatejkaMcKay2015` 表明为互信息付费的决策者会做出 logit 选择。

这里目的地的总计是固定的，价格 $\beta$ 会调整以满足这些总计。

随着 $\varepsilon$ 增大，方案趋近于不使用任何信息的独立方案 $p q^\top / M$。

当 $\varepsilon \to 0$ 时，它趋近于熵最大的最优方案，并且因为 $H(\pi) = H(r) + H(c) - I(\pi)$，这正是使用信息最少的最优方案。

因为正则化方案使 {eq}`ip_ot_information` 最小化，所以点对 $(I(\pi_\varepsilon), E_{\pi_\varepsilon}[C])$ 描绘出每个信息量下可达到的最低期望成本，这是一条凸曲线，其在 $\pi_\varepsilon$ 处的斜率为 $-\varepsilon$。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Cost and mutual information of regularized plans
    name: fig-ip-ot-information
---
def mutual_information(P):
    π = P / P.sum()
    return kl(π, np.outer(π.sum(axis=1), π.sum(axis=0)))


def cost_and_information(ε):
    P_ε, _, _ = sinkhorn(C_ot, p_ot, q_ot, ε)
    return mutual_information(P_ε), np.sum(C_ot * P_ε) / M


frontier = np.array([cost_and_information(ε) for ε in np.geomspace(0.05, 500, 80)])
I_5, cost_5 = cost_and_information(5.0)
I_line = np.linspace(I_5 - 0.15, I_5 + 0.15, 2)

fig, ax = plt.subplots()
ax.plot(*frontier.T, lw=2, label="regularized plans")
ax.plot(I_line, cost_5 - 5.0 * (I_line - I_5), "k--", lw=1,
        label=r"slope $-\varepsilon$ at $\varepsilon = 5$")
ax.plot(0, np.sum(C_ot * np.outer(p_ot, q_ot)) / M**2, "o", label="independent plan")
ax.plot(mutual_information(P_lp), np.sum(C_ot * P_lp) / M, "s",
        label="plan of the linear program")
ax.set_xlabel("mutual information between origin and destination (nats)")
ax.set_ylabel("expected cost per unit shipped")
ax.legend()
plt.show()

print(f"independent plan: E[C] = {np.sum(C_ot * np.outer(p_ot, q_ot)) / M**2:.3f}")
print(f"ε = 0.05: I = {frontier[0, 0]:.4f}, E[C] = {frontier[0, 1]:.3f}")
print(f"plan of the linear program: I = {mutual_information(P_lp):.4f}, "
      f"E[C] = {np.sum(C_ot * P_lp) / M:.3f}")
```

`linprog` 报告的方案以比所需更多的信息达到了最小成本。

## 切尔诺夫信息

{doc}`divergence_measures` 定义了密度 $f$ 和 $g$ 的切尔诺夫熵（信息论学者称之为切尔诺夫信息）为

$$
C(f, g) = - \log \min_{\phi \in (0,1)} \rho(\phi), \qquad
\rho(\phi) = \int f^{\phi}(x) g^{1 - \phi}(x) \, dx ,
$$

{doc}`likelihood_ratio_process` 表明它支配了随着观测的累积、模型选择错误的概率下降的速率。

我们假设 $f$ 和 $g$ 是不同的、且具有相同的支持，这样 $\log \rho$（它在 $\phi = 0$ 和 $\phi = 1$ 处为零，并且严格凸）在某个内部点 $\phi^*$ 处取得最小值。

信息投影赋予了切尔诺夫信息一种几何解释 {cite}`Nielsen2013`。

归一化几何混合

$$
p_\phi(x) = \frac{f^{\phi}(x) g^{1 - \phi}(x)}{\rho(\phi)}
$$

形成了 $g$（在 $\phi = 0$ 处）与 $f$（在 $\phi = 1$ 处）之间的指数路径。

这条路径是一个单参数指数族，充分统计量为 $\log(f/g)$，自然参数为 $\phi$，对数配分函数为 $\log \rho(\phi)$。

在 $\log \rho$ 的最小化点 $\phi^*$ 处，对数配分函数的导数消失，所以 $E_{p_{\phi^*}}[\log(f(X)/g(X))] = 0$。

由于 $D(p_\phi \| f) = (\phi - 1) E_{p_\phi}[\log(f/g)] - \log \rho(\phi)$ 且 $D(p_\phi \| g) = \phi E_{p_\phi}[\log(f/g)] - \log \rho(\phi)$，可得

$$
D(p_{\phi^*} \| f) = D(p_{\phi^*} \| g) = C(f, g) .
$$

*切尔诺夫信息就是 $D(p_{\phi^*} \| f)$ 和 $D(p_{\phi^*} \| g)$ 的公共值，其中 $p_{\phi^*}$ 是 $f$ 和 $g$ 之间指数路径上与两者等距的唯一一点。*

因为 $D(p \| f) - D(p \| g) = -E_p[\log(f(X)/g(X))]$，一个分布与 $f$ 和 $g$ 等距，恰好发生在对数似然比在该分布下均值为零的时候。

线性族 $\mathcal{L}_0 = \{ p : E_p[\log(f/g)] = 0 \}$ 是垂直平分线的类比。

点 $p_{\phi^*}$ 既是 $f$ 又是 $g$ 在 $\mathcal{L}_0$ 上的 e-投影：$f$ 的 e-投影是用 $\exp(\theta \log(f/g))$ 对 $f$ 进行的倾斜，它位于该指数路径上，而 $p_{\phi^*}$ 是该路径上落在 $\mathcal{L}_0$ 中的唯一一点。

这解释了为什么切尔诺夫信息支配着错误率。

选择似然更高的模型的检验，在 $\log(f/g)$ 的样本平均值符号错误时出错。

如果数据来自 $f$，这就是经验分布落在半空间 $\{ p : E_p[\log(f/g)] \leq 0 \}$ 中的事件。

由于 $E_f[\log(f/g)] = D(f \| g) > 0$，$f$ 在该半空间上的 e-投影位于其边界 $\mathcal{L}_0$ 上，如同骰子的例子那样，该事件的概率以速率 $D(p_{\phi^*} \| f) = C(f, g)$ 衰减。

对有限集合上的分布而言，这就是萨诺夫定理；对密度而言，将克拉梅尔定理应用于 $\log(f(X)/g(X))$ 的样本均值得到相同的速率，因为它在零点的速率函数是 $-\min_\phi \log \rho(\phi)$。

如果数据来自 $g$，错误事件是 $\{ p : E_p[\log(f/g)] \geq 0 \}$，速率是 $D(p_{\phi^*} \| g) = C(f, g)$。

我们使用 {doc}`divergence_measures` 中的两个贝塔分布，$f = $ Beta(1, 1) 和 $g = $ Beta(3, 1.2)。

因为贝塔族是一个指数族，两个贝塔分布之间的指数路径停留在贝塔族内：$p_\phi$ 是参数为 $f$ 的参数乘以 $\phi$ 加上 $g$ 的参数乘以 $1 - \phi$ 的贝塔分布。

我们所需的所有量都有闭合形式。

```{code-cell} ipython3
fa, fb, ga, gb = 1.0, 1.0, 3.0, 1.2


def path_params(ϕ):
    return ϕ * fa + (1 - ϕ) * ga, ϕ * fb + (1 - ϕ) * gb


def log_ρ(ϕ):
    return (betaln(*path_params(ϕ)) - ϕ * betaln(fa, fb)
            - (1 - ϕ) * betaln(ga, gb))


def kl_beta(a1, b1, a2, b2):
    """KL divergence of Beta(a1, b1) from Beta(a2, b2)."""
    return (betaln(a2, b2) - betaln(a1, b1) + (a1 - a2) * digamma(a1)
            + (b1 - b2) * digamma(b1) + (a2 - a1 + b2 - b1) * digamma(a1 + b1))


res_ϕ = minimize_scalar(log_ρ, bounds=(1e-8, 1 - 1e-8), method="bounded",
                        options={"xatol": 1e-12})
ϕ_star, C_fg = res_ϕ.x, -res_ϕ.fun
print(f"ϕ* = {ϕ_star:.6f},  Chernoff information C(f, g) = {C_fg:.6f}")
print(f"D(p_ϕ* || f) = {kl_beta(*path_params(ϕ_star), fa, fb):.6f}")
print(f"D(p_ϕ* || g) = {kl_beta(*path_params(ϕ_star), ga, gb):.6f}")
print("p_ϕ* = Beta({:.4f}, {:.4f})".format(*path_params(ϕ_star)))
```

切尔诺夫信息与 {doc}`divergence_measures` 中通过数值积分计算出的值一致。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Point equally far from both distributions
    name: fig-ip-chernoff
---
ϕ_vals = np.linspace(0.001, 0.999, 300)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

ax = axes[0]
ax.plot(ϕ_vals, [kl_beta(*path_params(ϕ), fa, fb) for ϕ in ϕ_vals],
        label=r"$D(p_\phi \| f)$")
ax.plot(ϕ_vals, [kl_beta(*path_params(ϕ), ga, gb) for ϕ in ϕ_vals],
        label=r"$D(p_\phi \| g)$")
ax.plot(ϕ_vals, -log_ρ(ϕ_vals), "k--", lw=1, label=r"$-\log\rho(\phi)$")
ax.plot([ϕ_star], [C_fg], "ko")
ax.axvline(ϕ_star, color="0.7", lw=0.8)
ax.set_xlabel(r"$\phi$")
ax.set_ylim(0, 0.6)
ax.legend()

ax = axes[1]
z = np.linspace(0.001, 0.999, 300)
for (a_, b_), label in (((fa, fb), "$f$"), ((ga, gb), "$g$"),
                        (path_params(ϕ_star), r"$p_{\phi^*}$")):
    ax.plot(z, np.exp((a_ - 1) * np.log(z) + (b_ - 1) * np.log(1 - z)
                      - betaln(a_, b_)), lw=2, label=label)
ax.set_xlabel("$x$")
ax.legend()
plt.tight_layout()
plt.show()
```

在左侧面板中，两个散度在 $\phi^*$ 处相交，它们的公共值等于 $-\log \rho(\phi)$ 的最大值，即切尔诺夫信息。

在右侧面板中，$p_{\phi^*}$ 位于 $f$ 和 $g$ 之间。

## 结语

KL 散度不是一种距离。

它具有一种带有两种直线的几何结构——混合和归一化几何混合——以及两种相应的投影。

由矩条件定义的集合上的 e-投影是一个指数倾斜，指数族上的 m-投影匹配矩；每一个都是唯一的，并满足毕达哥拉斯定理。

本讲将 m-投影应用于最大似然估计和互信息，将 e-投影应用于最大熵与大偏差、鲁棒控制、投入产出表的更新、最优传输以及切尔诺夫信息。

鲁棒控制的最坏情形模型、RAS 的双比例表以及正则化传输方案，都是达到 {doc}`exponential_families` 的 logit 公式 {eq}`ef_logit_base` 的那种指数倾斜。

正则化传输方案形成一个指数族，其乘子 $\alpha$ 和 $\beta$（即 $\varepsilon$ 乘以它的自然参数）在相差一个公共常数的意义下收敛于线性规划的影子价格；每个方案都为终点所携带的关于起点的信息收费。

{doc}`approximation_errors` 将 m-投影应用于误设定的时间序列模型和季节调整，{doc}`specification_tests` 将设定检验描述为 m-投影的比较，{doc}`turbulence_inference` 用它们来解释一个校准过的搜寻模型针对收入不稳定性证据所做的检验，{doc}`ramsey_projection` 将一个随机增长模型投影到描述性的增长率模型上。

其他应用包括 EM 算法（{cite:t}`CsiszarTusnady1984` 将其解释为交替投影）以及 {cite:t}`Amari2001` 对多个随机变量间交互作用的层级分解，{ref}`ip_ex_interactions` 对此有所讨论。

## 练习

```{exercise}
:label: ip_ex_reweight

调查统计学家和计量经济学家经常对样本重新加权，使其匹配从另一来源已知的总体矩。

设 $x_1, \ldots, x_n$ 是一个样本，其平均值与已知的总体均值 $\mu$ 不同。

选取加总为一、且满足 $\sum_i w_i x_i = \mu$ 的权重 $w_1, \ldots, w_n$ 有两种方法：

* **指数倾斜**：选择 $w$ 以最小化 $D(w \| q)$，其中 $q$ 对每个观测赋予权重 $1/n$；以及
* **经验似然**：选择 $w$ 以最小化 $D(q \| w)$，等价地最大化 $\sum_i \log w_i$。

1. 证明指数倾斜是一个 e-投影，并且其权重具有形式 $w_i \propto \exp(\theta x_i)$。
2. 证明经验似然权重具有形式 $w_i = 1 / \left( n (1 + \gamma (x_i - \mu)) \right)$，其中 $\gamma$ 是一个标量。
3. 抽取 $n = 200$ 对 $(x_i, y_i)$，其中 $x_i$ 服从对数正态分布，$y_i = 1 + 0.5 x_i + e_i$，$e_i$ 是正态噪声。计算两组权重，使 $x$ 的加权均值等于其样本均值的 $1.2$ 倍，比较这两组权重，并比较两个重新加权后对 $y$ 均值的估计。

{cite:t}`KitamuraStutzer1997` 和 {cite:t}`Owen1988` 基于这两种权重开发了估计量。
```

```{solution-start} ip_ex_reweight
:class: dropdown
```

这是一种解法。

对第 1 部分，满足 $\sum_i w_i x_i = \mu$ 的权重向量集合是一个线性族，所以在其上最小化 $D(w \| q)$ 就是一个 e-投影；由 {prf:ref}`ip_thm_e_projection`，$w_i \propto q_i \exp(\theta x_i) \propto \exp(\theta x_i)$。

最小化 $D(q \| w)$ 反而是 $q$ 在该线性族上的 m-投影；我们的定理并未涵盖这种情形。

对第 2 部分，在约束 $\sum_i w_i = 1$ 和 $\sum_i w_i (x_i - \mu) = 0$ 下最大化 $\sum_i \log w_i$ 的拉格朗日函数的一阶条件为 $1/w_i = \alpha + \beta (x_i - \mu)$。

乘以 $w_i$ 并求和得到 $n = \alpha$，所以 $w_i = 1/(n(1 + \gamma (x_i - \mu)))$，其中 $\gamma = \beta / n$。

对第 3 部分，我们通过求根来解出 $\theta$ 和 $\gamma$。

```{code-cell} ipython3
rng_w = np.random.default_rng(11)
n = 200
x = rng_w.lognormal(0.0, 0.5, size=n)
y = 1 + 0.5 * x + rng_w.normal(0, 0.3, size=n)
μ = 1.2 * x.mean()
q_n = np.full(n, 1 / n)

θ_et, w_et = match_mean(q_n, x, μ, bracket=(-20, 20))

# γ must keep every weight positive
lo, hi = -1 / (x.max() - μ), -1 / (x.min() - μ)
γ_el = brentq(lambda γ: np.sum((x - μ) / (1 + γ * (x - μ))),
              lo + 1e-9, hi - 1e-9)
w_el = 1 / (n * (1 + γ_el * (x - μ)))

for name, wts in (("exponential tilting", w_et),
                  ("empirical likelihood", w_el)):
    print(f"{name:21}: sum {wts.sum():.6f}, weighted mean of x {wts @ x:.4f} "
          f"(target {μ:.4f}), weighted mean of y {wts @ y:.4f}")
print(f"unweighted mean of y: {y.mean():.4f}")

order = np.argsort(x)
fig, ax = plt.subplots()
ax.plot(x[order], n * w_et[order], "o-", ms=3, label="exponential tilting")
ax.plot(x[order], n * w_el[order], "s--", ms=3, label="empirical likelihood")
ax.set_xlabel("$x_i$")
ax.set_ylabel(r"$n \times$ weight")
ax.legend()
plt.show()
```

这两组权重都使 $y$ 的加权均值大约提高了 $x$ 均值变化量的一半。

给定 $x_i$，线性关系 $y = 1 + 0.5 x + e$ 使期望变化恰好为一半；偏差来自噪声 $e_i$。

这两个估计值不同，是因为权重不同。

指数倾斜权重随 $x$ 呈指数增长，而经验似然权重一开始增长更为平缓，然后对最大的观测值增长得更为陡峭。

```{solution-end}
```

```{exercise}
:label: ip_ex_constraint

考虑该讲鲁棒决策问题的约束版本：

$$
\min_q E_q[u(X)] \quad \text{subject to} \quad D(q \| \pi) \leq \kappa .
$$

1. 利用恒等式 $E_q[u] + \lambda D(q \| \pi) = \lambda D(q \| q^*_\lambda) - \lambda \log E_\pi \exp(-u/\lambda)$，证明如果 $\lambda > 0$ 满足 $D(q^*_\lambda \| \pi) = \kappa$，那么 $q^*_\lambda$ 求解该约束问题。
2. 对该讲的消费例子，取 $\kappa \in \{0.01, 0.05, 0.2\}$，求出 $\lambda$ 和最小化的期望效用。
3. 对 $\kappa = 0.05$，用通用约束优化器在消费网格上对所有分布最小化期望效用（约束为 $D(q \| \pi) \leq \kappa$）来检验你的答案。
```

```{solution-start} ip_ex_constraint
:class: dropdown
```

这是一种解法。

对第 1 部分，设 $q$ 满足 $D(q \| \pi) \leq \kappa = D(q^*_\lambda \| \pi)$。

该恒等式给出

$$
E_q[u] = \lambda D(q \| q^*_\lambda) - \lambda D(q \| \pi) - \lambda \log E_\pi e^{-u/\lambda}
\geq - \lambda \kappa - \lambda \log E_\pi e^{-u/\lambda} = E_{q^*_\lambda}[u] ,
$$

其中最后一个等式是在 $q = q^*_\lambda$ 处应用该恒等式。

所以没有可行的 $q$ 能比 $q^*_\lambda$ 做得更好。

对第 2 部分，$D(q^*_\lambda \| \pi)$ 随 $\lambda$ 增大而下降，所以我们可以通过对 $\log \lambda$ 求根来找到 $\lambda$。

```{code-cell} ipython3
def λ_for_entropy(κ):
    log_λ = brentq(lambda s: kl(worst_case(np.exp(s)), π_base) - κ, -6, 3)
    return np.exp(log_λ)


for κ in (0.01, 0.05, 0.2):
    λ = λ_for_entropy(κ)
    print(f"κ = {κ:4.2f}: λ = {λ:.4f} (exact {σ_c / np.sqrt(2 * κ):.4f}), "
          f"min E_q[u] = {worst_case(λ) @ u_c:.5f} "
          f"(exact {-σ_c * np.sqrt(2 * κ):.5f})")
```

精确值来自对数正态例子的公式：$D(q^*_\lambda \| \pi) = 0.2^2/(2\lambda^2) = \kappa$ 给出 $\lambda = 0.2/\sqrt{2\kappa}$，然后 $E_{q^*_\lambda}[u] = -0.2\sqrt{2\kappa}$。

对第 3 部分，我们以对数概率 $z$ 对分布进行参数化，并使用 SciPy 的 SLSQP 方法，该方法可以处理非线性不等式约束。

取 $q = \operatorname{softmax}(z)$，$E_q[u]$ 和 $D(q \| \pi)$ 关于 $z_k$ 的梯度分别为 $q_k (u_k - E_q[u])$ 和 $q_k (\log(q_k / \pi_k) - D(q \| \pi))$，我们将其传递给优化器。

```{code-cell} ipython3
κ = 0.05


def softmax(z):
    return np.exp(z - logsumexp(z))


def expected_u(z):
    q = softmax(z)
    return q @ u_c, q * (u_c - q @ u_c)


def entropy_slack(z):
    q = softmax(z)
    return κ - kl(q, π_base)


def entropy_slack_grad(z):
    q = softmax(z)
    log_ratio = np.log(q / π_base)
    return -q * (log_ratio - q @ log_ratio)


res_q = minimize(expected_u, np.log(π_base), jac=True, method="SLSQP",
                 constraints=[{"type": "ineq", "fun": entropy_slack,
                               "jac": entropy_slack_grad}],
                 options={"ftol": 1e-12, "maxiter": 1000})
q_opt = softmax(res_q.x)
q_tilt = worst_case(λ_for_entropy(κ))
print(f"constrained optimizer: E_q[u] = {res_q.fun:.6f}, "
      f"D(q || π) = {kl(q_opt, π_base):.6f}")
print(f"exponential tilt:      E_q[u] = {q_tilt @ u_c:.6f}")
print(f"max |q_opt - q_tilt| = {np.max(np.abs(q_opt - q_tilt)):.2e}")
```

优化器找到了指数倾斜。

```{solution-end}
```

```{exercise}
:label: ip_ex_interactions

设 $(X, Y, Z)$ 是三个二元随机变量，具有对八种结果中的每一种都赋予正概率的联合分布 $p$。

考虑三个嵌套的联合分布指数族：

* $\mathcal{E}_1$：$X$、$Y$、$Z$ 相互独立；
* $\mathcal{E}_2$：$\log q(x, y, z)$ 是关于配对 $(x, y)$、$(x, z)$ 和 $(y, z)$ 的函数之和，因而不存在三方交互作用；以及
* $\mathcal{E}_3$：所有分布。

1. 利用 {prf:ref}`ip_thm_m_projection` 证明 $p$ 在 $\mathcal{E}_1$ 上的 m-投影是其单变量边缘分布的乘积，并且在 $\mathcal{E}_2$ 上的 m-投影是 $\mathcal{E}_2$ 中与 $p$ 具有相同双变量边缘分布的模型。
2. 通过迭代比例拟合计算 $\mathcal{E}_2$ 上的 m-投影：从均匀分布出发，反复重新调整当前分布，使其与 $p$ 的三个双变量边缘分布分别匹配。
3. 验证分解式 $D(p \| p_1) = D(p \| p_2) + D(p_2 \| p_1)$，其中 $p_k$ 是 $\mathcal{E}_k$ 上的 m-投影。左边称为多元信息，度量三个变量之间的总依赖性；右边第一项度量三方交互作用，第二项度量通过配对体现的依赖性。
4. 将此分解应用于以下分布：$X$ 和 $Y$ 是独立的公平硬币抛掷，以 $0.9$ 的概率 $Z = (X + Y) \bmod 2$、以 $0.1$ 的概率 $Z = (X + Y + 1) \bmod 2$。解释结果。

{cite:t}`Amari2001` 对任意数量的变量发展了这种分解。
```

```{solution-start} ip_ex_interactions
:class: dropdown
```

这是一种解法。

对第 1 部分，$\mathcal{E}_1$ 是一个指数族，其充分统计量是每个变量各个取值的指示变量；它们的均值是单变量边缘分布。

集合 $\mathcal{E}_2$ 是一个指数族，其充分统计量是每对变量各个取值的指示变量；它们的均值是双变量边缘分布。

{prf:ref}`ip_thm_m_projection` 表明每个 m-投影都匹配这些均值。

单变量边缘分布的乘积属于 $\mathcal{E}_1$ 且匹配它们，所以它就是 $\mathcal{E}_1$ 上的 m-投影。

类似地，$\mathcal{E}_2$ 中与 $p$ 具有相同双变量边缘分布的模型就是 $\mathcal{E}_2$ 上的 m-投影。

对第 2 部分，均匀分布的起点位于 $\mathcal{E}_2$ 中，且每次重新调整都乘以关于一对变量的函数，所以每个迭代值都位于 $\mathcal{E}_2$ 中。

每次重新调整都是对具有 $p$ 的某个双变量边缘分布的分布线性族的 e-投影。

通过证明 RAS 收敛的论证，这些迭代值收敛于 $\mathcal{E}_2$ 中具有 $p$ 的双变量边缘分布的分布，由第 1 部分，这就是 $p_2$。

```{code-cell} ipython3
def ipf_pairwise(p, tol=1e-13, max_iter=10_000):
    """The distribution with p's pairwise marginals and no 3-way interaction."""
    q = np.full(p.shape, 1 / p.size)
    for _ in range(max_iter):
        q_old = q.copy()
        for axis in (2, 1, 0):          # match the marginal of the other two
            q = q * (p.sum(axis=axis, keepdims=True)
                     / q.sum(axis=axis, keepdims=True))
        if np.max(np.abs(q - q_old)) < tol:
            break
    else:
        warnings.warn("iterative proportional fitting did not converge")
    return q


def independence_projection(p):
    px, py, pz = p.sum(axis=(1, 2)), p.sum(axis=(0, 2)), p.sum(axis=(0, 1))
    return px[:, None, None] * py[None, :, None] * pz[None, None, :]


def decompose(p):
    p1, p2 = independence_projection(p), ipf_pairwise(p)
    total, three_way, pairs = kl(p, p1), kl(p, p2), kl(p2, p1)
    print(f"multi-information D(p || p1) = {total:.6f}")
    print(f"three-way interaction D(p || p2) = {three_way:.6f}")
    print(f"pairwise dependence D(p2 || p1) = {pairs:.6f}")
    print(f"sum of the two parts = {three_way + pairs:.6f}")


rng_ipf = np.random.default_rng(12)
p_random = rng_ipf.dirichlet(np.ones(8)).reshape(2, 2, 2)
decompose(p_random)
```

对第 3 部分，$p_2$ 是 $p$ 在 $\mathcal{E}_2$ 上的 m-投影，$p_1$ 位于 $\mathcal{E}_1 \subset \mathcal{E}_2$ 中，所以在 $\mathcal{E}_2$ 上应用 {eq}`ip_pythagoras_m`、以 $p_1$ 扮演 $q_\theta$ 的角色，得到 $D(p \| p_1) = D(p \| p_2) + D(p_2 \| p_1)$，输出结果证实了这一点。

因为 $p$ 和 $p_2$ 具有相同的单变量边缘分布，$p_1$ 也是 $p_2$ 在 $\mathcal{E}_1$ 上的 m-投影，所以 $D(p_2 \| p_1)$ 是 $p_2$ 的多元信息。

对第 4 部分，每一对变量都是独立的，但这三个变量却强烈依赖。

```{code-cell} ipython3
p_xor = np.zeros((2, 2, 2))
for x_ in (0, 1):
    for y_ in (0, 1):
        for z_ in (0, 1):
            agree = (x_ + y_) % 2 == z_
            p_xor[x_, y_, z_] = 0.25 * (0.9 if agree else 0.1)
decompose(p_xor)
```

所有依赖性都是三方交互作用：每对变量都是独立的，所以 $\mathcal{E}_2$ 和 $\mathcal{E}_1$ 上的 m-投影重合（都是均匀的），然而知道其中任意两个变量几乎就能确定第三个变量。

只看变量两两关系的依赖性度量，比如相关系数，会完全遗漏这一点。

```{solution-end}
```

```{exercise}
:label: ip_ex_inverse_ot

{cite:t}`DupuyGalichon2014` 和 {cite:t}`GalichonSalanie2022` 从观测到的匹配表中估计匹配模型的参数。

本练习从观测到的运输表中估计一个传输问题的成本。

设起点位于单位区间上的点 $x_i$，终点位于点 $y_j$，设 $d_{ij} = \lvert x_i - y_j \rvert$，成本为 $C_{ij} = \lambda d_{ij}$，其中 $\lambda > 0$ 未知。

运输遵循 $\varepsilon = 1$ 的正则化方案；只有 $\lambda / \varepsilon$ 是可识别的。

分析师观测到从方案中独立抽取的 $N$ 次运输的计数 $N_{ij}$，归一化为各单元格上的概率分布 $\pi$。

1. 证明分布 $\pi_{ij} \propto \exp(a_i + b_j - \lambda d_{ij})$（对所有向量 $a$、$b$ 以及所有 $\lambda$）构成一个指数族，并且最大似然估计匹配观测到的行总计、列总计和平均距离。
2. 从均匀分布中抽取 $6$ 个起点和 $8$ 个终点，从狄利克雷分布中抽取总计，并生成一张 $\lambda = 4$ 时 $N = 2000$ 次运输的表。通过求出使具有观测行、列总计的正则化方案具有观测平均距离的那个值，来估计 $\lambda$。
3. 保持行总计和列总计固定，方案平均距离关于 $\lambda$ 的导数是每次运输的费舍信息的相反数。用它计算一个标准误差，并与 $300$ 张模拟表中估计值的标准差进行比较。
```

```{solution-start} ip_ex_inverse_ot
:class: dropdown
```

这是一种解法。

对第 1 部分，将单元格写作一对 $(i, j)$；那么 $\log \pi_{ij} = a \cdot e_i + b \cdot e_j - \lambda d_{ij}$ 减去一个归一化常数，其中 $e_i$ 和 $e_j$ 是指示向量。

这是一个充分统计量为 $(e_i, e_j, d_{ij})$、自然参数为 $(a, b, -\lambda)$ 的指数族。

由 {doc}`exponential_families` 中最大似然匹配矩的结果，估计值使模型的充分统计量均值等于其样本均值：行总计、列总计和平均距离。

对给定的 $\lambda$，辛克霍恩算法可以找到与总计匹配的 $a$ 和 $b$，所以我们通过一维求根来找到 $\lambda$。

第 3 部分中的导数是在选择 $a$ 和 $b$ 以匹配观测总计之后、每次运输的对数似然的二阶导数，所以 $N$ 乘以它的相反数就是表中的信息量。

在指数族中，给定参数处的二阶导数不依赖于数据，所以在估计值处，这个观测信息量等于费舍信息量。

```{code-cell} ipython3
rng_inv = np.random.default_rng(5)
m_s, n_s = 6, 8
x_o, y_d = np.sort(rng_inv.uniform(size=m_s)), np.sort(rng_inv.uniform(size=n_s))
d = np.abs(x_o[:, None] - y_d[None, :])
p_s, q_s = rng_inv.dirichlet(5 * np.ones(m_s)), rng_inv.dirichlet(5 * np.ones(n_s))
λ_true, N_ship = 4.0, 2000
π_true, _, _ = sinkhorn(λ_true * d, p_s, q_s, 1.0)


def estimate_λ(counts, h=1e-4):
    π_hat = counts / counts.sum()
    r_hat, c_hat = π_hat.sum(axis=1), π_hat.sum(axis=0)

    def excess_distance(λ):
        π_λ, _, _ = sinkhorn(λ * d, r_hat, c_hat, 1.0)
        return np.sum(π_λ * d) - np.sum(π_hat * d)

    λ_hat = brentq(excess_distance, 0.0, 30.0)
    info = -(excess_distance(λ_hat + h) - excess_distance(λ_hat - h)) / (2 * h)
    return λ_hat, 1 / np.sqrt(counts.sum() * info)


def draw_table():
    return rng_inv.multinomial(N_ship, π_true.ravel()).reshape(m_s, n_s)


λ_hat, se = estimate_λ(draw_table())
print(f"estimate {λ_hat:.3f}, standard error {se:.3f}")

estimates = np.array([estimate_λ(draw_table()) for _ in range(300)])
print(f"300 tables: mean estimate {estimates[:, 0].mean():.3f}, "
      f"standard deviation {estimates[:, 0].std():.3f}, "
      f"mean standard error {estimates[:, 1].mean():.3f}")
```

标准误差与模拟表中估计值的分布吻合。

```{solution-end}
```