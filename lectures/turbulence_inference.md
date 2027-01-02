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
  title: 经济动荡、收入不稳定性与间接推断
  headings:
    Overview: 概述
    Laissez-faire economy: 自由放任经济
    Laissez-faire economy::Workers: 工人
    Laissez-faire economy::Computation: 计算
    Laissez-faire economy::Artificial panels: 人工面板数据
    Gottschalk and Moffitt's decomposition: Gottschalk 和 Moffitt 的分解
    Gottschalk and Moffitt's decomposition::Definitions: 定义
    Gottschalk and Moffitt's decomposition::Decomposition as information projection: 作为信息投影的分解
    Ljungqvist and Sargent's check: Ljungqvist 和 Sargent 的检验
    Ljungqvist and Sargent's check::Histograms: 直方图
    Ljungqvist and Sargent's check::Where the distributions move: 分布移动的位置
    Ljungqvist and Sargent's check::Binding function: 约束函数
    Layoff rates and turbulence: 裁员率与动荡
    Covariance-structure model: 协方差结构模型
    Concluding remarks: 结语
    Exercises: 练习
---

(turbulence_inference)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 经济动荡、收入不稳定性与间接推断

```{contents} Contents
:depth: 2
```

## 概述

{cite:t}`LjungqvistSargent1998` 和 {cite:t}`LjungqvistSargent2008` 将欧洲 1980 年后持续高企的失业率归因于一种交互作用：失业福利与过去收入挂钩，以及他们所称的 **经济动荡**（即工作因裁员而终止时失去技能的风险）的增加之间的相互作用。

为了检验动荡加剧是否与美国收入数据相符，{cite:t}`LjungqvistSargent1998` 利用其模型的自由放任版本，在两种动荡水平下生成了人工收入面板数据。

他们将 {cite:t}`GottschalkMoffitt1994` 对 1970-78 年和 1979-87 年收入动态面板研究（PSID）中男性数据所采用的永久分量与暂时分量分解方法应用于这些面板数据，并将由此得到的直方图与 Gottschalk 和 Moffitt 的结果进行了比较。

{cite:t}`LjungqvistSargent2008` 在一个更丰富的模型中重复了这一检验，两个时间窗口的动荡参数分别为 $0.1$ 和 $0.2$。

{cite:t}`LjungqvistSargent1998` 得出结论："我们的动荡参数的增加使 Gottschalk-Moffitt 分解的两个分量的分布朝着观察到的方向扩散。"他们补充道：

> 同样值得注意的是，在我们图 14b 中，动荡程度更高时期收入变异性的增加，发生在比 Gottschalk 和 Moffitt 的研究结果更低的标准差水平上。在这方面，我们对 1980 年代经济动荡的参数化设定，未能达到美国所记录的变化程度。

在本讲座中，我们将他们的检验描述为信息投影的比较，并针对 {cite:t}`LjungqvistSargent1998` 的模型将其量化。

* Gottschalk 和 Moffitt 的分解是 {doc}`information_projections` 意义下的 m-投影，即将平衡面板中一名男性九年年收入对数的分布投影到高斯随机效应模型上。
* Ljungqvist 和 Sargent 的检验，比较了数据中男性平均值和标准差的直方图与其模型在两个动荡参数值下的直方图；这些直方图的二阶矩就是投影的参数。在该参数的每个取值处计算模型的投影，就得到了 {cite:t}`GourierouxMonfortRenault1993` 所称的约束函数，而选择使两个投影一致的参数，就是 {doc}`gallant_tauchen` 所描述的间接推断方法。
* 在将 1970-78 年的动荡参数固定为 Ljungqvist 和 Sargent 所用的值 $0.02$ 的情况下，无论 1979-87 年的参数取何值，自由放任模型都无法使永久方差的增幅达到 Gottschalk 和 Moffitt 测量值的约五分之一以上，也无法使暂时方差的增幅达到约 45% 以上。若两个参数都自由选取，上界约为三分之一和二分之一。
* 这些上界取决于技能的范围以及技能转移的速度。仅将范围扩大一倍，就能使动荡解释约 46% 的永久方差增幅，以及几乎全部的暂时方差增幅；若同时将转移概率也扩大一倍，则永久方差占比又回落到约五分之一。
* 裁员率的提高使 Gottschalk 和 Moffitt 的两个统计量朝着与动荡加剧相同的方向变化，并且在与 Gottschalk 和 Moffitt 样本规模相当的样本中，这两个统计量几乎无法区分这两种解释。
* {cite:t}`MoffittGottschalk2011` 的协方差结构模型，作为第二个辅助模型，将动荡所产生的收入不稳定性几乎完全归因于暂时分量，而 Gottschalk 和 Moffitt 的分解则将其中约一半归因于永久分量。

本讲座的结构如下。

* {ref}`ti_model_section` 描述了 {cite:t}`LjungqvistSargent1998` 的自由放任经济模型，并重现了他们的稳态统计量。
* {ref}`ti_gm_section` 将 Gottschalk 和 Moffitt 的分解描述为一种信息投影。
* {ref}`ti_check_section` 重现了 Ljungqvist 和 Sargent 的检验，并计算了约束函数。
* {ref}`ti_ident_section` 将动荡与更高的裁员率进行了比较。
* {ref}`ti_mg_section` 描述了第二个辅助模型。

本讲座建立在 {doc}`information_projections`、{doc}`gallant_tauchen` 和 {doc}`specification_tests` 的基础之上。

{doc}`divergence_measures` 研究了下文各投影所最小化的 Kullback-Leibler 散度，并衡量了两个分布需要相距多远，样本才能将它们区分开来。

{doc}`mccall_model` 和 {doc}`mccall_model_with_separation` 描述了更简单的搜索模型。

我们使用以下导入。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from collections import namedtuple
from scipy.stats import norm, chi2, ncx2
from scipy.optimize import minimize
```

(ti_model_section)=
## 自由放任经济

### 工人

{cite:t}`LjungqvistSargent1998` 研究了一个由风险中性的工人构成的连续统。

一个时期为两周。

每位工人在各时期之间以概率 $\alpha$死亡，并最大化 $E_t \sum_{i=0}^\infty \beta^i (1 - \alpha)^i y_{t+i}$，其中 $y_t$ 为扣除搜索负效用后的净收入。

新出生的工人以最低技能水平开始失业状态。

工人的技能 $h$ 取 $[1, 2]$ 区间内均匀分布的 21 个值之一。

一名在职工人获得收入 $w h$，其中 $w$ 为该工作每单位技能的工资。

每个时期开始时，在职工人以概率 $\lambda$ 被裁员。

未被裁员的工人以概率 $0.1$ 获得一个技能等级的提升，并保持工资 $w$，直至被裁员、主动离职或死亡。

失业工人的技能每期以概率 $0.2$ 下降一个等级，最低等级为吸收态。

失业工人以负效用 $c(s) = 0.5 s$ 选择搜索强度 $s \in [0, 1]$，并在下一期以概率 $\pi(s) = s^{0.3}$ 收到一份工资要约。

工资要约从均值为 $0.5$、方差为 $0.1$ 的正态分布中抽取，并截断至 $[0, 1]$。

Ljungqvist 和 Sargent 如下定义动荡：

> 经济动荡以裁员相关技能损失的均值和方差来定义。现在我们设定，新被裁员工人的技能分布服从正态分布的左半部分，范围从最低可能的技能水平开始，到该工人裁员前的技能水平结束。

他们通过取以 $0.5$ 为中心、限定在 $[0, 1]$ 内的正态分布的左半部分，将其拉伸覆盖从最低技能等级到工人裁员前所处等级的范围，并进行归一化，由此得到该分布。

该正态分布的方差用来衡量动荡程度；我们称之为 **动荡参数**。

当动荡参数为零时，被裁员工人保持其裁员前所持有的技能水平。

设 $\mu_e(h, h')$、$\mu_u(h, h')$ 和 $\mu_l(h, h')$ 分别为在职工人、失业工人以及刚被裁员工人的技能转移概率。

自由放任经济中没有失业福利，也没有税收。

技能为 $h$ 的工人持有或被提供工资为 $w$ 的工作时的价值 $V(w, h)$，以及失业工人的价值 $V_u(h)$，满足

$$
V(w, h) = \max \left\{ w h + (1 - \alpha)\beta \left[ (1 - \lambda) \sum_{h'} \mu_e(h, h') V(w, h') + \lambda \sum_{h'} \mu_l(h, h') V_u(h') \right], \; V_u(h) \right\}
$$

以及

$$
V_u(h) = \max_{s \in [0, 1]} \left\{ -c(s) + (1 - \alpha)\beta \sum_{h'} \mu_u(h, h') \left[ (1 - \pi(s)) V_u(h') + \pi(s) \int V(w, h') \, dF(w) \right] \right\} .
$$

$V(w, h)$ 中最大化算子的第二个变量，代表拒绝该要约或主动离职的选择权。

设 $G(h) = (1 - \alpha)\beta \sum_{h'} \mu_u(h, h') [\int V(w, h') \, dF(w) - V_u(h')]$ 为一份要约带来的预期收益。

对搜索强度的一阶条件给出 $s(h) = \min\{1, (0.6 \, G(h))^{1/0.7}\}$。

在自由放任经济中，此上界是紧的约束，正如 Ljungqvist 和 Sargent 所报告的那样，每个技能水平上都有 $s(h) = 1$。

Ljungqvist 和 Sargent 设定 $\beta = 0.9985$，对应年利率 4%；$\alpha = 0.0009$，对应预期工作年限 42.7 年；$\lambda = 0.009$，对应裁员前预期就业时长 4.3 年。

### 计算

函数 `create_model` 存储基本参数。

其参数 `h_max`、`up` 和 `down` 设定了技能范围以及技能获得与损失的概率，我们将在一个练习中改变这些参数。

```{code-cell} ipython3
Model = namedtuple("Model", ("β", "α", "λ", "turbulence", "h_grid", "w_grid",
                             "f_w", "μ_e", "μ_u", "μ_l"))


def layoff_matrix(n_h, turbulence):
    """Skill transitions at a layoff: the left half of a normal distribution
    centered on 0.5, stretched over the skill levels up to the current one."""
    μ_l = np.eye(n_h)
    if turbulence > 0:
        for j in range(1, n_h):
            x = 0.5 * np.arange(j + 1) / j
            weights = np.exp(-(x - 0.5)**2 / (2 * turbulence))
            μ_l[j] = 0.0
            μ_l[j, :j + 1] = weights / weights.sum()
    return μ_l


def create_model(turbulence=0.0, β=0.9985, α=0.0009, λ=0.009,
                 h_max=2.0, up=0.1, down=0.2, n_h=21, n_w=101):
    h_grid = np.linspace(1, h_max, n_h)
    w_grid = np.linspace(0, 1, n_w)
    pdf = norm.pdf(w_grid, 0.5, np.sqrt(0.1))
    μ_e = np.eye(n_h) * (1 - up)
    μ_e[np.arange(n_h - 1), np.arange(1, n_h)] = up
    μ_e[-1, -1] = 1.0
    μ_u = np.eye(n_h) * (1 - down)
    μ_u[np.arange(1, n_h), np.arange(n_h - 1)] = down
    μ_u[0, 0] = 1.0
    return Model(β, α, λ, turbulence, h_grid, w_grid, pdf / pdf.sum(),
                 μ_e, μ_u, layoff_matrix(n_h, turbulence))
```

下图展示了对于一名曾处于最高技能水平的工人，在裁员后的技能分布情况，对应 Ljungqvist 和 Sargent 用来表示 1970-78 年和 1979-87 年的两个动荡参数值。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Skill after a layoff from the top level
    name: fig-ti-layoff
---
fig, ax = plt.subplots()
for v in (0.02, 0.04):
    m = create_model(turbulence=v)
    ax.plot(m.h_grid, m.μ_l[-1], "o-", label=f"turbulence parameter {v}")
ax.set_xlabel("skill after the layoff")
ax.set_ylabel("probability")
ax.legend()
plt.show()
```

我们通过值迭代求解贝尔曼方程，并返回接受决策和搜索强度。

```{code-cell} ipython3
def solve_model(m, tol=1e-9, max_iter=100_000):
    δ = (1 - m.α) * m.β
    earnings = np.outer(m.w_grid, m.h_grid)
    V = np.zeros_like(earnings)
    V_u = np.zeros(len(m.h_grid))
    for _ in range(max_iter):
        W = earnings + δ * ((1 - m.λ) * V @ m.μ_e.T
                            + m.λ * (m.μ_l @ V_u)[None, :])
        V_new = np.maximum(W, V_u[None, :])
        gain = δ * m.μ_u @ (m.f_w @ V - V_u)
        s = np.clip((0.6 * np.maximum(gain, 0))**(1 / 0.7), 0, 1)
        V_u_new = -0.5 * s + δ * m.μ_u @ V_u + s**0.3 * gain
        error = max(np.abs(V_new - V).max(), np.abs(V_u_new - V_u).max())
        V, V_u = V_new, V_u_new
        if error < tol:
            break
    accept = W >= V_u[None, :]          # accept[w, h]
    return accept, s
```

下一个函数计算工人在就业状态、工资和技能上的平稳分布，新出生的工人替代死亡的工人。

由此我们计算失业率、平均失业持续时长，以及在职工人的平均收入，Ljungqvist 和 Sargent 称之为平均生产率。

```{code-cell} ipython3
def steady_state(m, accept, s, tol=1e-12, max_iter=200_000):
    n_w, n_h = len(m.w_grid), len(m.h_grid)
    E, U = np.zeros((n_w, n_h)), np.zeros(n_h)
    U[0] = 1.0
    survive = 1 - m.α
    for _ in range(max_iter):
        E_kept = survive * (1 - m.λ) * E @ m.μ_e
        quits = np.where(accept, 0.0, E_kept).sum(axis=0)
        laid_off = survive * m.λ * E.sum(axis=0) @ m.μ_l
        offers = survive * (U * s**0.3) @ m.μ_u
        hires = np.outer(m.f_w, offers) * accept
        E_new = np.where(accept, E_kept, 0.0) + hires
        U_new = survive * U @ m.μ_u - hires.sum(axis=0) + quits + laid_off
        U_new[0] += m.α
        error = np.abs(E_new - E).max() + np.abs(U_new - U).max()
        E, U = E_new, U_new
        if error < tol:
            break
    inflow = quits.sum() + laid_off.sum() + m.α
    earnings = np.outer(m.w_grid, m.h_grid)
    return {"unemployment rate": U.sum(),
            "duration (weeks)": 2 * U.sum() / inflow,
            "average productivity": (E * earnings).sum() / E.sum()}
```

{cite:t}`LjungqvistSargent1998` 的表 5 在四个动荡参数值下报告了这些统计量，适用于自由放任经济：失业率分别为 6.28%、5.81%、5.77% 和 5.73%；平均持续时长分别为 11.8、10.6、10.6 和 10.7 周；平均生产率分别为 1.659、1.552、1.520 和 1.496。

```{code-cell} ipython3
print("turbulence   unemployment   duration   productivity   search intensity")
for v in (0.0, 0.02, 0.03, 0.04):
    m = create_model(turbulence=v)
    accept, s = solve_model(m)
    stats = steady_state(m, accept, s)
    print(f"{v:9.2f} {100 * stats['unemployment rate']:12.2f}% "
          f"{stats['duration (weeks)']:10.1f} {stats['average productivity']:13.3f}"
          f"        {s.min():.2f} to {s.max():.2f}")
```

我们的计算结果与他们的表格相符，失业率误差在 0.11 个百分点以内，持续时长误差在 0.2 周以内，生产率误差在 0.002 单位以内，且每个技能水平的搜索强度均等于一。

在自由放任经济中，动荡会降低生产率，因为被裁员的工人会失去技能，而它对失业率几乎没有影响。

{cite:t}`LjungqvistSargent1998` 的福利国家模型中，福利与过去收入挂钩，其反应则截然不同：当动荡参数从 0 升至 0.04 时，其失业率从 6.95% 升至 14.87%。

### 人工面板数据

{cite:t}`LjungqvistSargent1998` 描述了他们如何生成面板数据：

> 对于自由放任经济，我们为两个不同的子时期生成了长度为 9 年、包含 10,000 个个体的人工面板数据：相对平静的经济时期和动荡程度更高的时期，分别对应表 5 中的方差 0.02 和 0.04。前者旨在代表 Gottschalk-Moffitt 研究中 1970-78 年的时期，而后者面板数据则对应 1979-87 年的时期。对于这两个面板数据，我们都采用在劳动力市场中工作了 20 年的工人的均衡分布作为初始条件。

我们通过模拟新出生的工人工作 20 年（以其存活为条件）来生成这样的初始条件。

下面的函数记录两周的收入、就业状态、裁员情况以及技能水平。

```{code-cell} ipython3
def draw_next(cum_rows, rows, u):
    """Draw the next state for each worker from rows of cumulative probabilities."""
    return (u[:, None] > cum_rows[rows]).sum(axis=1)


def simulate_workers(m, accept, s, N, T, T_burn, seed=0):
    rng = np.random.default_rng(seed)
    cum_e, cum_u, cum_l = (np.cumsum(μ, axis=1) for μ in (m.μ_e, m.μ_u, m.μ_l))
    cum_w = np.cumsum(m.f_w)
    n_w = len(m.w_grid)
    emp, wi, hj = np.zeros(N, bool), np.zeros(N, int), np.zeros(N, int)
    record = {"earn": np.zeros((N, T)), "emp": np.zeros((N, T), bool),
              "laid": np.zeros((N, T), bool), "h": np.zeros((N, T), int)}
    for t in range(T_burn + T):
        u = rng.random((N, 4))
        new_emp, new_wi, new_hj = emp.copy(), wi.copy(), hj.copy()
        laid = emp & (u[:, 0] < m.λ)
        kept = emp & ~laid
        new_hj[laid] = draw_next(cum_l, hj[laid], u[laid, 1])
        new_emp[laid] = False
        new_hj[kept] = draw_next(cum_e, hj[kept], u[kept, 1])
        new_emp[kept & ~accept[wi, new_hj]] = False          # quits
        idle = ~emp
        new_hj[idle] = draw_next(cum_u, hj[idle], u[idle, 1])
        offer = np.minimum((u[:, 2][:, None] > cum_w).sum(axis=1), n_w - 1)
        hired = idle & (u[:, 3] < s[hj]**0.3) & accept[offer, new_hj]
        new_emp[hired], new_wi[hired] = True, offer[hired]
        emp, wi, hj = new_emp, new_wi, new_hj
        if t >= T_burn:
            k = t - T_burn
            record["earn"][:, k] = np.where(emp, m.w_grid[wi] * m.h_grid[hj], 0.0)
            record["emp"][:, k], record["laid"][:, k], record["h"][:, k] = emp, laid, hj
    return record


def log_annual_earnings(record, years=9):
    """Log annual earnings with year means removed, for workers with
    positive earnings in every year."""
    annual = record["earn"].reshape(len(record["earn"]), years, 26).sum(axis=2)
    positive = (annual > 0).all(axis=1)
    y = np.log(annual[positive])
    return y - y.mean(axis=0), positive.mean()


def artificial_panel(turbulence, N=10_000, seed=0, **kwargs):
    m = create_model(turbulence=turbulence, **kwargs)
    record = simulate_workers(m, *solve_model(m), N=N, T=9 * 26,
                              T_burn=20 * 26, seed=seed)
    return log_annual_earnings(record)
```

Gottschalk 和 Moffitt 在分解对数收入之前，先去除了一个共同的年龄效应。

人工面板数据中的所有工人经验年限相同，因此我们只需去除每年对数收入的均值。

全年失业的工人没有对数收入，我们将其剔除，这部分约占面板数据的四分之一个百分点。

(ti_gm_section)=
## Gottschalk 和 Moffitt 的分解

### 定义

{cite:t}`GottschalkMoffitt1994` 研究了 PSID 中年龄在 20 到 59 岁之间、为户主且非学生、且工资薪金收入为正的白人男性。

他们对年龄-教育-年份单元格内收入分布的最高和最低 1% 进行了截尾处理。

他们对实际年收入的对数分别针对 1970-78 年和 1979-87 年回归到年龄的四次多项式上，并将男性 $i$ 在年份 $t$ 的残差 $y_{it}$ 分解为 $y_{it} = \mu_i + \nu_{it}$。

他们取男性 $i$ 在窗口内出现的 $T_i$ 年中 $y_{it}$ 的平均值 $\bar y_i$ 作为永久分量，而取偏离 $y_{it} - \bar y_i$ 作为暂时分量。

他们的附录给出了公式

$$
\sigma^2_\nu = \frac{1}{N} \sum_{i=1}^N \frac{1}{T_i - 1} \sum_{t=1}^{T_i} (y_{it} - \bar y_i)^2 ,
\qquad
\sigma^2_\mu = \frac{1}{N - 1} \sum_{i=1}^N (\bar y_i - \bar y)^2 - \frac{\sigma^2_\nu}{\bar T} ,
$$ (ti_gm)

其中 $\bar y$ 为所有男性和所有年份上 $y_{it}$ 的均值，$\bar T$ 为 $T_i$ 的平均值。

暂时方差 $\sigma^2_\nu$ 是各男性自身收入围绕其平均值的方差的平均值。

永久方差 $\sigma^2_\mu$ 是各男性平均值的方差，减去该方差中由暂时分量贡献的部分。

他们的表 1 报告称，永久方差从 1970-78 年的 $0.201$ 升至 1979-87 年的 $0.284$，暂时方差从 $0.104$ 升至 $0.148$。

他们写道："收入分布扩大的整整三分之一，来源于收入不稳定性的上升。"

函数 `gm_decomposition` 计算公式 {eq}`ti_gm`，函数 `trim` 剔除每年对数收入的最高和最低 1%，这会使面板数据变为非平衡面板。

```{code-cell} ipython3
gm_data = {"1970-78": np.array([0.201, 0.104]),
           "1979-87": np.array([0.284, 0.148])}
gm_change = gm_data["1979-87"] - gm_data["1970-78"]


def gm_decomposition(y, keep=None):
    """Permanent and transitory variances, formulas (ti_gm); keep marks the
    years in which each man appears."""
    if keep is None:
        keep = np.ones(y.shape, bool)
    T_i = keep.sum(axis=1)
    y_bar_i = np.where(keep, y, 0).sum(axis=1) / T_i
    σ2_ν = (np.where(keep, (y - y_bar_i[:, None])**2, 0).sum(axis=1)
            / (T_i - 1)).mean()
    σ2_μ = ((y_bar_i - y[keep].mean())**2).sum() / (len(y) - 1) - σ2_ν / T_i.mean()
    return np.array([σ2_μ, σ2_ν])


def trim(y, q=0.01):
    """Drop the top and bottom fraction q of each year's log earnings, remove
    the year means again, and keep the men who remain in at least two years."""
    lo, hi = np.quantile(y, [q, 1 - q], axis=0)
    keep = (y >= lo) & (y <= hi)
    y = y - np.where(keep, y, 0).sum(axis=0) / keep.sum(axis=0)
    two_years = keep.sum(axis=1) >= 2
    return y[two_years], keep[two_years]
```

### 作为信息投影的分解

设 $y_i = (y_{i1}, \ldots, y_{iT})$ 为某男性在 $T$ 年窗口内的对数收入向量，并假设每位男性在窗口的每一年都出现，如同在平衡面板中那样。

**随机效应模型** 认为 $y_{it} = m + a_i + e_{it}$，其中 $a_i \sim N(0, \sigma^2_\mu)$，而 $e_{it} \sim N(0, \sigma^2_\nu)$ 彼此独立且随时间独立。

在该模型下，$y_i$ 服从正态分布，均值为 $m \mathbf{1}$，协方差矩阵为 $\sigma^2_\mu \mathbf{1}\mathbf{1}^\top + \sigma^2_\nu I$，其中 $\mathbf{1}$ 为全 1 向量。

该协方差矩阵的逆是 $I$ 和 $\mathbf{1}\mathbf{1}^\top$ 的线性组合，因此随机效应模型是一个指数族。

它的充分统计量是平均值 $\bar y_i$、其平方 $\bar y_i^2$，以及组内平方和 $W_i = \sum_t (y_{it} - \bar y_i)^2$。

按照 {doc}`approximation_errors` 的记号，$T \bar y_i^2$ 是某男性收入在零频率处的周期图，而由帕塞瓦尔恒等式，$W_i$ 是其余 $T - 1$ 个傅里叶频率 $2\pi j / T$ 处周期图纵坐标值之和。

该模型的收入分布是离散的，因此其与每个正态分布之间的 KL 散度均为无穷大，正如 {doc}`information_projections` 中所指出的那样。

{prf:ref}`ip_thm_m_projection` 的证明改为适用于交叉熵 $-E[\log q_\theta(y_i)]$，当 $y_i$ 具有密度时，交叉熵与 KL 散度之差为 $y_i$ 的熵。

对于在每年均值相同、且协方差矩阵非奇异且其对角线外元素平均值非负的 $y_i$ 的任意分布，使交叉熵最小化的参数会匹配充分统计量的期望值，从而设定 $m = E[\bar y_i]$ 以及

$$
E[W_i] = (T - 1) \sigma^2_\nu ,
\qquad
T \operatorname{Var}(\bar y_i) = T \sigma^2_\mu + \sigma^2_\nu .
$$

求解得到 $\sigma^2_\nu = E[W_i]/(T - 1)$ 以及 $\sigma^2_\mu = \operatorname{Var}(\bar y_i) - \sigma^2_\nu / T$。

我们称该最小化器为 $y_i$ 的分布投影到随机效应模型上的 m-投影。

该投影使 $\sigma^2_\nu$ 等于非零傅里叶频率处的平均期望周期图值，而对于均值为零的 $y_i$（如我们按年去均值后的面板数据），使 $T\sigma^2_\mu + \sigma^2_\nu$ 等于零频率处的期望周期图值。

*对于平衡面板，Gottschalk 和 Moffitt 的永久方差和暂时方差正是男性收入分布投影到随机效应模型上的 m-投影参数*：公式 {eq}`ti_gm` 正是上述表达式中用男性样本代替总体，仅在平均值的方差中使用除数 $N - 1$ 有所不同。

无论随机效应模型是否描述了数据，该投影都是良定义的。

Gottschalk 和 Moffitt 报告了相邻暂时分量之间的相关系数分别为 0.14 和 0.18，并得出结论认为这些分量"基本不相关"。

在随机效应模型下，相邻偏差 $y_{it} - \bar y_i$ 之间的相关系数为 $-1/(T - 1)$，当 $T = 9$ 时为 $-0.125$。

因此，Gottschalk 和 Moffitt 的相关系数比序列不相关的暂时分量所产生的相关系数高出约 $0.3$。

正态分布的交叉熵仅通过 $y_i$ 的均值和协方差矩阵 $S$ 依赖于其分布，因此我们可以通过最小化 $N(0, S)$ 与随机效应模型之间的 KL 散度来计算该投影。

该投影的参数是 $S$ 的线性函数：

$$
\sigma^2_\nu = \frac{\operatorname{tr} S - \mathbf{1}^\top S \mathbf{1} / T}{T - 1} ,
\qquad
\sigma^2_\mu = \frac{\mathbf{1}^\top S \mathbf{1}}{T^2} - \frac{\sigma^2_\nu}{T} .
$$

{ref}`ti_ex_projection` 推导了这些公式。

所以，如果对数收入是两个独立分量之和，那么该和的投影就是两个分量投影之和。

随机效应协方差矩阵及其逆都位于由 $I$ 和 $\mathbf{1}\mathbf{1}^\top$ 张成的同一线性空间中。

充分统计量是形如 $y_i^\top A y_i$ 的二次型，其中 $A$ 属于该空间，因此匹配其期望值会使 $S - \Sigma$ 在迹内积意义下与该空间正交。

由于 $\Sigma$ 位于该空间中，m-投影与 $S$ 向该空间的最小二乘投影一致，该投影使 $\sigma^2_\mu$ 等于 $S$ 的对角线外元素平均值，使 $\sigma^2_\mu + \sigma^2_\nu$ 等于对角线元素平均值。

协方差矩阵的线性空间本身并不能使这两种投影一致：对称 Toeplitz 矩阵（包括平稳过程的协方差矩阵）构成一个不包含其逆矩阵的线性空间，这两种向其投影的方式结果不同。

下面的代码对一个人工面板数据检验了这两种刻画方式以及周期图恒等式。

```{code-cell} ipython3
def random_effects_cov(θ, T=9):
    σ2_μ, σ2_ν = θ
    return σ2_μ * np.ones((T, T)) + σ2_ν * np.eye(T)


def gaussian_kl(S, Σ):
    """KL divergence of N(0, S) from N(0, Σ)."""
    M = np.linalg.solve(Σ, S)
    sign, logdet = np.linalg.slogdet(M)
    return 0.5 * (np.trace(M) - len(S) - logdet) if sign > 0 else np.inf


def euclidean(S, Σ):
    """Sum of squared differences of the distinct elements of S and Σ."""
    upper = np.triu_indices(len(S))
    return np.sum((S[upper] - Σ[upper])**2)


y02, kept = artificial_panel(0.02)
S = np.cov(y02.T)
for name, distance in (("KL", gaussian_kl), ("least squares", euclidean)):
    res = minimize(lambda p: distance(S, random_effects_cov(np.exp(p))),
                   np.log([0.02, 0.05]), method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14})
    print(f"{name:14} projection: {np.round(np.exp(res.x), 5)}")
print(f"formulas (ti_gm):         {np.round(gm_decomposition(y02), 5)}")
print(f"fraction of workers kept: {kept:.4f}")

T = y02.shape[1]
periodogram = np.abs(np.fft.fft(y02, axis=1))**2 / T
W = ((y02 - y02.mean(axis=1, keepdims=True))**2).sum(axis=1)
print("largest Parseval discrepancies:",
      np.abs(periodogram[:, 0] - T * y02.mean(axis=1)**2).max(),
      np.abs(periodogram[:, 1:].sum(axis=1) - W).max())
```

对于具有谱密度 $f$ 的平稳过程，按照 {doc}`approximation_errors` 的约定，$S$ 中的公式给出

$$
\sigma^2_\mu = \frac{1}{2\pi} \int_{-\pi}^{\pi} f(\omega) \, \frac{K_T(\omega) - 1}{T - 1} \, d\omega ,
\qquad
\sigma^2_\nu = \frac{1}{2\pi} \int_{-\pi}^{\pi} f(\omega) \, \frac{T - K_T(\omega)}{T - 1} \, d\omega ,
$$ (ti_fejer)

其中 $K_T(\omega) = \sin^2(T\omega/2) / (T \sin^2(\omega/2))$ 为 Fejér 核，即由 $T$ 个 1 构成的序列在频率 $\omega$ 处的周期图；零频率处的期望周期图为 $\frac{1}{2\pi}\int_{-\pi}^{\pi} f(\omega) K_T(\omega) \, d\omega$。

$\sigma^2_\mu$ 中 $f$ 的权重在零频率处等于一，且积分为零，因此 $\sigma^2_\mu$ 衡量的是谱密度在零频率附近相对于其平均值的超出部分。

当 $T = 9$ 时，Fejér 核约十分之九的权重集中在频率 $|\omega| < 2\pi/T$ 处。

让我们针对两个自回归过程检验公式 {eq}`ti_fejer` 与 $S$ 中公式的一致性。

```{code-cell} ipython3
n_grid = 2**14
ω = 2 * np.pi * (np.arange(n_grid) + 0.5) / n_grid - np.pi
K = np.sin(T * ω / 2)**2 / (T * np.sin(ω / 2)**2)
for ρ in (0.7, -0.4):
    f = 1 / np.abs(1 - ρ * np.exp(-1j * ω))**2
    lags = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    S_ar = ρ**lags / (1 - ρ**2)
    σ2_ν = (np.trace(S_ar) - S_ar.sum() / T) / (T - 1)
    print(f"ρ = {ρ:4}: Fejér form {np.mean(f * (K - 1)) / (T - 1):.6f}, "
          f"{np.mean(f * (T - K)) / (T - 1):.6f};  "
          f"formulas in S {S_ar.sum() / T**2 - σ2_ν / T:.6f}, {σ2_ν:.6f}")
print(f"share of the Fejér kernel's weight at |ω| < 2π/T: "
      f"{np.mean(K * (np.abs(ω) < 2 * np.pi / T)):.3f}")
```

对于负自相关过程，公式给出负的 $\sigma^2_\mu$，因为其谱密度在零频率附近低于其平均值；它在随机效应模型上的 m-投影落在边界 $\sigma^2_\mu = 0$ 上。

投影关于 $S$ 的线性性，使得即便模型和数据在水平上存在差异，比较两个窗口之间的变化仍是合理的。

模型中的工人在进入劳动力市场时是完全相同的，模型也没有测量误差，因此其永久方差和暂时方差远低于 Gottschalk 和 Moffitt 的数值。

假设数据的对数收入是模型所描述的一个分量与一个独立分量之和，而后者的协方差矩阵在两个窗口中相同。

那么数据投影从 1970-78 年到 1979-87 年的变化，就等于模型所描述分量投影的变化。

汉森和萨金特在 {doc}`approximation_errors` 中的理想季节调整采用了相同的策略：它将省略了数据某一特征的模型，仅在该省略特征消失的地方与数据进行比较。

在那里，比较使用的是季节频带之外的频率；而这里，比较使用的是两个窗口之间的变化。

Gottschalk 和 Moffitt 的证据对暂时方差的维持性假设的支持程度，高于对永久方差的支持程度。

测量误差会抬高他们的暂时方差，而他们写道："问题在于这种偏差是否随时间发生了变化。我们没有发现有证据表明它发生了变化。"

他们写道："技能'价格'的上升，可能是永久工资离散度变化的一个合理解释"，而 Ljungqvist 和 Sargent 的工人在事前是完全相同的，因此他们的模型中不存在任何在进入时就固定的、价格可能上升的教育或其他特征。

(ti_check_section)=
## Ljungqvist 和 Sargent 的检验

### 直方图

{cite:t}`LjungqvistSargent1998` 使用 Gottschalk 和 Moffitt 的证据"一部分用来启发，一部分用来检验我们的模型"。

他们的检验比较了男性平均值 $\bar y_i$ 的直方图以及其围绕这些平均值的标准差的直方图。

下图将 Gottschalk 和 Moffitt 的直方图（我们从其图 2 和图 4 中近似读取）绘制在我们针对动荡参数 $0.02$ 和 $0.04$ 的人工面板数据直方图之上。

```{code-cell} ipython3
y04, _ = artificial_panel(0.04)

gm_fig2_bins = np.arange(-1.75, 1.01, 0.25)
gm_fig2 = {"1970-78": [0.7, 0.4, 1.1, 2.9, 5.6, 11.3, 16.9, 21.5, 23.2, 10.9, 4.1, 1.3],
           "1979-87": [1.1, 1.05, 1.95, 3.05, 6.2, 10.4, 15.1, 19.7, 18.7, 13.95,
                       6.4, 2.0]}
gm_fig4_bins = np.arange(0.1, 1.21, 0.1)
gm_fig4 = {"1970-78": [42.4, 22.8, 12.6, 8.1, 6.05, 2.55, 1.65, 1.15, 1.0, 0.75,
                       0.25, 0.45],
           "1979-87": [36.4, 22.25, 12.75, 7.8, 6.3, 4.45, 3.05, 2.3, 1.4, 0.7,
                       0.9, 1.15]}


def percent_histogram(x, centers):
    width = centers[1] - centers[0]
    edges = np.append(centers - width / 2, centers[-1] + width / 2)
    return 100 * np.histogram(np.clip(x, edges[0], edges[-1] - 1e-9), edges)[0] / len(x)


model_mean_bins = np.arange(-0.5, 0.51, 0.1)
model_sd_bins = np.arange(0.1, 0.71, 0.1)
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Earnings histograms in the PSID and the model
    name: fig-ti-histograms
---
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, bins, data, title in ((axes[0, 0], gm_fig2_bins, gm_fig2, "PSID, average"),
                              (axes[0, 1], gm_fig4_bins, gm_fig4,
                               "PSID, standard deviation")):
    width = bins[1] - bins[0]
    ax.bar(bins - width / 5, data["1970-78"], width=0.4 * width, label="1970–78")
    ax.bar(bins + width / 5, data["1979-87"], width=0.4 * width, label="1979–87")
    ax.set_title(title)
    ax.set_ylabel("percent")
    ax.legend()

for ax, bins, stat, title in (
        (axes[1, 0], model_mean_bins, lambda y: y.mean(axis=1), "model, average"),
        (axes[1, 1], model_sd_bins, lambda y: y.std(axis=1, ddof=1),
         "model, standard deviation")):
    width = bins[1] - bins[0]
    for shift, y, label in ((-1, y02, "turbulence 0.02"), (1, y04, "turbulence 0.04")):
        ax.bar(bins + shift * width / 5, percent_histogram(stat(y), bins),
               width=0.4 * width, label=label)
    ax.set_title(title)
    ax.set_ylabel("percent")
    ax.legend()
plt.tight_layout()
plt.show()
```

{cite:t}`LjungqvistSargent1998` 的图 14 绘制了他们自己面板数据的相同直方图。

我们近似地读取其柱状图的高度，并与我们的结果进行比较。

```{code-cell} ipython3
ls_fig14 = {"average": {0.02: [0.5, 1.7, 3.9, 9.0, 16.2, 27.0, 29.7, 10.8, 1.2, 0, 0],
                        0.04: [0.8, 2.3, 5.3, 10.9, 15.0, 22.2, 25.3, 15.0, 3.4, 0, 0]},
            "standard deviation": {0.02: [44.8, 33.2, 14.5, 4.8, 1.9, 0.4, 0.3],
                                   0.04: [38.4, 35.3, 17.5, 5.3, 2.1, 0.7, 0.3]}}
for v, y in ((0.02, y02), (0.04, y04)):
    gaps = [np.abs(percent_histogram(y.mean(axis=1), model_mean_bins)
                   - ls_fig14["average"][v]).max(),
            np.abs(percent_histogram(y.std(axis=1, ddof=1), model_sd_bins)
                   - ls_fig14["standard deviation"][v]).max()]
    print(f"turbulence {v}: largest gaps from their Figure 14, in percentage points, "
          f"{gaps[0]:.1f} (averages) and {gaps[1]:.1f} (standard deviations)")
```

我们的直方图在每个区间内都与其结果相差不超过约一个百分点。

将动荡参数从 $0.02$ 提高到 $0.04$，使两个分布都朝着 Gottschalk 和 Moffitt 所发现的方向扩散。

Ljungqvist 和 Sargent 指出，模型的平均值分布所跨越的范围小于数据的范围，因为他们的工人在事前是完全相同的，而且模型标准差的增加发生在比数据更低的标准差水平上。

### 分布移动的位置

Ljungqvist 和 Sargent 的第二条评论，涉及的是两个时期之间概率质量移动到了何处，而不仅仅是分布扩散了多远。

最优传输描述了这样的移动。

对于实数轴上的分布，以及一个作为移动距离凸函数的移动代价，将一个分布变为另一个分布的最便宜方式是将分位数配对，正如 {doc}`exponential_families` 的 {ref}`ef_wasserstein_section` 中所述：第一个分布在 $u$-分位数处的质量，移动到第二个分布的 $u$-分位数处。

**位移** $s(u) = G^{-1}(u) - F^{-1}(u)$（其中 $F$ 和 $G$ 分别为两个时期的累积分布函数）记录了该质量移动的距离。

位移比较的是两个分布，而不是同一批男性在两个时期的情况，因此它描述的是分位数如何移动，而不是任何一位男性的收入如何变化。

我们针对 Gottschalk 和 Moffitt 的直方图（将每个柱状条内的男性均匀分散）以及动荡参数为 $0.02$ 和 $0.04$ 的人工面板数据，计算男性标准差分布的位移。

```{code-cell} ipython3
def histogram_quantiles(percents, centers, u):
    """Quantiles of a histogram whose mass is spread uniformly within each bar."""
    width = centers[1] - centers[0]
    edges = np.append(centers - width / 2, centers[-1] + width / 2)
    cdf = np.concatenate([[0.0], np.cumsum(percents) / np.sum(percents)])
    return np.interp(u, cdf, edges)


u_grid = np.linspace(0.0005, 0.9995, 1000)
shift_data = (histogram_quantiles(gm_fig4["1979-87"], gm_fig4_bins, u_grid)
              - histogram_quantiles(gm_fig4["1970-78"], gm_fig4_bins, u_grid))
sd02, sd04 = y02.std(axis=1, ddof=1), y04.std(axis=1, ddof=1)
shift_model = np.quantile(sd04, u_grid) - np.quantile(sd02, u_grid)

print(" quantile   PSID shift   model shift")
for u in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
    k = np.argmin(np.abs(u_grid - u))
    print(f"   {u:4.2f}      {shift_data[k]:+.3f}       {shift_model[k]:+.3f}")
print(f"smallest shift: PSID {shift_data.min():+.4f}, model {shift_model.min():+.4f}")
print(f"average shift: PSID {shift_data.mean():.4f}, model {shift_model.mean():.4f}")
print(f"men's averages in the model at turbulence 0.02 range from "
      f"{y02.mean(axis=1).min():.2f} to {y02.mean(axis=1).max():.2f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Quantile shifts of men's standard deviations
    name: fig-ti-shifts
---
keep = u_grid <= 0.95
fig, ax = plt.subplots()
ax.plot(u_grid[keep], shift_data[keep], lw=2, label="PSID, 1970–78 to 1979–87")
ax.plot(u_grid[keep], shift_model[keep], lw=2, label="model, turbulence 0.02 to 0.04")
ax.axhline(0, color="0.7", lw=0.8)
ax.set_xlabel("quantile $u$")
ax.set_ylabel("shift $s(u)$")
ax.legend()
plt.show()
```

图中数据止于第 95 百分位数，因为在此之上，PSID 分位数会取决于我们如何在最后几个人数稀少的区间内分散男性数据。

在 PSID 中，位移随分位数增大而增大，从第 10 百分位数处的 $0.004$ 增加到第 90 百分位数处的 $0.126$：标准差分布的较高分位数上升幅度远大于较低分位数，而后者变化很小。

在模型中，第 10 到第 95 百分位数处的位移都介于约 $0.01$ 和 $0.02$ 之间：动荡使标准差分布的每个分位数都大致提高相同的幅度。

在约第 37 百分位数以下，模型的位移超过了数据的位移，而在第 90 和第 95 百分位数处，数据的位移是模型位移的八倍以上。

这正是对 Ljungqvist 和 Sargent 评论的一个定量版本。

对各分位数取平均后，该位移等于标准差均值的变化，PSID 中为 $0.043$，模型中为 $0.014$。

由于 PSID 位移处处非负，$0.043$ 也是 PSID 两个时期分布之间的 1-Wasserstein 距离；而位移的形状则揭示了质量移动到了何处。

在此处，通过 KL 散度来比较这些直方图将会失败。

在我们动荡参数为 $0.02$ 的面板数据中，男性平均值的范围是 $-0.84$ 到 $0.29$，而 Gottschalk 和 Moffitt 关于 1970-78 年的直方图显示，约 2% 的男性低于 $-1.1$，约 5% 高于 $0.6$。

因此，数据的平均值分布与模型分布之间的 KL 散度为无穷大，而传输距离则保持有限。

Gottschalk 和 Moffitt 的分解通过比较二阶矩（即投影到随机效应模型上的参数）避免了这个问题。

### 约束函数

动荡参数为 $v$ 时模型收入的 Gottschalk 和 Moffitt 分解，是一对数值 $b(v) = (\sigma^2_\mu(v), \sigma^2_\nu(v))$，即模型收入分布投影到随机效应模型上的 m-投影参数。

{cite:t}`GourierouxMonfortRenault1993` 称映射 $v \mapsto b(v)$ 为 **约束函数**；{doc}`gallant_tauchen` 将其记为 $\theta^0(\rho)$。

Ljungqvist 和 Sargent 计算了 $0.02$ 和 $0.04$ 两个取值下 $\bar y_i$ 以及男性标准差的分布，其二阶矩确定了 $b(0.02)$ 和 $b(0.04)$，并将其与 1970-78 年和 1979-87 年数据中的分布进行了比较。

间接推断，正如 {doc}`gallant_tauchen` 所描述的那样，选择能使模型的投影与数据的投影一致的参数值。

我们将变化量 $b(v) - b(0.02)$ 与 Gottschalk 和 Moffitt 测量到的变化量进行比较，因为 Ljungqvist 和 Sargent 将动荡参数 $0.02$ 分配给 1970-78 年，并且由于上述原因，两个投影的水平值存在差异。

我们通过在动荡参数网格的每个点上模拟 10,000 名工人的面板数据来估计约束函数，并在每个点上使用相同的随机数。

```{code-cell} ipython3
v_grid = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.1, 0.2, 1.0])
binding = np.array([gm_decomposition(artificial_panel(v)[0]) for v in v_grid])
b02 = binding[v_grid == 0.02][0]
b_uniform = gm_decomposition(artificial_panel(np.inf)[0])   # uniform skill losses

print("turbulence   σ²_μ     σ²_ν    share of the measured change in σ²_μ, σ²_ν")
for v, b in zip(list(v_grid) + [np.inf], list(binding) + [b_uniform]):
    share = (b - b02) / gm_change
    print(f"{v:9.2f} {b[0]:8.4f} {b[1]:8.4f}        {share[0]:6.0%}  {share[1]:6.0%}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Binding function against the measured changes
    name: fig-ti-binding
---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for k, (ax, name) in enumerate(zip(axes, ("permanent variance", "transitory variance"))):
    ax.semilogx(v_grid[1:], binding[1:, k] - b02[k], "o-", label="model")
    ax.axhline(gm_change[k], color="k", ls="--", label="PSID, 1979–87 minus 1970–78")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_xlabel("turbulence parameter")
    ax.set_title(f"change in {name}")
    ax.legend()
plt.tight_layout()
plt.show()
```

在 Ljungqvist 和 Sargent 分配给 1979-87 年的动荡参数 $0.04$ 处，模型解释了约 8% 的永久方差测量增幅，以及约 13% 的暂时方差测量增幅。

在不同随机种子下，后一比例在约 9% 到 13% 之间变化，均值约为 11%。

约束函数在动荡参数高于 $0.01$ 时随动荡程度增大而上升，并随着动荡参数增大而趋于平缓，因为技能损失的分布趋近于从最低等级到工人当前等级之间的均匀分布。

在我们网格中最大的取值处，模型解释了约 21% 的永久方差增幅，以及约 43% 的暂时方差增幅。

在技能损失均匀分布的极限情形下，这两个比例分别约为 21% 和 44%；在不同随机种子下，后一比例在约 44% 到 49% 之间变化。

Gottschalk 和 Moffitt 对其数据进行了截尾处理，而我们没有对模型的面板数据进行截尾处理。

以相同方式对模型面板数据每年的对数收入进行截尾处理，在 $0.04$ 处几乎不改变这两个比例，但会降低最大动荡参数处的这两个比例。

```{code-cell} ipython3
y_max, _ = artificial_panel(1.0)
b_trim = {v: gm_decomposition(*trim(y)) for v, y in ((0.02, y02), (0.04, y04),
                                                      (1.0, y_max))}
print(f"turbulence 0.02: σ²_ν {b02[1]:.4f} without trimming, "
      f"{b_trim[0.02][1]:.4f} with trimming")
for v in (0.04, 1.0):
    share = (b_trim[v] - b_trim[0.02]) / gm_change
    print(f"turbulence {v}: shares of the measured changes with trimming "
          f"{share[0]:.0%}, {share[1]:.0%}")
```

模型每年收入分布的 1% 尾部承载了约三分之一的暂时方差，而截尾处理将最大动荡参数处的暂时方差占比，在不同随机种子下降低至 34% 到 37% 之间。

这些占比还取决于技能的范围（它限制了技能损失的大小）以及技能转移的速度（它决定了损失持续的时间）。

{ref}`ti_ex_robust` 表明，当技能取值范围为 $[1, 3]$ 且转移概率保持原值时，动荡解释了约 46% 的永久方差测量增幅，以及几乎全部的暂时方差增幅。

同时将转移概率也翻倍，会使永久方差占比回落至约五分之一，因为被裁员的工人恢复技能的速度加快了一倍。

将 1970-78 年的参数固定为 $0.02$ 这一点同样重要。

如果两个窗口的动荡参数都是自由选取的，那么模型能够实现的最大变化量，就是约束函数最大值点与最小值点之间的差值。

```{code-cell} ipython3
points = np.vstack([binding, b_uniform])
largest = (points.max(axis=0) - points.min(axis=0)) / gm_change
print(f"largest shares with both windows free: {largest[0]:.0%}, {largest[1]:.0%}")
```

没有任何动荡参数值能使模型投影的变化量等于数据投影的变化量。

基于这两个统计量的间接推断，会将动荡参数推向技能损失呈均匀分布的极限情形，但仍然存在差距。

Ljungqvist 和 Sargent 观察到，他们模型中变异性的增加发生在比数据中更低的标准差水平上；约束函数衡量的正是这两种方差增幅大小之间的一种相关不足。

他们从与 Gottschalk 和 Moffitt 以及与 Jacobson、LaLonde 和 Sullivan 的比较中得出结论：

> 这些模拟表明，在我们的模型中产生高长期失业率的机制，在比美国所观察到的经济动荡低得多的水平上就能起作用。

我们对约束函数的估计支持了他们的推断，即数据所要求的动荡程度要高于 $0.04$。

这些估计还表明，在这个模型中，无论动荡程度如何，都无法达到数据中的变化量，因此这些变化量也一定来自模型所省略的其他分量。

将 1970-78 年的参数固定为 $0.02$ 时，这两个统计量和这一个自由参数留下了一个过度识别约束。

{doc}`gallant_tauchen` 以这种方式检验了一个结构模型：询问在最优参数值下，投影之间仍存的差距是否超出了抽样变异性所能允许的范围。

这里的检验是对一个联合假设的检验：即该模型描述了收入的变化，并且模型所省略的收入分量并未发生变化。

Gottschalk 和 Moffitt 关于技能价格上升可能解释永久工资离散度扩大的说法，对永久方差而言，使这第二部分假设受到了质疑。

(ti_ident_section)=
## 裁员率与动荡

约束函数将一个标量参数映射为两个数值，而其他结构性变化可能使这两个数值朝相同方向移动。

我们计算了在动荡参数固定为 $0.02$、但裁员率 $\lambda$ 更高的模型的投影。

```{code-cell} ipython3
b04 = binding[v_grid == 0.04][0]
b_layoff = {λ: gm_decomposition(artificial_panel(0.02, λ=λ)[0])
            for λ in (0.012, 0.015, 0.018, 0.021)}
print("layoff rate   change in σ²_μ, σ²_ν from the 1970–78 calibration")
for λ, b in b_layoff.items():
    print(f"{λ:11.3f}    {b[0] - b02[0]:+.4f}  {b[1] - b02[1]:+.4f}")
print(f"turbulence 0.04:  {b04[0] - b02[0]:+.4f}  {b04[1] - b02[1]:+.4f}")
```

将裁员率翻倍或稍多于翻倍，使永久方差的增幅与将动荡参数从 $0.02$ 提高到 $0.04$ 所带来的增幅大致相当，并且在此次模拟中使暂时方差的增幅约为 $0.003$（而非 $0.006$），在不同随机种子下平均约为 $0.002$（而非 $0.005$）。

这两种解释投影到随机效应模型的相邻点上。

这两种解释所得到的相邻投影，正是 {doc}`specification_tests` 中所述结果在识别层面的对应结论，即投影比较对于使投影保持相等的备择假设没有检验力。

一个样本能否区分这两种解释，取决于数据中公式 {eq}`ti_gm` 的抽样变异性。

Gottschalk 和 Moffitt 的样本包含 2,730 名男性。

暂时方差 $\sigma^2_\nu$ 是男性标准差平方 $\hat s_i^2$ 的平均值，因此在 2,730 名男性的样本中，其标准差约为 $\hat s_i^2$ 的标准差除以 $\sqrt{2730}$。

我们根据对 Gottschalk 和 Moffitt 图 4 的读数来计算它，并计算一个比较暂时方差变化与每种解释所预测的变化之间差异的检验的检验力。

```{code-cell} ipython3
sd_ν = {}
for window, heights in gm_fig4.items():
    p = np.array(heights) / np.sum(heights)
    s2 = gm_fig4_bins**2
    sd_ν[window] = np.sqrt((p @ s2**2 - (p @ s2)**2) / 2730)
    print(f"{window}: σ²_ν implied by the figure {p @ s2:.3f}, "
          f"standard deviation {sd_ν[window]:.4f}")
sd_change = np.hypot(*sd_ν.values())
gap = (b04[1] - b02[1]) - (b_layoff[0.018][1] - b02[1])
power = ncx2.sf(chi2.ppf(0.95, 1), 1, (gap / sd_change)**2)
print(f"standard deviation of the change {sd_change:.4f}, gap {gap:.4f}, "
      f"power of a 5 percent test {power:.2f}")
```

我们对该图的读数显示暂时方差分别为 $0.103$ 和 $0.145$，接近 Gottschalk 和 Moffitt 表 1 中的 $0.104$ 和 $0.148$。

两个窗口之间变化量的标准差约为 $0.006$，因此两种解释在暂时方差变化量上约 $0.003$ 的差异，约相当于半个标准差。

此计算将两个窗口视为 2,730 名男性的独立样本；而 Gottschalk 和 Moffitt 的两个窗口中包含部分相同的男性，这会降低变化量的标准差，同时每个窗口所含男性数少于 2,730 人，这又会提高该标准差。

利用 {ref}`st_ex_power` 的非中心性计算，半个标准差的分离度使一个 5% 水平检验的检验力约为 $0.08$。

该计算所探讨的问题是：由其中一种解释生成的数据能否拒绝另一种解释。

两种解释都比所测量到的 $0.044$ 的变化量低出六个标准差以上，因此该计算所衡量的是，在该模型内这两个统计量所能识别的内容，而非两种解释各自的拟合优度。

因此，Gottschalk 和 Moffitt 的这两个统计量几乎无法区分更频繁的裁员与更大的技能损失。

{cite:t}`LjungqvistSargent2008` 还将他们的模型与 {cite:t}`JacobsonLaLondeSullivan1993` 所测量的被裁员工人的收入损失进行了比较。他们写道：

> 我们承认，自 1980 年代以来美国被裁员工人所经历的巨大收入损失本身，并不能说明 1950-60 年代与 1980 年代之后之间动荡是否增加，因为这需要来自 1950-60 年代类似被裁员工人研究的证据，而遗憾的是这些证据并不存在。

他们补充道："相反，我们间接地从诸如 Gottschalk 和 Moffitt（1994）这样的时间序列研究中，为我们关于动荡加剧的论点找到了支持依据，而 Katz 和 Autor（1999）的研究表明，他们的研究结果在多种研究和数据集中都是稳健的。"

每增加一个统计量，就会给辅助模型增添充分统计量，并缩小与数据投影一致的结构参数集合。

只有当两种解释在该统计量上的投影值不同时，该附加统计量才能区分二者；且只有当计量经济学家以相同的方式从模型和数据中计算该统计量时，才能做到这一点。

{ref}`ti_ex_jls` 为这两种解释计算了被裁员工人的相关统计量。

(ti_mg_section)=
## 协方差结构模型

{cite:t}`MoffittGottschalk2011` 描述了分解式 {eq}`ti_gm` 的一个局限性：

> 然而，除了需要选择任意的日历时间区间外，如果永久方差不是在区间端点处骤然变化，而是在区间内平滑地呈上升趋势，该方法就存在问题。在这种情况下，该区间早期和后期偏离平均收入的部分，会被错误地归因于暂时收入。

从周期图的角度来看，在一个窗口内发生变化的永久分量，会在非零傅里叶频率处具有功率，而投影会将其计为暂时分量。

他们转而拟合一个描述收入整体协方差结构的模型，其中永久分量服从随机游走，而暂时分量服从 ARMA(1,1) 过程，

$$
y_{it} = \mu_{it} + \nu_{it} ,
\qquad
\mu_{it} = \mu_{i,t-1} + \omega_{it} ,
\qquad
\nu_{it} = \rho \nu_{i,t-1} + \xi_{it} + \theta \xi_{i,t-1} ,
$$

其载荷和方差随时间呈趋势性变化。

当 $\rho = \theta = 0$ 时，暂时分量为白噪声，该模型即为 {doc}`phillips_misspecified` 和 {doc}`lq_permanent_income` 所使用的 {cite:t}`Muth1960` 的带噪声观测的随机游走模型。

他们采用最小距离法，以单位矩阵作为权重矩阵来估计该模型，即通过最小二乘法将模型的自协方差拟合到样本自协方差。

他们报告的卡方统计量在每种设定下都超过了 1% 的临界值，尽管他们判断带 ARMA(1,1) 暂时分量的随机游走模型"很好地拟合了我们的数据"。

我们将一个参数恒定的版本拟合到我们人工面板数据的九年协方差矩阵，既采用 Moffitt 和 Gottschalk 所用的最小二乘法，也采用最小化高斯 KL 散度的方法。

它的参数包括：窗口前一年永久分量的方差 $\sigma^2_0$、其增量的方差 $\sigma^2_\omega$，以及 $\rho$、$\theta$，还有暂时分量创新项 $\xi_{it}$ 的方差 $\sigma^2_\xi$。

```{code-cell} ipython3
def mg_cov(θ, T=9):
    σ2_0, σ2_ω, ρ, ϑ, σ2_ξ = θ
    t = np.arange(1, T + 1)
    lag = np.abs(np.subtract.outer(t, t))
    γ0 = σ2_ξ * (1 + 2 * ρ * ϑ + ϑ**2) / (1 - ρ**2)
    γ1 = σ2_ξ * (1 + ρ * ϑ) * (ρ + ϑ) / (1 - ρ**2)
    transitory = np.where(lag == 0, γ0, γ1 * ρ**np.maximum(lag - 1, 0))
    return σ2_0 + σ2_ω * np.minimum.outer(t, t) + transitory


def mg_params(p):
    return np.array([np.exp(p[0]), np.exp(p[1]), np.tanh(p[2]), np.tanh(p[3]),
                     np.exp(p[4])])


def mg_projection(S, distance):
    best = None
    for p0 in ([np.log(0.02), np.log(0.002), 0.5, -0.3, np.log(0.02)],
               [np.log(0.01), np.log(0.0005), 1.0, 0.0, np.log(0.04)]):
        objective = lambda p: distance(S, mg_cov(mg_params(p)))
        res = minimize(objective, p0, method="Nelder-Mead",
                       options={"maxiter": 40_000, "xatol": 1e-10, "fatol": 1e-15})
        res = minimize(objective, res.x, method="BFGS")
        if best is None or res.fun < best.fun:
            best = res
    return mg_params(best.x)


print("turbulence  distance       σ²_0     σ²_ω      ρ       θ      σ²_ξ   "
      "permanent  transitory")
for v in (0.02, 0.04):
    y_v = artificial_panel(v, N=40_000, seed=1)[0]
    S = np.cov(y_v.T)
    for name, distance in (("least sq.", euclidean), ("KL", gaussian_kl)):
        θ = mg_projection(S, distance)
        permanent = θ[0] + 5 * θ[1]                   # middle year of the window
        transitory = mg_cov(θ)[4, 4] - permanent
        print(f"{v:9.2f}  {name:10} {θ[0]:8.4f} {θ[1]:8.5f} {θ[2]:7.3f} {θ[3]:7.3f} "
              f"{θ[4]:8.4f} {permanent:9.4f} {transitory:10.4f}")
    print(f"           random effects (ti_gm):  permanent {gm_decomposition(y_v)[0]:.4f}, "
          f"transitory {gm_decomposition(y_v)[1]:.4f}")
```

协方差结构模型将几乎全部方差都归于暂时分量。

它将模型的收入不稳定性归因于一个年度自回归系数在 $0.63$ 到 $0.71$ 之间、移动平均系数约为 $-0.26$ 的暂时分量。

Moffitt 和 Gottschalk 在其表 5 中基于 PSID 的估计值为 $\rho = 0.641$，$\theta = -0.367$。

协方差结构模型将动荡从 $0.02$ 升至 $0.04$ 所带来的增量归因于暂时分量。

同一面板数据的随机效应投影 {eq}`ti_gm` 则将增量中约一半归因于永久分量。

这两个辅助模型之所以意见相左，是因为裁员时的技能损失是巨大的、持久的，并最终会被逆转。

一名失去累积技能一半的工人，平均每就业十个时期恢复一个技能等级，即 $0.05$，因此该工人的收入会在数年内保持较低水平。

在九年窗口的早期发生这样的损失，会降低该工人的平均值，并提高各工人平均值之间的方差，而随机效应投影将此计为永久分量。

从周期图的角度来看，持续数年的损失，会把其大部分功率置于零频率处。

模型收入的协方差随滞后期数衰减，协方差结构模型用其暂时分量拟合这种衰减，因此它将同样的损失计为暂时分量。

Moffitt 和 Gottschalk 也注意到了这个问题："如果暂时分量存在序列相关性，那么平均收入的方差将同时受到暂时分量方差的影响。"

模型中相对于工人自身平均值的偏差，其序列相关性较小，类似于 Gottschalk 和 Moffitt 在 PSID 中所发现的情况。

```{code-cell} ipython3
for v, y in ((0.02, y02), (0.04, y04)):
    d = y - y.mean(axis=1, keepdims=True)
    r = np.corrcoef(d[:, :-1].ravel(), d[:, 1:].ravel())[0, 1]
    print(f"turbulence {v}: correlation of successive deviations {r:.2f}")
```

相邻偏差之间 $0.17$ 和 $0.22$ 的相关系数，与自回归系数接近 $0.7$ 的暂时分量是相容的，因此 PSID 中较小的相关系数，并不能表明其暂时分量接近于序列不相关。

投影到协方差结构模型上的最小二乘投影和 KL 投影在细节上有所不同。

该模型不是一个指数族：其协方差矩阵构成一个弯曲的集合，而使两种投影对随机效应模型一致的论证在此并不适用。

## 结语

Ljungqvist 和 Sargent 对直方图的比较，是间接推断的一种非正式版本：他们直方图的二阶矩，正是数据和结构模型投影到同一辅助模型上的 m-投影参数。

对于 {cite:t}`LjungqvistSargent1998` 的自由放任经济，Gottschalk 和 Moffitt 分解的约束函数在动荡参数高于 $0.01$ 时随动荡增加而上升。

在将 1970-78 年的参数固定为其所用值 $0.02$ 的情况下，约束函数无法达到 Gottschalk 和 Moffitt 所测量到的变化量，而其接近程度取决于技能的范围以及被裁员工人恢复技能的速度。

相同的两个统计量对裁员率提高的反应方式类似，因此它们对动荡的识别能力较弱。

收入不稳定性中有多少属于永久性的这一问题的答案，取决于所用的辅助模型：随机效应分解与 {cite:t}`MoffittGottschalk2011` 的协方差结构模型，对同一模型所生成的不稳定性作出了不同的划分。

## 练习

```{exercise}
:label: ti_ex_jls

{cite:t}`JacobsonLaLondeSullivan1993` 比较了 1982 年第一季度被裁员的、工龄六年的工人的季度收入，与在 1986 年之前一直留任原雇主的工人的季度收入。

{cite:t}`LjungqvistSargent1998` 通过追踪 100,000 名已在劳动力市场工作 20 年的工人 11 年，构建了该模型的对应物。他们将第 7 年的前 12 周称为 1982 年第一季度，并绘制了那些技能损失超过 40% 的被裁员者的情况。

1. 在动荡参数为 $0.04$ 的自由放任经济中模拟 100,000 名这样的工人。识别出留任者，即在每个时期均保持就业且从未被裁员的工人。识别出被裁员者，即在前六年每个时期均保持就业且从未被裁员，而在第 7 年的前六个时期被裁员的工人。
2. 计算每组的平均 12 周收入，以及被裁员者与留任者在最后两年内收入的比率。分别针对所有被裁员者，以及裁员时技能下降超过 40% 的被裁员者进行此计算。
3. 在动荡参数为 $0.02$、裁员率为 $0.019$（即使永久方差的变化大致匹配动荡提高到 $0.04$ 所带来变化的裁员率）的经济中，对所有被裁员者重复第 2 部分的计算，并计算每种经济中在第 7 年开始时被裁减的工龄六年工人的比例。
4. 计量经济学家能够从类似 Jacobson、LaLonde 和 Sullivan 那样的数据中计算出这些统计量中的哪些？其中哪些能够区分这两种解释？
```

```{solution-start} ti_ex_jls
:class: dropdown
```

以下是一种解法。

```{code-cell} ipython3
def displaced_worker_statistics(turbulence, λ=0.009, N=100_000, seed=3):
    m = create_model(turbulence=turbulence, λ=λ)
    rec = simulate_workers(m, *solve_model(m), N=N, T=11 * 26, T_burn=20 * 26,
                           seed=seed)
    emp, laid, h = rec["emp"], rec["laid"], rec["h"]
    k0 = 6 * 26                                        # first period of year 7
    tenured = emp[:, :k0].all(axis=1) & ~laid[:, :k0].any(axis=1)
    stayers = emp.all(axis=1) & ~laid.any(axis=1)
    separators = tenured & laid[:, k0:k0 + 6].any(axis=1)
    rows = np.where(separators)[0]
    k_lay = k0 + laid[rows, k0:k0 + 6].argmax(axis=1)
    loss = np.round(1 - m.h_grid[h[rows, k_lay]] / m.h_grid[h[rows, k_lay - 1]], 9)
    later = np.arange(laid.shape[1])[None, :] > k_lay[:, None]
    big_loss = np.isin(np.arange(N), rows[loss > 0.4])

    def quarterly(mask):
        return rec["earn"][mask][:, :282].reshape(mask.sum(), 47, 6).sum(axis=2).mean(axis=0)

    stay = quarterly(stayers)
    ratio = lambda mask: quarterly(mask)[-8:].mean() / stay[-8:].mean()
    return {"stayers": stayers.sum(), "separators": separators.sum(),
            "shares of separators with losses above 10, 20, 30, 40%":
                np.round([(loss > c).mean() for c in (0.1, 0.2, 0.3, 0.4)], 3),
            "displacement rate": separators.sum() / tenured.sum(),
            "ratio, all separators": ratio(separators),
            "separators with losses above 40%": (loss > 0.4).sum(),
            "later layoffs per separator": (laid[rows] & later).sum(axis=1).mean(),
            "ratio, losses above 40%": ratio(big_loss) if big_loss.any() else np.nan,
            "paths": (stay, quarterly(separators),
                      quarterly(big_loss) if big_loss.any() else None)}


turbulent = displaced_worker_statistics(0.04)
more_layoffs = displaced_worker_statistics(0.02, λ=0.019)
for name, res in (("turbulence 0.04", turbulent),
                  ("turbulence 0.02, layoff rate 0.019", more_layoffs)):
    print(name)
    for key, value in res.items():
        if key != "paths":
            print(f"   {key}: {value:.3f}" if isinstance(value, float)
                  else f"   {key}: {value}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Earnings of stayers and separators
    name: fig-ti-jls
---
fig, ax = plt.subplots()
stay, sep, big = turbulent["paths"]
quarters = np.arange(len(stay)) * 12 / 52 - 6
ax.plot(quarters, stay, label="stayers")
ax.plot(quarters, sep, label="all separators")
ax.plot(quarters, big, label="separators with skill losses above 40%")
ax.set_xlabel("years from the start of year 7")
ax.set_ylabel("12-week earnings")
ax.legend(loc="lower left", fontsize=9)
plt.show()
```

Ljungqvist 和 Sargent 报告称，在他们的 100,000 名工人中，有 2,889 名留任者和 629 名被裁员者。

我们的模拟中留任者人数约为其两倍，被裁员者人数约多出三分之二。

技能损失超过 10%、20%、30% 和 40% 的被裁员者占比分别为 55%、27%、10% 和 2.5%，而他们报告的数值为 47%、25%、11% 和 3%。

我们尚未找到造成这一数量差异的原因。

在动荡参数为 $0.04$ 时，所有被裁员者在裁员后三到五年内的收入约比留任者低 17%，而技能损失超过 40% 的少数被裁员者的收入约低 37%。

Ljungqvist 和 Sargent 将 Jacobson、LaLonde 和 Sullivan 的发现描述为一种恢复过程，"最终达到约比裁员前职位所得收入低 25% 的水平"。

他们的数据是通过裁员这一事件来识别被裁员工人的，而非通过技能损失的大小，因此此类数据所能提供的收入统计量，是针对所有被裁员者的统计量。

他们的记录涵盖了留任者和被裁员者，因此类似他们的数据也能提供裁减率。

在裁员率更高的情况下，所有被裁员者的收入比留任者低约 21%，因为在被裁员后，他们再次被裁员的频率约为动荡经济中被裁员者的两倍。

因此，收入损失这一统计量几乎无法区分这两种解释。

在裁员率更高的经济中，裁减率约为动荡经济中裁减率的两倍。

仅在一个时期内测量，该比率只有在我们信任模型所给出的裁减水平时，才能区分这两种解释；而本讲座自始至终比较的都是变化量而非水平值。

两个时期之间裁减率的变化则可以区分这两种解释：当裁员率翻倍时，该变化量也翻倍，而它不随动荡程度变化。

要测量这一变化，需要来自两个时期且可比的被裁员工人研究，而上文引述的 {cite:t}`LjungqvistSargent2008` 那段话正说明这类研究是缺失的。

```{solution-end}
```

```{exercise}
:label: ti_ex_projection

设 $y_i$ 为 $\mathbb{R}^T$ 中均值为零的随机向量，具有正定协方差矩阵 $S$，其对角线外元素平均值非负，并考虑随机效应族 $N(0, \sigma^2_\mu \mathbf{1}\mathbf{1}^\top + \sigma^2_\nu I)$。

1. 证明 $\Sigma = \sigma^2_\mu \mathbf{1}\mathbf{1}^\top + \sigma^2_\nu I$ 的逆为 $\sigma_\nu^{-2} \left(I - c\,\mathbf{1}\mathbf{1}^\top\right)$，其中 $c = \sigma^2_\mu / (\sigma^2_\nu + T \sigma^2_\mu)$，并且 $\log p(y_i)$ 是关于 $W_i$ 和 $T \bar y_i^2$ 的线性函数，再加上一个仅依赖参数的函数。
2. 对 $(\sigma^2_\mu, \sigma^2_\nu)$ 最小化 $N(0, S)$ 与 $N(0, \Sigma)$ 之间的高斯 KL 散度，证明最小化器满足 $\sigma^2_\nu = (\operatorname{tr} S - \mathbf{1}^\top S \mathbf{1}/T)/(T - 1)$ 以及 $\sigma^2_\mu = \mathbf{1}^\top S \mathbf{1}/T^2 - \sigma^2_\nu / T$。
3. 证明 $S$ 向同一族的最小二乘投影给出相同的结果。
```

```{solution-start} ti_ex_projection
:class: dropdown
```

以下是一种解法。

对于第 1 部分，将 $\Sigma$ 与 $\sigma_\nu^{-2}(I - c\,\mathbf{1}\mathbf{1}^\top)$ 相乘，并利用 $\mathbf{1}^\top \mathbf{1} = T$：其乘积为 $I + \sigma_\nu^{-2}\left[\sigma^2_\mu - c(\sigma^2_\nu + T\sigma^2_\mu)\right]\mathbf{1}\mathbf{1}^\top = I$。

于是 $y_i^\top \Sigma^{-1} y_i = \sigma_\nu^{-2}\left(y_i^\top y_i - c T^2 \bar y_i^2\right)$，而 $y_i^\top y_i = W_i + T \bar y_i^2$，因此

$$
\log p(y_i) = -\frac{W_i}{2\sigma^2_\nu} - \frac{T \bar y_i^2}{2(\sigma^2_\nu + T\sigma^2_\mu)} - \frac{1}{2}\log\det(2\pi\Sigma) ,
$$

这是因为 $1 - cT = \sigma^2_\nu / (\sigma^2_\nu + T\sigma^2_\mu)$。

对于第 2 部分，$N(0, S)$ 与 $N(0, \Sigma)$ 之间的 KL 散度等于负的、在 $N(0, S)$ 下 $\log p(y_i)$ 的期望值，再加上一个常数。

$\Sigma$ 的特征值为 $\sigma^2_\nu + T\sigma^2_\mu$（对应特征向量 $\mathbf{1}$）以及 $\sigma^2_\nu$（重数为 $T - 1$），因此 $\log\det\Sigma = \log(\sigma^2_\nu + T\sigma^2_\mu) + (T - 1)\log\sigma^2_\nu$。

利用 $E[W_i] = \operatorname{tr} S - \mathbf{1}^\top S \mathbf{1}/T$ 以及 $E[T\bar y_i^2] = \mathbf{1}^\top S \mathbf{1}/T$，目标函数可分离为关于 $a = \sigma^2_\nu$ 的函数和关于 $d = \sigma^2_\nu + T\sigma^2_\mu$ 的函数：

$$
\frac{E[W_i]}{2a} + \frac{T-1}{2}\log a + \frac{E[T\bar y_i^2]}{2d} + \frac{1}{2}\log d .
$$

最小化给出 $a = E[W_i]/(T-1)$ 以及 $d = E[T\bar y_i^2]$，这正是所述公式。

对于第 3 部分，最小二乘问题 $\min \sum_{t \le s} (S_{ts} - \Sigma_{ts})^2$ 可分离为对角线元素部分（均等于 $\sigma^2_\mu + \sigma^2_\nu$）和对角线外元素部分（均等于 $\sigma^2_\mu$）。

最小化器使 $\sigma^2_\mu + \sigma^2_\nu$ 等于对角线元素平均值 $\bar s_d$，使 $\sigma^2_\mu$ 等于对角线外元素平均值 $\bar s_o$。

由于 $\operatorname{tr} S = T \bar s_d$ 且 $\mathbf{1}^\top S \mathbf{1} = T\bar s_d + T(T - 1)\bar s_o$，第 2 部分的公式给出 $\sigma^2_\nu = \bar s_d - \bar s_o$ 以及 $\sigma^2_\mu = \bar s_o$。

因此，$\sigma^2_\mu \geq 0$ 当且仅当 $S$ 的对角线外元素平均值非负，这正是该练习作此假设的原因。

```{code-cell} ipython3
S = np.cov(y04.T)
T = len(S)
s_d, s_o = np.mean(np.diag(S)), (S.sum() - np.trace(S)) / (T * (T - 1))
print("least squares:", np.round([s_o, s_d - s_o], 6))
σ2_ν = (np.trace(S) - S.sum() / T) / (T - 1)
print("KL formulas:  ", np.round([S.sum() / T**2 - σ2_ν / T, σ2_ν], 6))
```

```{solution-end}
```

```{exercise}
:label: ti_ex_robust

{cite:t}`LjungqvistSargent1998` 报告称："在更早的模拟中，我们将技能范围以及在连续两个时期保持就业时获得一个技能等级、以及连续两个时期失业时失去一个技能等级的转移概率都翻了一倍，也得到了类似的结果。"

1. 将技能设定在 $[1, 3]$ 区间内，保持 21 个技能等级和原来的转移概率，重新计算动荡参数为 $0.02$、$0.04$、$0.1$ 和 $1$ 时的约束函数。
2. 同时将技能提升的概率翻倍至 $0.2$、技能损失的概率翻倍至 $0.4$，重新计算约束函数。

第 2 部分是我们对该句话的理解；第 1 部分则将范围的影响与转移概率的影响区分开来。

在每种情形下，动荡能够解释永久方差和暂时方差测量增幅的多大比例，二者为何不同？
```

```{solution-start} ti_ex_robust
:class: dropdown
```

以下是一种解法。

```{code-cell} ipython3
grid, ends = (0.02, 0.04, 0.1, 1.0), (0.02, 1.0)
cases = (("wider range", dict(h_max=3.0), grid),
         ("wider range, faster transitions", dict(h_max=3.0, up=0.2, down=0.4), grid),
         ("wider range, faster skill gains only", dict(h_max=3.0, up=0.2), ends),
         ("wider range, faster skill losses only", dict(h_max=3.0, down=0.4), ends))
for case, kwargs, v_wide in cases:
    b_wide = np.array([gm_decomposition(artificial_panel(v, **kwargs)[0])
                       for v in v_wide])
    print(case)
    for v, b in zip(v_wide, b_wide):
        share = (b - b_wide[0]) / gm_change
        print(f"   turbulence {v:5.2f}: σ²_μ {b[0]:.4f}, σ²_ν {b[1]:.4f}, "
              f"shares of the measured changes {share[0]:.0%}, {share[1]:.0%}")
```

更宽的技能范围允许出现更大的技能损失。

在技能取值为 $[1, 3]$ 且转移概率保持原值的情况下，动荡能够解释约 46% 的永久方差测量增幅，以及几乎全部的暂时方差增幅。

同时将转移概率也翻倍，会使被裁员工人恢复所失技能等级所需的时间减半。

技能损失随后在九年窗口中所占的时间比例变小，对该工人平均值的拉低幅度也变小，因此随机效应投影将其计为永久分量的部分也变少。

在这种情况下，动荡至多能解释约五分之一的永久方差增幅（与原经济中相同），以及略多于全部的暂时方差增幅。

真正起作用的是更快的恢复速度：仅将技能提升概率翻倍，会使动荡参数为 $1$ 时的永久方差占比降至约 21%，而仅将技能损失概率翻倍，则使其保持在约 41%。

Ljungqvist 和 Sargent 的这句话针对的是他们的定性发现；而约束函数表明，仅改变技能范围时，永久方差占比并不具有稳健性。

```{solution-end}
```