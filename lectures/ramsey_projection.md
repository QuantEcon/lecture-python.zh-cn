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
  title: 用拉姆齐模型拟合描述性模型
  headings:
    Overview: 概述
    Growth facts: 增长事实
    The descriptive model: 描述性模型
    The descriptive model::The growth rates are jointly normal: 增长率联合服从正态分布
    The descriptive model::The fitted descriptive models: 拟合的描述性模型
    The descriptive model::The three moments: 三个矩
    Projection onto the descriptive family: 向描述性族的投影
    Projection onto the descriptive family::Concentrating out three parameters: 消去三个参数
    Projection onto the descriptive family::Divergence within the family: 族内的散度
    The Ramsey model: 拉姆齐模型
    The binding function: 约束函数
    Indirect inference: 间接推断
    Indirect inference::The other specification: 另一个设定
    The residual divergence: 残余散度
    The residual divergence::Evidence on $B$: 关于 $B$ 的证据
    A specification test: 一项设定检验
    A specification test::The statistic: 统计量
    A specification test::The null distribution: 零分布
    A specification test::What the test rejects: 检验拒绝的是什么
    A specification test::Why the two diagnostics differ: 两种诊断为何不同
    Concluding remarks: 结语
    Exercises: 练习
---

(ramsey_projection)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# 用拉姆齐模型拟合描述性模型

```{contents} Contents
:depth: 2
```

## 概述

{cite:t}`SargentYang2026` 研究了三个增长奇迹：1984 年后的中国、1966 年后的新加坡，以及 1963 年后的韩国。

他们按照 {cite:t}`leamer1978specification` 的精神进行了两阶段设定搜索。

第一阶段将一个标量可加泛函模型拟合到人均 GDP 增长率的年度数据。

该模型是描述性的：它的参数压缩了数据，但不回答任何经济学问题。

第二阶段选择一个 {cite:t}`BrockMirman1972` 随机最优增长模型的参数，使其模拟出的增长率的三个矩与拟合的描述性模型的相应矩相匹配。

{cite:t}`Koopmans1947` 将这两个阶段分开，第一阶段是对数据的"开普勒阶段"总结，第二阶段是关于偏好和技术的"牛顿阶段"模型。

萨金特和杨在开篇描述了一次设定搜索所涵盖的范围：

> 当我们在一组可能值的集合内改变参数向量时，会扫描出一个统计模型的流形。

本讲座将第二阶段计算为该流形上的信息投影。

* 描述性模型使 $T$ 个增长率联合服从正态分布，均值为 $\nu + \phi^t x_0$，协方差为 $LL^\top$，其中 $L$ 是下三角矩阵，对角线上是 $F$，对角线以下是 $B\phi^{i-1-j}$。其对数行列式为 $2T\log F$，模型自身的递归运用 $L^{-1}$。
* 在 {doc}`information_projections` 的意义上，向该族的 m-投影仅通过拉姆齐模型增长率的均值向量和协方差矩阵依赖于拉姆齐模型。将 $\nu$、$x_0$ 和 $F$ 积分掉后，剩下一个关于 $\phi$ 和 $B/F$ 的二维搜索。
* 从拉姆齐模型的参数到投影的映射，是 {cite:t}`GourierouxMonfortRenault1993` 的约束函数。选择这些参数使投影逼近描述性拟合，就是 {doc}`gallant_tauchen` 所描述的间接推断。
* 散度准则和萨金特与杨的三个矩给出了几乎相同的全要素生产率增长率和冲击波动率，二者在初始资本上存在差异。对中国而言，二者分别给出 $4.78$ 对 $4.59$ 百分比、$0.022$ 对 $0.022$，以及 $1.04$ 对 $0.81$。
* 在每个参数值处都存在一个较大的散度。增长率偏离其拟合均值路径的部分，在拉姆齐模型中呈负自相关，滞后一期约为 $-0.48$，而在中国数据中呈正自相关，为 $+0.57$。
* 因此，在我们估计值所触及的整个区域内，投影将 $B$ 设为零，这恰好处在描述性模型参数空间的边界上。一旦解除 $B \geq 0$ 的限制，它会选择 $B<0$。
* 这一个限制解释了中国剩余散度中的 $94$ 百分比，韩国的 $92$ 百分比，以及新加坡的 $56$ 百分比。萨金特和杨所匹配的三个矩不包含自协方差，因此他们的准则对此无从体现。
* 数据对 $B>0$ 要求的坚定程度在三个经济体之间有所不同。中国的似然函数在其后验中位数附近达到峰值，在 $B=0$ 处付出 $5.5$ 个对数点的代价；新加坡和韩国的似然函数在 $B=0$ 处达到峰值，它们的后验中位数之所以为正，是因为先验在零以下不设质量。这种差异只在中国表现得十分尖锐。
* 在最佳描述性模型与拉姆齐模型所投影到的模型之间进行似然比检验，其零分布通过拉姆齐模型模拟得到，该检验拒绝了中国和韩国的模型，而未拒绝新加坡的模型。中国统计量的三分之二来自 $B$，而韩国的统计量则完全不来自 $B$，因此该检验与散度在韩国模型哪里出错这一问题上意见不一致。

本讲座的结构如下。

* {ref}`rp_facts` 描述增长数据。
* {ref}`rp_descriptive` 描述描述性模型及其高斯形式。
* {ref}`rp_projection` 描述向描述性族的 m-投影。
* {ref}`rp_ramsey` 描述拉姆齐模型并求解。
* {ref}`rp_binding` 描述约束函数。
* {ref}`rp_inference` 描述间接推断并比较估计值。
* {ref}`rp_residual` 描述任何参数值都无法消除的散度。
* {ref}`rp_test` 针对数据检验拉姆齐模型。

本讲座建立在 {doc}`information_projections`、{doc}`gallant_tauchen` 和 {doc}`turbulence_inference` 的基础之上。

{doc}`exponential_families` 描述了描述性模型所处的高斯族，{doc}`divergence_measures` 描述了我们下文用来度量每一种距离的 Kullback–Leibler 散度，而 {doc}`likelihood_ratio_process` 描述了该散度所支配的似然比，这也是我们的设定检验所计算的内容。

{doc}`advanced:additive_functionals` 研究第一阶段所用模型的类别，{doc}`optimal_growth_uncertainty` 和 {doc}`cass_koopmans_1` 研究第二阶段所用的增长模型，{doc}`ar1_bayes` 研究萨金特和杨在第一阶段所采用的贝叶斯方法。

我们使用以下导入。

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from collections import namedtuple
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.stats import norm, chi2
```

(rp_facts)=
## 增长事实

萨金特和杨使用以 2015 年不变美元计价的人均实际 GDP，即世界银行世界发展指标中的系列 `NY.GDP.PCAP.KD`。

下表是他们为复制包所冻结的数据快照。

```{code-cell} ipython3
:tags: [hide-input]

# World Bank NY.GDP.PCAP.KD, constant 2015 US$: China, Singapore, South Korea, US
GDP_PC = {
    1960: (241.39, 3611.95, 1037.73, 18899.16),
    1961: (177.35, 3777.39, 1077.10, 19015.98),
    1962: (166.09, 3951.76, 1087.79, 19868.02),
    1963: (178.75, 4239.99, 1153.23, 20445.84),
    1964: (206.40, 4004.46, 1229.37, 21333.30),
    1965: (235.70, 4214.51, 1286.17, 22416.62),
    1966: (253.64, 4529.53, 1404.84, 23599.57),
    1967: (232.94, 4984.78, 1498.01, 23927.60),
    1968: (217.63, 5562.32, 1657.19, 24826.99),
    1969: (247.62, 6237.25, 1856.48, 25347.71),
    1970: (287.36, 6997.20, 2001.05, 25108.39),
    1971: (299.31, 7722.86, 2170.96, 25609.29),
    1972: (303.17, 8590.61, 2286.94, 26668.17),
    1973: (319.33, 9325.57, 2583.31, 27906.14),
    1974: (320.02, 9732.73, 2784.47, 27502.85),
    1975: (341.84, 9974.22, 2955.20, 27177.02),
    1976: (331.30, 10572.57, 3294.13, 28370.46),
    1977: (351.56, 11141.58, 3644.59, 29385.32),
    1978: (386.17, 11863.69, 3987.00, 30685.00),
    1979: (409.98, 12834.16, 4270.07, 31309.05),
    1980: (436.59, 13953.89, 4139.96, 30930.42),
    1981: (453.07, 14737.30, 4377.64, 31405.61),
    1982: (486.89, 15106.25, 4675.53, 30546.76),
    1983: (531.39, 16186.91, 5227.54, 31656.17),
    1984: (604.35, 17280.37, 5712.64, 33654.31),
    1985: (676.28, 17149.32, 6105.74, 34748.27),
    1986: (725.83, 17396.03, 6740.70, 35620.76),
    1987: (797.34, 18986.75, 7535.13, 36523.40),
    1988: (872.66, 20595.98, 8367.05, 37705.06),
    1989: (895.53, 22031.90, 8878.30, 38722.25),
    1990: (917.27, 23272.70, 9672.58, 39009.37),
    1991: (989.55, 24132.72, 10618.84, 38449.88),
    1992: (1117.27, 24973.43, 11176.56, 39256.05),
    1993: (1258.35, 27139.95, 11837.47, 39807.88),
    1994: (1406.86, 29220.27, 12817.24, 40907.02),
    1995: (1545.19, 30379.90, 13924.30, 41507.91),
    1996: (1681.63, 31349.32, 14894.33, 42575.69),
    1997: (1819.10, 32835.25, 15682.27, 43936.91),
    1998: (1944.44, 31043.11, 14800.51, 45374.62),
    1999: (2076.82, 32557.05, 16402.92, 47004.47),
    2000: (2237.44, 34890.08, 17763.14, 48379.76),
    2001: (2405.89, 33597.87, 18460.43, 48361.02),
    2002: (2610.73, 34598.83, 19775.38, 48729.16),
    2003: (2857.04, 36709.80, 20278.04, 49662.75),
    2004: (3127.86, 39856.64, 21244.81, 51098.56),
    2005: (3465.82, 41798.49, 22123.76, 52393.45),
    2006: (3883.35, 44159.41, 23162.19, 53335.59),
    2007: (4409.76, 46178.81, 24391.77, 53889.40),
    2008: (4811.47, 44601.58, 24934.54, 53442.71),
    2009: (5237.77, 43331.87, 25009.91, 51611.32),
    2010: (5764.87, 48752.05, 26623.05, 52555.77),
    2011: (6275.91, 50713.53, 27393.46, 52956.66),
    2012: (6723.19, 51679.35, 27944.06, 53738.15),
    2013: (7198.07, 53298.97, 28732.71, 54462.63),
    2014: (7686.58, 54681.93, 29470.67, 55394.45),
    2015: (8175.33, 55645.61, 30171.79, 56572.92),
    2016: (8679.38, 56986.79, 31005.41, 57151.47),
    2017: (9221.51, 59485.30, 31979.90, 58151.70),
    2018: (9798.65, 61250.35, 32852.89, 59526.67),
    2019: (10356.48, 61345.53, 33496.31, 60750.99),
    2020: (10573.64, 59189.70, 33215.93, 59194.67),
    2021: (11469.57, 67731.26, 34792.94, 62680.25),
    2022: (11830.60, 68218.81, 35809.01, 63886.13),
    2023: (12484.16, 66167.36, 36347.70, 65186.60),
}

CODES = ("CHN", "SGP", "KOR", "USA")
NAMES = {"CHN": "China", "SGP": "Singapore", "KOR": "South Korea", "USA": "United States"}
START = {"CHN": 1984, "SGP": 1966, "KOR": 1963}

years = np.array(sorted(GDP_PC))
levels = {c: np.array([GDP_PC[y][i] for y in years]) for i, c in enumerate(CODES)}
log_levels = {c: np.log(v) for c, v in levels.items()}
growth = {c: np.diff(v) for c, v in log_levels.items()}
```

萨金特和杨将每次奇迹的起点定为一次改革。

中国的起点是 1984 年，即《关于经济体制改革的决定》出台之年。

新加坡的起点是 1966 年，这是其独立后的第一个完整年份。

韩国的起点是 1963 年，是朴正熙执政的第一年。

对于一个发展阶段始于 $\tau^*$ 的经济体，记 $\ell_\tau$ 为人均 GDP 的对数，且

$$
y_t = \ell_{\tau^* + t} - \ell_{\tau^*}, \qquad t = 0, 1, \ldots, T ,
$$

因此 $y_0 = 0$，而 $\Delta y_{t+1} = y_{t+1} - y_t$ 是 $t$ 与 $t+1$ 之间的增长率。

```{code-cell} ipython3
def episode(code):
    "Growth rates of normalized log GDP per capita, from the miracle start year."
    t0 = np.where(years == START[code])[0][0]
    y = log_levels[code][t0:] - log_levels[code][t0]
    return np.diff(y)

data = {c: episode(c) for c in START}
us_growth = growth["USA"].mean()

print(f"US mean growth, 1961-2023: {us_growth:.4f}\n")
print(f"{'':14}{'T':>4}{'mean':>9}{'std':>8}{'first':>8}{'lag-1 autocorr':>16}")
for c, dy in data.items():
    ac1 = np.corrcoef(dy[:-1], dy[1:])[0, 1]
    print(f"{NAMES[c]:14}{len(dy):4d}{dy.mean():9.4f}{dy.std(ddof=1):8.4f}"
          f"{dy[0]:8.4f}{ac1:16.3f}")
```

这三个经济体的增长率都远远超过美国每年约百分之二的水平，并逐渐向其靠拢。

这三个经济体的增长率都呈正自相关。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Per capita GDP growth, five-year moving averages
    name: fig-rp-growth
---
fig, ax = plt.subplots()
for c in START:
    g = growth[c]
    ma = np.convolve(g, np.ones(5) / 5, mode="valid")
    ax.plot(years[1:][2:-2], ma, lw=2, label=NAMES[c])
    ax.axvline(START[c], color="0.8", lw=0.8, zorder=0)
ax.axhline(us_growth, color="k", ls="--", lw=1.2,
           label=f"US mean, 1961–2023 ({us_growth:.3f})")
ax.axhline(0, color="0.7", lw=0.8)
ax.set_xlabel("year")
ax.set_ylabel("growth rate of per capita GDP")
ax.legend()
plt.show()
```

(rp_descriptive)=
## 描述性模型

萨金特和杨的描述性模型是 {doc}`advanced:additive_functionals` 所研究的那类标量可加泛函：

```{math}
:label: rp_amf

\begin{aligned}
x_{t+1} &= \phi x_t + B z_{t+1} , \\
\Delta y_{t+1} &= \nu + x_t + F z_{t+1} ,
\end{aligned}
```

其中 $z_{t+1} \sim \mathcal{N}(0,1)$ 独立同分布，$0 < \phi < 1$，$B \geq 0$，且 $F > 0$。

参数 $\nu$ 是长期增长率；$x_t$ 是一个暂时性的增长缺口；$\phi$ 决定该缺口的持续性；$B$ 和 $F$ 决定冲击 $z_{t+1}$ 如何影响缺口和增长。

将参数收集为 $\psi = (\nu, \phi, B, F, x_0)$，其中初始状态 $x_0$ 是一个参数，而非来自某个分布的抽样值。

{cite:t}`Hansen2012` 将 $y_t$ 分解为趋势项、鞅项和平稳分量，这正是萨金特和杨命题 1 所记录的：

$$
y_t = \underbrace{t\nu}_{\text{trend}}
+ \underbrace{\sum_{j=1}^t \Bigl(F + \frac{B}{1-\phi}\Bigr) z_j}_{\text{martingale}}
- \underbrace{\frac{x_t}{1-\phi}}_{\text{stationary}}
+ \underbrace{\frac{x_0}{1-\phi} + y_0}_{\text{constant}} .
$$

### 增长率联合服从正态分布

将 {eq}`rp_amf` 向前求解得到 $x_t = \phi^t x_0 + B\sum_{j=1}^t \phi^{t-j} z_j$，于是

$$
\Delta y_{t+1} = \nu + \phi^t x_0 + B \sum_{j=1}^{t} \phi^{t-j} z_j + F z_{t+1} .
$$

因此向量 $\Delta y = (\Delta y_1, \ldots, \Delta y_T)^\top$ 服从正态分布，其均值向量和协方差矩阵为

```{math}
:label: rp_gaussian

m(\psi)_i = \nu + \phi^{i-1} x_0 , \qquad \Sigma(\psi) = L(\psi) L(\psi)^\top ,
\qquad
L(\psi)_{ij} = \begin{cases} F & i = j \\ B \phi^{i-1-j} & j < i \\ 0 & j > i \end{cases}
```

方程 {eq}`rp_gaussian` 有三个推论。

$L$ 的对角线是常数，所以无论 $\phi$ 和 $B$ 取何值，$\log \det \Sigma(\psi) = 2T \log F$。

单个增长率的方差是 $F^2 + B^2(1-\phi^{2t})/(1-\phi^2)$，它随 $t$ 的增加而上升，趋向于 $F^2 + B^2/(1-\phi^2)$。

第一个增长率与 $k$ 期之后那个增长率之间的协方差是 $BF\phi^{k-1}$，对于更晚的一对增长率则有

$$
\operatorname{Cov}(\Delta y_i, \Delta y_{i+k})
= BF\phi^{k-1} + B^2 \phi^{k}\,\frac{1-\phi^{2(i-1)}}{1-\phi^{2}} ,
$$

其中当 $B \geq 0$、$F > 0$ 且 $0 < \phi < 1$ 时每一项都是非负的。

因此该族无法产生负的自协方差。

```{code-cell} ipython3
AMF = namedtuple("AMF", ("ν", "φ", "B", "F", "x0"))

def amf_mean(ψ, T):
    "Mean vector of (Δy_1, ..., Δy_T)."
    return ψ.ν + ψ.φ ** np.arange(T) * ψ.x0

def amf_factor(ψ, T):
    "The lower triangular factor L of Σ(ψ)."
    i, j = np.tril_indices(T, -1)
    L = np.zeros((T, T))
    L[i, j] = ψ.B * ψ.φ ** (i - 1 - j)
    L[np.diag_indices(T)] = ψ.F
    return L

def amf_cov(ψ, T):
    "Covariance matrix of (Δy_1, ..., Δy_T)."
    L = amf_factor(ψ, T)
    return L @ L.T
```

由于 $L$ 已知，应用 $L^{-1}$ 不需要进行矩阵分解。

应用 $L^{-1}$ 就是模型自身的递归：$z_{t+1} = (\Delta y_{t+1} - \nu - x_t)/F$，随后 $x_{t+1} = \phi x_t + B z_{t+1}$。

```{code-cell} ipython3
def whiten(ψ, V):
    """
    Apply L(ψ)^{-1} to each column of V by running the model's recursion.

    With V = Δy - m(ψ) this returns the shocks z that generated Δy.
    """
    V = np.atleast_2d(np.asarray(V, dtype=float).T).T
    out = np.empty_like(V)
    x = np.zeros(V.shape[1])
    for t in range(V.shape[0]):
        z = (V[t] - x) / ψ.F
        out[t] = z
        x = ψ.φ * x + ψ.B * z
    return out
```

该递归还能给出一条增长路径的对数似然，因为冲击是标准正态的，且 $\log\det\Sigma = 2T\log F$。

```{code-cell} ipython3
def amf_loglike(ψ, dy):
    "Log likelihood of the growth path dy under the descriptive model."
    T = len(dy)
    z = whiten(ψ, dy - amf_mean(ψ, T))[:, 0]
    return -0.5 * T * np.log(2 * np.pi) - T * np.log(ψ.F) - 0.5 * z @ z
```

```{code-cell} ipython3
ψ_test = AMF(0.05, 0.9, 0.01, 0.03, 0.08)
T_test = 12
L = amf_factor(ψ_test, T_test)

print(f"log det Σ: {np.linalg.slogdet(amf_cov(ψ_test, T_test))[1]:.8f}"
      f"   2T log F: {2 * T_test * np.log(ψ_test.F):.8f}")
print(f"whitening inverts L: "
      f"{np.allclose(L @ whiten(ψ_test, np.eye(T_test)), np.eye(T_test))}")
print(f"Cov(Δy_1, Δy_2): {amf_cov(ψ_test, T_test)[1, 0]:.8f}"
      f"   B F: {ψ_test.B * ψ_test.F:.8f}")
print(f"later lag-one autocovariances rise: "
      f"{np.round(np.diag(amf_cov(ψ_test, T_test), 1)[:4], 8)}")
print(f"smallest entry of Σ: {amf_cov(ψ_test, T_test).min():.8f}")
```

对数行列式与 $2T\log F$ 相符，该递归可以正确地求出 $L$ 的逆，第一个滞后一期的自协方差为 $BF$，而更晚的自协方差超过它，并且 $\Sigma$ 中没有负的条目。

### 拟合的描述性模型

萨金特和杨对 $\phi$ 设定平坦先验，对 $B$ 和 $F$ 设定半正态先验，对 $x_0$ 设定标准差为 $0.5$ 的正态先验；在估计 $\nu$ 的那个设定中，还对 $\nu$ 设定了一个弥散先验 $\nu \sim \mathcal{N}(0.02, 0.5^2)$。

他们使用 {cite:t}`HoffmanGelman2014` 的 No-U-Turn 采样器对后验分布进行采样。

他们报告了两个设定：一个固定 $\nu = 0.02$，即长期美国增长率；另一个估计 $\nu$。

我们取第二种设定（其表 2）的后验中位数，作为拟合的描述性模型 $\hat\psi$。

```{code-cell} ipython3
ψ_hat = {"CHN": AMF(0.075, 0.5236, 0.0139, 0.0229, 0.041),
         "SGP": AMF(0.030, 0.9083, 0.0032, 0.0397, 0.092),
         "KOR": AMF(0.013, 0.9843, 0.0056, 0.0325, 0.072)}

ψ_hat_fixed = {"CHN": AMF(0.02, 0.9286, 0.0176, 0.0246, 0.086),
               "SGP": AMF(0.02, 0.9277, 0.0024, 0.0391, 0.093),
               "KOR": AMF(0.02, 0.9717, 0.0052, 0.0324, 0.062)}

print(f"{'':14}{'log likelihood':>16}{'implied lag-1 autocorr':>24}{'data':>8}")
for c, dy in data.items():
    Σ = amf_cov(ψ_hat[c], len(dy))
    s = np.sqrt(np.diag(Σ))
    ac1 = (np.diag(Σ, 1) / (s[:-1] * s[1:])).mean()
    print(f"{NAMES[c]:14}{amf_loglike(ψ_hat[c], dy):16.2f}{ac1:24.3f}"
          f"{np.corrcoef(dy[:-1], dy[1:])[0, 1]:8.3f}")
```

拟合的描述性模型在三个经济体中都隐含正自相关的增长。

它们是通过 $B$ 来实现这一点的，因为这是唯一使增长冲击得以持续的参数。

上表将它们与数据的原始自相关进行了比较，但数据的原始自相关中也包含了递减的均值路径；{ref}`rp_residual` 将在一个共同的基础上进行比较，并发现拟合模型对中国而言与数据十分接近，而对另外两个经济体则远高于数据。

这些是后验中位数，而非极大似然估计，二者是不同的。

最大化的对数似然超过 $\hat\psi$ 处的值，对中国高出 $0.45$，对新加坡高出 $2.11$，对韩国高出 $3.10$，而韩国的最大化估计是退化的。

{ref}`rp_ex4` 考察了这种退化现象，以及萨金特和杨的先验在消除它方面所起的作用。

### 三个矩

萨金特和杨将每个 $\hat\psi$ 压缩为三个数字，它们成为第二阶段的目标：

```{math}
:label: rp_three

\hat m_1 = \frac{1}{T}\sum_{t=0}^{T-1} (\nu + \phi^t x_0) , \qquad
\hat m_2 = \Bigl[F^2 + \frac{B^2}{T}\sum_{t=0}^{T-1}\frac{1-\phi^{2t}}{1-\phi^2}\Bigr]^{1/2} , \qquad
\hat m_3 = \nu + x_0 .
```

第一个是平均增长率，第二个是增长方差的均方根平均值，第三个是第一期的预期增长率。

每一个都仅是 $\hat\psi$ 的函数。

```{code-cell} ipython3
def three_moments(ψ, T):
    "Sargent and Yang's three target moments, as functions of ψ."
    t = np.arange(T)
    m1 = (ψ.ν + ψ.φ ** t * ψ.x0).mean()
    m2 = np.sqrt(ψ.F ** 2 + (ψ.B ** 2 / T) * ((1 - ψ.φ ** (2 * t))
                                              / (1 - ψ.φ ** 2)).sum())
    return np.array([m1, m2, ψ.ν + ψ.x0])

print(f"{'':14}{'m1':>9}{'m2':>9}{'m3':>9}")
for c, dy in data.items():
    m = three_moments(ψ_hat[c], len(dy))
    print(f"{NAMES[c]:14}{m[0]:9.4f}{m[1]:9.4f}{m[2]:9.4f}")
```

{eq}`rp_three` 中没有出现任何自协方差。

(rp_projection)=
## 向描述性族的投影

记 $\mathcal{Q} = \{Q_\psi\}$ 为增长向量 $\Delta y$ 的分布 {eq}`rp_gaussian` 所构成的族，它是 $\mathbb{R}^T$ 上高斯分布内部的一个五参数流形。

设 $P$ 是某个其他模型中 $\Delta y$ 的分布。

$P$ 向 $\mathcal{Q}$ 的 **m-投影** 使 $D(P \| Q_\psi)$ 在 $\psi$ 上取最小值，如 {doc}`information_projections` 中所述。

{prf:ref}`ip_thm_m_projection` 刻画了指数族情形下该投影的性质，此时它匹配充分统计量的均值。

$\mathcal{Q}$ 是 $T(T+3)/2$ 参数高斯族中的一个弯曲的五参数子族，因此五个参数无法匹配 $T + T(T+1)/2$ 个矩，该定理的刻画在此不适用。

一个一阶条件代替了它。

在内部投影处，残差 $\mu_P - m(\psi)$ 和 $S_P + (\mu_P - m)(\mu_P - m)^\top - \Sigma(\psi)$ 对于五个参数中的每一个都满足

$$
\tfrac{1}{2}\operatorname{tr}\bigl(\Sigma^{-1}(A - \Sigma)\Sigma^{-1}\partial_k \Sigma\bigr)
+ (\mu_P - m)^\top \Sigma^{-1} \partial_k m = 0 ,
\qquad A = S_P + (\mu_P - m)(\mu_P - m)^\top .
$$

这两项仅对那些只移动 $m$（$\nu$ 和 $x_0$）或只移动 $\Sigma$（$B$ 和 $F$）的参数分别消失。

下面计算出的投影并不是内部解：它们落在 $B = 0$ 处，此时 $B$ 方向上的条件变为一个不等式。

由于 $D(P\|Q_\psi) = -E_P[\log q_\psi(\Delta y)] - H(P)$，而熵 $H(P)$ 不依赖于 $\psi$，所以该投影最小化交叉熵 $-E_P[\log q_\psi(\Delta y)]$。

记 $\mu_P$ 和 $S_P$ 为 $P$ 下 $\Delta y$ 的均值向量和协方差矩阵，并舍去常数 $\tfrac{T}{2}\log 2\pi$，得到

```{math}
:label: rp_crossent

C(\psi; \mu_P, S_P) = T \log F
+ \tfrac{1}{2} \operatorname{tr}\bigl(L^{-1} S_P L^{-\top}\bigr)
+ \tfrac{1}{2} \bigl\| L^{-1}(\mu_P - m(\psi)) \bigr\|^2 .
```

该投影仅通过 $\mu_P$ 和 $S_P$ 依赖于 $P$。

这些正是包含 $\mathcal{Q}$ 的高斯族的充分统计量的期望，所以该投影舍去了关于 $P$ 的其他一切信息。

拉姆齐模型增长率的偏度、峰度以及所有更高阶的累积量都不会改变该投影。

```{code-cell} ipython3
def cross_entropy(ψ, μ_P, S_P):
    "Cross entropy -E_P log q_ψ, dropping the constant (T/2) log 2π."
    T = len(μ_P)
    if ψ.F <= 0 or ψ.B < 0 or not 0 < ψ.φ < 1:
        return np.inf
    W = whiten(ψ, whiten(ψ, S_P).T)
    w = whiten(ψ, μ_P - amf_mean(ψ, T))[:, 0]
    return T * np.log(ψ.F) + 0.5 * np.trace(W) + 0.5 * w @ w
```

### 消去三个参数

五个参数中有三个在搜索中被去除。

记 $B = bF$，并将 $L = F M(\phi, b)$ 分解，其中 $M$ 对角线上为 $1$，对角线以下为 $b\phi^{i-1-j}$。

于是 {eq}`rp_crossent` 变为

$$
C = T \log F + \frac{1}{2F^2}
\Bigl[ \operatorname{tr}\bigl(M^{-1} S_P M^{-\top}\bigr)
+ \bigl\| M^{-1}\bigl(\mu_P - Z(\phi) c\bigr) \bigr\|^2 \Bigr] ,
\qquad
Z(\phi) = \begin{bmatrix} 1 & 1 \\ \vdots & \vdots \\ 1 & \phi^{T-1} \end{bmatrix} ,
\quad c = \begin{bmatrix} \nu \\ x_0 \end{bmatrix} .
$$

均值参数 $c$ 进入一个最小二乘问题，其解是将白化后的 $\mu_P$ 对白化后的 $Z(\phi)$ 的各列进行回归。

设 $Q(\phi, b)$ 为在该解处求得的括号值。

$F$ 的一阶条件给出 $F^2 = Q(\phi,b)/T$，代入后剩下

```{math}
:label: rp_concentrated

C^*(\phi, b) = \frac{T}{2}\Bigl[\log \frac{Q(\phi,b)}{T} + 1\Bigr] .
```

因此，在 {eq}`rp_concentrated` 中对 $\phi$ 和 $b$ 进行二维搜索便可得到该投影。

```{code-cell} ipython3
def concentrated(φ, b, μ_P, S_P):
    "Cross entropy minimized over (ν, x0, F) at given (φ, b = B/F), and the ψ attaining it."
    T = len(μ_P)
    unit = AMF(0.0, φ, b, 1.0, 0.0)              # the factor M(φ, b)
    Z = np.column_stack([np.ones(T), φ ** np.arange(T)])
    Z_w, μ_w = whiten(unit, Z), whiten(unit, μ_P)[:, 0]
    c, *_ = np.linalg.lstsq(Z_w, μ_w, rcond=None)
    r = μ_w - Z_w @ c
    W = whiten(unit, whiten(unit, S_P).T)
    Q = np.trace(W) + r @ r
    F = np.sqrt(Q / T)
    return 0.5 * T * (np.log(Q / T) + 1), AMF(c[0], φ, b * F, F, c[1])


def project(μ_P, S_P, b_free=False):
    """
    m-projection of a distribution with mean μ_P and covariance S_P
    onto the descriptive family.  b_free=True drops the restriction B ≥ 0.
    """
    def crit(u):
        φ = 1 / (1 + np.exp(-u[0]))
        b = u[1] if b_free else abs(u[1])
        return concentrated(φ, b, μ_P, S_P)[0]

    starts = [(0.5, 0.2), (0.92, 0.2)] + ([(0.5, -0.2), (0.92, -0.2)] if b_free else [])
    best = None
    for φ0, b0 in starts:
        res = minimize(crit, [np.log(φ0 / (1 - φ0)), b0], method="Nelder-Mead",
                       options=dict(maxiter=600, maxfev=600, fatol=1e-12, xatol=1e-9))
        if best is None or res.fun < best.fun:
            best = res
    φ = 1 / (1 + np.exp(-best.x[0]))
    b = best.x[1] if b_free else abs(best.x[1])
    return concentrated(φ, b, μ_P, S_P)[1], best.fun
```

将 $\mathcal{Q}$ 中的一个成员向 $\mathcal{Q}$ 投影，会返回该成员本身。

```{code-cell} ipython3
for c, dy in data.items():
    T = len(dy)
    ψ = ψ_hat[c]
    ψ_p, _ = project(amf_mean(ψ, T), amf_cov(ψ, T))
    gap = max(abs(a - b) for a, b in zip(ψ, ψ_p))
    print(f"{NAMES[c]:14} largest parameter gap: {gap:.2e}")
```

### 族内的散度

$\mathcal{Q}$ 的两个成员都是高斯分布，因此二者之间的散度有封闭形式。

```{code-cell} ipython3
def family_divergence(ψ_a, ψ_b, T):
    "D(Q_{ψ_a} ‖ Q_{ψ_b}) for the T growth rates."
    W = whiten(ψ_b, whiten(ψ_b, amf_cov(ψ_a, T)).T)
    w = whiten(ψ_b, amf_mean(ψ_a, T) - amf_mean(ψ_b, T))[:, 0]
    return 0.5 * (np.trace(W) + w @ w - T
                  + 2 * T * (np.log(ψ_b.F) - np.log(ψ_a.F)))

T_chn = len(data["CHN"])
print(f"D(Q ‖ Q) = {family_divergence(ψ_hat['CHN'], ψ_hat['CHN'], T_chn):.2e}")
for c, dy in data.items():
    d = family_divergence(ψ_hat[c], ψ_hat_fixed[c], len(dy))
    print(f"{NAMES[c]:14} fixed ν against estimated ν: {d:7.3f} nats")
```

因此，第一阶段的设定搜索使描述性模型对中国移动了 $3.2$ 纳特，而对另外两个经济体移动的幅度则小得多。

这个数字是衡量下面第二阶段所产生散度的一个标尺。

(rp_ramsey)=
## 拉姆齐模型

一个计划者最大化 $E_0 \sum_{t=0}^\infty \beta^t u(C_t)$，其中 $u(C) = (C^{1-\gamma}-1)/(1-\gamma)$，约束条件为

$$
C_t + K_{t+1} - (1-\delta)K_t = Y_t = A_t \xi_t K_t^\alpha ,
\qquad
A_{t+1} = \mu A_t ,
\qquad
\log \xi_t \sim \mathcal{N}\bigl(-\tfrac{1}{2}\sigma_\xi^2, \sigma_\xi^2\bigr) ,
$$

因此全要素生产率以总增长率 $\mu$ 增长，且 $E\xi_t = 1$。

计划者在选择 $K_{t+1}$ 之前先观察到 $\xi_t$。

用平衡增长的尺度 $A_t^{1/(1-\alpha)}$ 做除法，得到去趋势后的资本 $k_t$、消费 $c_t$ 和产出 $\tilde y_t = \xi_t k_t^\alpha$，问题变为

```{math}
:label: rp_bellman

v(k) = E_\xi \max_{k'} \Bigl\{ u\bigl(\xi k^\alpha + (1-\delta)k - \mu^{1/(1-\alpha)} k'\bigr)
+ \tilde\beta \, v(k') \Bigr\} ,
\qquad
\tilde\beta = \beta \mu^{(1-\gamma)/(1-\alpha)} .
```

沿着平衡增长路径，产出的对数以 $\log(\mu)/(1-\alpha)$ 增长，因此

```{math}
:label: rp_growth

\Delta y_{t+1} = \frac{\log \mu}{1-\alpha} + \log \tilde y_{t+1} - \log \tilde y_t .
```

我们遵循萨金特和杨的做法，固定 $\alpha = 0.35$、$\beta = 0.96$、$\gamma = 2$、$\delta = 0.03$，并估计 $\theta = (\mu, \sigma_\xi, k_0)$。

函数 `ramsey_model` 构造了资本网格以及用于计算 {eq}`rp_bellman` 中期望值的高斯-埃尔米特节点。

```{code-cell} ipython3
Ramsey = namedtuple("Ramsey", ("k", "ξ", "p", "β", "g", "α", "γ", "δ", "μ", "σ_ξ"))

def ramsey_model(μ=1.02, σ_ξ=0.03, α=0.35, β=0.96, γ=2.0, δ=0.03,
                 k_min=0.05, k_max=12.0, n_k=600, n_q=7):
    "Detrended stochastic growth model: capital grid, shock nodes, effective discount factor."
    nodes, weights = hermgauss(n_q)
    β_eff = β * μ ** ((1 - γ) / (1 - α))
    if β_eff >= 1:
        raise ValueError(f"effective discount factor {β_eff:.4f} must be below one")
    return Ramsey(k=np.linspace(k_min, k_max, n_k),
                  ξ=np.exp(-0.5 * σ_ξ ** 2 + np.sqrt(2.0) * σ_ξ * nodes),
                  p=weights / np.sqrt(np.pi), β=β_eff,
                  g=μ ** (1 / (1 - α)), α=α, γ=γ, δ=δ, μ=μ, σ_ξ=σ_ξ)

def utility(c, γ):
    c = np.maximum(c, 1e-12)
    return np.log(c) if abs(γ - 1) < 1e-10 else (c ** (1 - γ) - 1) / (1 - γ)

def rewards(m):
    "R[i, s, j] = u(c) at capital k_i, shock ξ_s, and choice k_j; -inf where c ≤ 0."
    resources = m.ξ[None, :] * m.k[:, None] ** m.α + (1 - m.δ) * m.k[:, None]
    c = resources[:, :, None] - m.g * m.k[None, None, :]
    return np.where(c > 0, utility(c, m.γ), -np.inf)
```

乐观策略迭代求解 {eq}`rp_bellman`，这是 {cite:t}`Sargent_Stachurski_2025` 所描述的方法。

每一轮扫描先进行一次最大化，然后对所得策略进行若干次评估。

```{code-cell} ipython3
def solve_ramsey(m, tol=1e-8, max_iter=500, n_eval=25):
    "Optimistic policy iteration for the ex ante value function v(k)."
    R = rewards(m)
    v = np.zeros_like(m.k)
    gap = np.inf
    rows, cols = np.arange(m.k.size)[:, None], np.arange(m.p.size)[None, :]
    for sweep in range(max_iter):
        σ = (R + m.β * v[None, None, :]).argmax(axis=2)
        for _ in range(n_eval):
            v_new = (m.p[None, :] * (R[rows, cols, σ] + m.β * v[σ])).sum(axis=1)
            gap = np.max(np.abs(v_new - v))
            v = v_new
            if gap < tol:
                break
        if gap < tol:
            break
    if gap >= tol:
        raise RuntimeError(f"value iteration stopped at a gap of {gap:.2e}")
    return v, σ, sweep
```

```{code-cell} ipython3
m_demo = ramsey_model(μ=1.0459, σ_ξ=0.022)
_, σ_demo, sweeps = solve_ramsey(m_demo)
print(f"converged in {sweeps + 1} sweeps; effective discount factor {m_demo.β:.4f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Saving policy in the detrended Ramsey model
    name: fig-rp-policy
---
fig, ax = plt.subplots()
pol = m_demo.k[σ_demo]
for s in (0, 3, 6):
    ax.plot(m_demo.k, pol[:, s], lw=2, label=rf"$\xi = {m_demo.ξ[s]:.3f}$")
ax.plot(m_demo.k, m_demo.k, "k--", lw=1, label="45 degree line")
ax.set_xlabel("$k$")
ax.set_ylabel("$k'$")
ax.set_xlim(0, 4)
ax.set_ylim(0, 4)
ax.legend()
plt.show()
```

该策略在中位数冲击下，在 $k = 2$ 附近穿过 45 度线，这正是该模型确定性版本所趋近的位置：$\tilde\beta\,[\alpha k^{\alpha-1} + 1 - \delta] = \mu^{1/(1-\alpha)}$ 给出 $k^* = 1.96$。

这远高于萨金特和杨所估计的初始资本存量，后者的范围是 $0.65$ 到 $1.25$。

一个远低于其平衡增长路径起步的经济体，在积累资本的过程中会快速增长，萨金特和杨的第二阶段正是利用这种转移来解释增长奇迹。

模拟过程抽取对数正态冲击，对策略进行插值，并通过 {eq}`rp_growth` 返回增长率。

求积节点大约跨越 $\log\xi$ 的 $\pm 3.75$ 个标准差，而对于落在这个范围之外的少数抽样值，`np.interp` 会保持策略不变（取端点值）。

```{code-cell} ipython3
def interp_rows(grid, values, x):
    """
    Interpolate values[:, i] over grid at x[i], one draw per column.

    Outside the grid the end value is held, as np.interp does.
    """
    j = np.clip(np.searchsorted(grid, x) - 1, 0, grid.size - 2)
    w = np.clip((x - grid[j]) / (grid[j + 1] - grid[j]), 0.0, 1.0)
    cols = np.arange(x.size)
    return (1 - w) * values[j, cols] + w * values[j + 1, cols]


def simulate_ramsey(m, σ, k0, T, n_paths, rng):
    "Simulate n_paths growth-rate paths of length T from detrended capital k0."
    drift = np.log(m.μ) / (1 - m.α)
    ξ = np.exp(-0.5 * m.σ_ξ ** 2 + m.σ_ξ * rng.standard_normal((n_paths, T + 1)))
    pol = m.k[σ]
    k = np.full(n_paths, float(k0))
    log_y = np.empty((n_paths, T + 1))
    for t in range(T + 1):
        log_y[:, t] = np.log(ξ[:, t]) + m.α * np.log(k)
        if t < T:
            by_node = np.array([np.interp(k, m.k, pol[:, s]) for s in range(m.ξ.size)])
            k = interp_rows(m.ξ, by_node, ξ[:, t])
    return np.diff(log_y, axis=1) + drift


def structural_moments(θ, T, n_paths=2000, seed=0, n_k=600):
    "Mean vector and covariance matrix of the Ramsey model's T growth rates."
    μ, σ_ξ, k0 = θ
    m = ramsey_model(μ=μ, σ_ξ=σ_ξ, n_k=n_k)
    _, σ, _ = solve_ramsey(m)
    dy = simulate_ramsey(m, σ, k0, T, n_paths, np.random.default_rng(seed))
    return dy.mean(axis=0), np.cov(dy, rowvar=False)
```

萨金特和杨的估计值（他们的表 3）将全要素生产率增长率报告为 $g_\mu = 100(\mu - 1)$ 百分比。

沿着平衡增长路径，产出的增长速度要快于全要素生产率，速率为 $\log(\mu)/(1-\alpha)$，因此中国的 $g_\mu = 4.59$ 百分比对应于 $6.9$ 百分比的趋势产出增长率。

```{code-cell} ipython3
θ_paper = {"CHN": (1.0459, 0.022, 0.811),
           "SGP": (1.0241, 0.031, 0.650),
           "KOR": (1.0368, 0.031, 1.251)}

print(f"{'':14}{'m1 target':>11}{'m1 model':>10}{'m2 target':>11}{'m2 model':>10}"
      f"{'m3 target':>11}{'m3 model':>10}")
for c, dy in data.items():
    T = len(dy)
    target = three_moments(ψ_hat[c], T)
    μ_P, S_P = structural_moments(θ_paper[c], T)
    model = np.array([μ_P.mean(), np.sqrt(np.diag(S_P).mean()), μ_P[0]])
    print(f"{NAMES[c]:14}{target[0]:11.4f}{model[0]:10.4f}{target[1]:11.4f}"
          f"{model[1]:10.4f}{target[2]:11.4f}{model[2]:10.4f}")
```

拉姆齐模型在约百分之二的误差范围内匹配了萨金特和杨要求它匹配的三个矩。

我们的求解器是一次重新实现，而非他们的代码：它使用 $2000$ 条模拟路径，而他们用的是 $1000$ 条；它在 $\xi$ 上而非 $\log\xi$ 上对策略进行插值；而且不施加任何可行性投影，而他们的代码中有这一步。

(rp_binding)=
## 约束函数

拉姆齐模型向描述性族的投影是该族中的一个点 $b(\theta)$：

$$
b(\theta) = \operatorname*{argmin}_{\psi} \; D\bigl(P_\theta \,\|\, Q_\psi\bigr) .
$$

{cite:t}`GourierouxMonfortRenault1993` 称映射 $\theta \mapsto b(\theta)$ 为 **约束函数**；{doc}`gallant_tauchen` 将其写为 $\theta^0(\rho)$。

```{code-cell} ipython3
def binding(θ, T, **kwargs):
    "The descriptive parameters that the Ramsey model at θ projects onto."
    return project(*structural_moments(θ, T, **kwargs))[0]

print(f"{'':14}{'ν':>9}{'φ':>9}{'B':>10}{'F':>9}{'x0':>9}")
for c, dy in data.items():
    b = binding(θ_paper[c], len(dy))
    print(f"{NAMES[c]:14}{b.ν:9.4f}{b.φ:9.4f}{b.B:10.5f}{b.F:9.4f}{b.x0:9.4f}")
    ψ = ψ_hat[c]
    print(f"{'  fitted ψ̂':14}{ψ.ν:9.4f}{ψ.φ:9.4f}{ψ.B:10.5f}{ψ.F:9.4f}{ψ.x0:9.4f}")
```

约束函数将所有三个经济体的 $B$ 都设为零。

它再现的是拉姆齐模型自身的矩，而不是从 $\hat\psi$ 取得的目标值，而且它也没有逐个参数地再现 $\hat\psi$。

从 $B = 0$ 可以得出两个事实。

此时白化变换即是恒等映射，因此拟合均值路径就是将 $\mu_P$ 对 $Z(\phi)$ 的各列进行普通最小二乘回归，其残差与全一列正交；因此该投影精确地再现了拉姆齐模型的平均增长率 $\bar m_1(\theta)$。

而 $F^2 = \bar m_2(\theta)^2 + \lVert r \rVert^2 / T$，因此 $F$ 至少是拉姆齐模型的均方根平均方差，并因均值路径的拟合误差而超过它。

对中国而言，这使得 $F$ 为 $0.0285$，而拉姆齐模型的 $\bar m_2 = 0.0285$，目标值 $\hat m_2 = 0.0279$，拟合值 $\hat F = 0.0229$。

持续性 $\phi$ 的取值介于 $0.84$ 到 $0.87$ 之间，而拟合值分别为 $0.52$、$0.91$ 和 $0.98$，这是因为在 $B = 0$ 的情况下，它必须独自描述均值路径的形状。

中国约束函数的切片展示了其各个分量对 $\theta$ 的反应，而 $\theta$ 的其他分量固定在萨金特和杨的估计值上。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Binding function slices for China
    name: fig-rp-binding
---
T = len(data["CHN"])
g_grid = np.linspace(0.03, 0.06, 9)
k_grid = np.linspace(0.4, 2.0, 9)
by_g = [binding((1 + g, 0.022, 0.811), T) for g in g_grid]
by_k = [binding((1.0459, 0.022, k), T) for k in k_grid]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, grid, bs, lab, point in (
        (axes[0], 100 * g_grid, by_g, r"$g_\mu$ (percent)", 4.59),
        (axes[1], k_grid, by_k, "$k_0$", 0.811)):
    ax.plot(grid, [b.ν for b in bs], "o-", lw=2, label=r"$\nu$")
    ax.plot(grid, [b.x0 for b in bs], "s-", lw=2, label=r"$x_0$")
    ax.plot(grid, [b.F for b in bs], "^-", lw=2, label="$F$")
    ax.axvline(point, color="0.7", lw=1)
    ax.set_xlabel(lab)
    ax.legend()
axes[0].set_title("varying TFP growth")
axes[1].set_title("varying initial capital")
plt.show()
```

全要素生产率增长会提高 $\nu$，斜率约为 $1.4$。

基准值为 $1.47$：产出以 $\log(\mu)/(1-\alpha)$ 增长，而横轴是 $\mu - 1$ 而非 $\log\mu$，所以斜率为 $1/[(1-\alpha)\mu] = 1.538/1.046$。

更快的全要素生产率增长会降低 $x_0$，因为更高的趋势会给暂时性缺口留出更少的第一期增长空间来解释。

初始资本 $k_0$ 几乎不改变 $\nu$ 和 $F$，但会降低 $x_0$，因为起点更接近其平衡增长路径的经济体，其初始增长缺口较小。

这两个实验都没有使 $B$ 偏离零。

(rp_inference)=
## 间接推断

间接推断选择 $\theta$，使 $b(\theta)$ 接近拟合的 $\hat\psi$。

$\theta$ 的三个分量通常无法将 $b(\theta)$ 放到一个五维族中的给定点上，而在此处它们完全做不到这一点，因为 $b(\theta)$ 的 $B = 0$，而 $\hat B > 0$。

因此我们最小化一个散度：

```{math}
:label: rp_estimator

\hat\theta = \operatorname*{argmin}_{\theta} \; D\bigl(Q_{\hat\psi} \,\|\, Q_{b(\theta)}\bigr) .
```

准则 {eq}`rp_estimator` 在描述性族内部度量距离，此处两个自变量都是高斯分布，散度有精确的解析形式。

它的自变量顺序与投影相反，投影是对 $\psi$ 最小化 $D(P_\theta \| Q_\psi)$，而 {eq}`rp_estimator` 是对 $\theta$ 最小化 $D(Q_{\hat\psi} \| Q_{b(\theta)})$。

两种顺序对同一偏离在二阶意义下的惩罚是相同的，因为两个散度在二阶上是一致的，我们使用以 $\hat\psi$ 作为参照分布的那一种。

将 {eq}`rp_estimator` 在 $\hat\psi$ 附近展开，二阶上得到 $\tfrac{1}{2}(b(\theta)-\hat\psi)^\top I(\hat\psi)(b(\theta)-\hat\psi)$，其中 $I(\hat\psi)$ 是描述性模型的费希尔信息。

{cite:t}`GourierouxMonfortRenault1993` 证明，当辅助模型被正确设定时，$I$ 是有效加权矩阵，在此情况下它是辅助估计量渐近方差的逆。

正如 {ref}`rp_residual` 所示，此处辅助模型并没有被正确设定，因此我们直接最小化散度本身，而不是其二次近似。

本计算与他们定理的设定之间还有另外两处差距：他们的结果是渐近的，并假定平稳性和遍历性，而萨金特和杨构造其模型类恰恰是为了违反这两条性质；而且 $\hat\psi$ 是后验中位数的向量，而不是该定理所涉及的极值估计量。

萨金特和杨的准则则是用一个对角矩阵对三个矩 {eq}`rp_three` 进行加权。

```{code-cell} ipython3
def indirect_inference(c, θ_start, max_eval=150):
    "Choose θ to minimize the divergence of the fitted ψ̂ from the projection b(θ)."
    T = len(data[c])

    def criterion(u):
        θ = (1 + abs(u[0]), abs(u[1]), abs(u[2]))
        if not (1e-4 < θ[1] < 0.3 and 0.05 < θ[2] < 10 and θ[0] < 1.15):
            return 1e6
        return family_divergence(ψ_hat[c], binding(θ, T), T)

    u0 = np.array([θ_start[0] - 1, θ_start[1], θ_start[2]])
    res = minimize(criterion, u0, method="Nelder-Mead",
                   options=dict(maxiter=max_eval, maxfev=max_eval,
                                fatol=1e-7, xatol=1e-6))
    θ = (1 + abs(res.x[0]), abs(res.x[1]), abs(res.x[2]))
    return θ, res.fun, res.success
```

```{code-cell} ipython3
θ_kl, D_kl, D_paper, converged = {}, {}, {}, {}
for c in data:
    T = len(data[c])
    θ_kl[c], D_kl[c], converged[c] = indirect_inference(c, θ_paper[c])
    D_paper[c] = family_divergence(ψ_hat[c], binding(θ_paper[c], T), T)

for c in data:
    if not converged[c]:
        print(f"{NAMES[c]}: the simplex search stopped at its evaluation cap")

print(f"{'':14}{'g_μ paper':>11}{'g_μ KL':>9}{'σ_ξ paper':>11}{'σ_ξ KL':>9}"
      f"{'k0 paper':>10}{'k0 KL':>8}{'D paper':>10}{'D KL':>8}")
for c in data:
    p, q = θ_paper[c], θ_kl[c]
    print(f"{NAMES[c]:14}{100*(p[0]-1):11.2f}{100*(q[0]-1):9.2f}{p[1]:11.3f}"
          f"{q[1]:9.3f}{p[2]:10.3f}{q[2]:8.3f}{D_paper[c]:10.3f}{D_kl[c]:8.3f}")
```

该搜索在三个经济体中都到达其评估次数上限才停止，因为该准则在 $k_0$ 方向上几乎是平坦的，单纯形法在这个方向上无法达到其收敛容限。

将上限从 $150$ 提高到 $600$ 可以使其收敛，并使中国的 $k_0$ 从 $1.042$ 移动到 $1.044$，所以上限本身并不是决定答案的因素。

这两个准则给出了几乎相同的全要素生产率增长率和相同的冲击波动率。

它们在初始资本上有所不同，中国相差 $0.23$，韩国相差 $0.20$。

散度下降了：中国降低百分之六，新加坡降低百分之十二，韩国降低百分之一。

这两种差异的分量并不等重。

```{code-cell} ipython3
T = len(data["CHN"])
μ_c, σ_c, k0_c = θ_kl["CHN"]

print(f"{'k0':>7}{'D':>9}      {'σ_ξ':>7}{'D':>9}")
k0_line = np.array([0.70, 0.85, 1.00, 1.042, 1.15, 1.30])
σ_line = np.array([0.016, 0.019, 0.022, 0.025, 0.028])
for i in range(max(len(k0_line), len(σ_line))):
    left = (f"{k0_line[i]:7.3f}"
            f"{family_divergence(ψ_hat['CHN'], binding((μ_c, σ_c, k0_line[i]), T), T):9.3f}"
            if i < len(k0_line) else " " * 16)
    right = (f"{σ_line[i]:7.3f}"
             f"{family_divergence(ψ_hat['CHN'], binding((μ_c, σ_line[i], k0_c), T), T):9.3f}"
             if i < len(σ_line) else "")
    print(left + "      " + right)
```

当 $k_0$ 从 $1.00$ 移动到 $1.15$ 时，该准则变化不到 $0.04$ 纳特；而当 $\sigma_\xi$ 从 $0.022$ 移动到 $0.025$ 时变化 $0.6$ 纳特，移动到 $0.028$ 时变化两纳特。

两个参数都是可识别的，而该准则在 $\sigma_\xi$ 方向上的曲率远比在 $k_0$ 方向上陡峭。

因此，这两个准则在能够提供信息的 $\sigma_\xi$ 上是一致的，而在二者几乎无法区分答案的 $k_0$ 上有分歧。

因此，更改准则只会使估计值小幅移动，而一个较大的散度依然存在。

### 另一个设定

萨金特和杨报告了两个描述性拟合，并将这一对结果作为稳健性检验。

将 $\nu$ 固定在美国增长率 $0.02$，就把趋势增长从描述性模型中去除，而将增长奇迹留给暂时性缺口来承载。

对中国而言，这将一个以每年 $0.52$ 速率衰减的 $0.041$ 的缺口，换成一个以 $0.93$ 速率衰减的 $0.086$ 的缺口，并将持续分量 $B$ 从 $0.0139$ 提高到 $0.0176$。

我们对这些目标重新运行第二阶段。

```{code-cell} ipython3
θ_fixed, D_fixed = {}, {}
for c in data:
    T = len(data[c])

    def criterion(u, c=c, T=T):
        θ = (1 + abs(u[0]), abs(u[1]), abs(u[2]))
        if not (1e-4 < θ[1] < 0.3 and 0.05 < θ[2] < 10 and θ[0] < 1.15):
            return 1e6
        return family_divergence(ψ_hat_fixed[c], binding(θ, T), T)

    u0 = np.array([θ_paper[c][0] - 1, θ_paper[c][1], θ_paper[c][2]])
    res = minimize(criterion, u0, method="Nelder-Mead",
                   options=dict(maxiter=150, maxfev=150, fatol=1e-7, xatol=1e-6))
    θ_fixed[c] = (1 + abs(res.x[0]), abs(res.x[1]), abs(res.x[2]))
    D_fixed[c] = res.fun

print(f"{'':14}{'g_μ est':>9}{'g_μ fix':>9}{'σ_ξ est':>9}{'σ_ξ fix':>9}"
      f"{'k0 est':>8}{'k0 fix':>8}{'D est':>8}{'D fix':>8}{'B at b, fix':>13}")
for c in data:
    e, f = θ_kl[c], θ_fixed[c]
    print(f"{NAMES[c]:14}{100*(e[0]-1):9.2f}{100*(f[0]-1):9.2f}{e[1]:9.3f}"
          f"{f[1]:9.3f}{e[2]:8.3f}{f[2]:8.3f}{D_kl[c]:8.2f}{D_fixed[c]:8.2f}"
          f"{binding(θ_fixed[c], len(data[c])).B:13.2e}")
```

估计值发生了变化，变化最大的是中国，其原先靠估计得到的 $\nu$ 值 $0.075$ 承担了最多的工作：全要素生产率增长率从 $4.78$ 降至 $2.17$ 百分比，初始资本从 $1.04$ 降至 $0.66$。

剩余散度朝两个方向变化：中国增至三倍以上，新加坡上升约四分之一，而韩国下降约四分之一——当 $\nu$ 固定在 $0.02$ 时，韩国获得了一个更高的趋势和一个持续性更弱的缺口。

没有变化的是投影：在固定 $\nu$ 的估计值下，$B$ 也依然为零，并且在每种情形下都存在一个较大的残余散度。

因此，第一阶段的设定决定了差异的大小和结构性估计值，而差异的性质在两种设定下是相同的。

(rp_residual)=
## 残余散度

该投影在我们估计值所触及的参数空间区域内都将 $B = 0$，本节末尾报告了一次更宽泛的扫描所发现的三个例外。

两个模型在增长的自相关上存在分歧。

在拉姆齐模型中，去趋势产出为 $\tilde y_t = \xi_t k_t^\alpha$，其中 $\xi_t$ 独立同分布，因此 {eq}`rp_growth` 使 $\log \xi_t$ 正向进入 $\Delta y_{t+1}$，又负向进入 $\Delta y_{t+2}$。

对一个独立同分布的序列做差分，会产生恰好为 $-1/2$ 的自相关。

将模拟的增长率拆解为 {eq}`rp_growth` 的两项，可以看出资本项带来了什么。

```{code-cell} ipython3
def mean_autocorr(S, lag=1):
    "Average correlation between growth rates lag periods apart."
    s = np.sqrt(np.diag(S))
    return (np.diag(S, lag) / (s[:-lag] * s[lag:])).mean()


def growth_components(θ, T, n_paths=2000, seed=0):
    "Split simulated growth into its productivity and capital terms."
    μ, σ_ξ, k0 = θ
    m = ramsey_model(μ=μ, σ_ξ=σ_ξ)
    _, policy, _ = solve_ramsey(m)
    rng = np.random.default_rng(seed)
    ξ = np.exp(-0.5 * σ_ξ ** 2 + σ_ξ * rng.standard_normal((n_paths, T + 1)))
    pol, k = m.k[policy], np.full(n_paths, float(k0))
    log_k = np.empty((n_paths, T + 1))
    for t in range(T + 1):
        log_k[:, t] = np.log(k)
        if t < T:
            by_node = np.array([np.interp(k, m.k, pol[:, j])
                                for j in range(m.ξ.size)])
            k = interp_rows(m.ξ, by_node, ξ[:, t])
    return np.diff(np.log(ξ), axis=1), m.α * np.diff(log_k, axis=1)


d_ξ, d_k = growth_components(θ_kl["CHN"], len(data["CHN"]))
print(f"{'':22}{'std dev':>10}{'lag-1 autocorr':>17}")
for name, x in (("productivity term", d_ξ), ("capital term", d_k),
                ("growth rate", d_ξ + d_k)):
    print(f"{name:22}{x.std():10.4f}{mean_autocorr(np.cov(x, rowvar=False)):17.3f}")
print(f"correlation between the two terms: "
      f"{np.corrcoef(d_ξ.ravel(), d_k.ravel())[0, 1]:+.3f}")
```

资本项的标准差大约是生产率项的四分之一，它本身呈负自相关，并且与生产率项呈负相关，这使得总体为 $-0.48$。

在描述性族中，每一个自协方差都是非负的。

对两者进行比较需要留意：拉姆齐模型给出的协方差矩阵是在每个日期对各条模拟路径计算的，因此去除了递减的均值路径，而单条数据序列的原始自相关则没有去除。

因此我们比较各自拟合均值路径周围的偏差。

```{code-cell} ipython3
print(f"{'':14}{'raw data':>10}{'data around':>13}{'descriptive':>13}{'Ramsey':>9}")
print(f"{'':14}{'':>10}{'fitted mean':>13}{'implied':>13}{'':>9}")
for c, dy in data.items():
    T = len(dy)
    resid = dy - amf_mean(ψ_hat[c], T)
    _, S_P = structural_moments(θ_kl[c], T)
    print(f"{NAMES[c]:14}{np.corrcoef(dy[:-1], dy[1:])[0, 1]:10.3f}"
          f"{np.corrcoef(resid[:-1], resid[1:])[0, 1]:13.3f}"
          f"{mean_autocorr(amf_cov(ψ_hat[c], T)):13.3f}"
          f"{mean_autocorr(S_P):9.3f}")
```

新加坡和韩国增长率中大部分的原始自相关来自递减的均值路径，而拉姆齐模型再现了这一点。

围绕该路径，中国的偏差在 $+0.57$ 处仍保持强自相关，韩国在 $+0.14$ 处呈弱自相关，而新加坡则完全没有自相关。

这种分歧在中国的数据中很大。

一旦解除 $B \geq 0$ 的限制，该投影会选择一个负的 $B$，并达到一个更低的交叉熵。

```{code-cell} ipython3
print(f"{'':14}{'B (B ≥ 0)':>11}{'B (free)':>10}{'C (B ≥ 0)':>12}{'C (free)':>11}")
for c, dy in data.items():
    T = len(dy)
    μ_P, S_P = structural_moments(θ_kl[c], T)
    b_pos, C_pos = project(μ_P, S_P)
    b_free, C_free = project(μ_P, S_P, b_free=True)
    print(f"{NAMES[c]:14}{b_pos.B:11.5f}{b_free.B:+10.5f}{C_pos:12.3f}{C_free:11.3f}")
```

边界解可能是优化器的产物，所以我们直接检查一阶条件。

在该投影处，交叉熵的导数在四个自由方向上几乎可以忽略不计，而在 $B$ 方向上则大且为正。

```{code-cell} ipython3
def cross_entropy_gradient(ψ, μ_P, S_P, h=1e-6):
    "Central differences of the cross entropy in each parameter."
    out = {}
    for k, name in enumerate(ψ._fields):
        up, down = list(ψ), list(ψ)
        up[k] += h
        down[k] -= h
        if name == "B":                      # one sided at the boundary B = 0
            out[name] = (cross_entropy(AMF(*up), μ_P, S_P)
                         - cross_entropy(ψ, μ_P, S_P)) / h
        else:
            out[name] = (cross_entropy(AMF(*up), μ_P, S_P)
                         - cross_entropy(AMF(*down), μ_P, S_P)) / (2 * h)
    return out

μ_P, S_P = structural_moments(θ_kl["CHN"], len(data["CHN"]))
b_chn, _ = project(μ_P, S_P)
grad = cross_entropy_gradient(b_chn, μ_P, S_P)
for name, g in grad.items():
    print(f"  ∂C/∂{name:<3} = {g: .3e}")
```

这四个自由方向的导数比 $B$ 方向的导数小八个数量级，而这四者中剩余的那一小部分反映的是 $\phi$ 和 $b$ 搜索停止时的收敛容限。

这正是边界处取最小值的卡罗需-库恩-塔克条件：提高 $B$ 会提高交叉熵。

这个结果不依赖于具体模拟。

```{code-cell} ipython3
print(f"{'seed':>5}{'paths':>8}{'B':>12}{'φ':>9}{'F':>9}")
for seed in (0, 1, 2):
    for n_paths in (2000, 8000):
        b, _ = project(*structural_moments(θ_kl["CHN"], len(data["CHN"]),
                                           n_paths=n_paths, seed=seed))
        print(f"{seed:5d}{n_paths:8d}{b.B:12.2e}{b.φ:9.4f}{b.F:9.4f}")
```

只要该投影将 $B = 0$，间接推断所能达到的散度就以 $\hat\psi$ 到满足 $B = 0$ 的最近成员之间的散度作为下界。

计算该下界不需要用到拉姆齐模型。

在 $(\mu, \sigma_\xi, k_0)$ 网格上进行扫描，可以看出这一结论在多大范围内成立。

```{code-cell} ipython3
T_chn = len(data["CHN"])
exceptions = []
for μ_g in (1.00, 1.02, 1.05, 1.08):
    for σ_g in (0.005, 0.02, 0.05, 0.10):
        for k_g in (0.1, 0.5, 2.0, 5.0):
            μ_P, S_P = structural_moments((μ_g, σ_g, k_g), T_chn)
            b, _ = project(μ_P, S_P)
            if b.B > 1e-10:
                exceptions.append(((μ_g, σ_g, k_g), b.B, mean_autocorr(S_P)))

print(f"grid points with B > 0: {len(exceptions)} of 64")
for θ_g, B_g, ac in exceptions:
    print(f"  μ={θ_g[0]:.2f} σ_ξ={θ_g[1]:.3f} k0={θ_g[2]:.1f}: "
          f"B={B_g:.2e}, lag-1 autocorrelation {ac:+.3f}")
```

这些例外都是生产技术几乎确定性且资本存量远低于平衡增长路径的组合，而在每一个这样的点上，增长的自相关仍然约为 $-0.48$。

在这些例外点使 $B$ 抬升的，是样本期内方差的分布轮廓，而非自协方差的符号。

因此该下界是在我们估计值所触及区域内的一个数值发现，而非一个定理。

```{code-cell} ipython3
def closest_with_B_zero(ψ_a, T):
    "min over (ν, φ, F, x0) of D(Q_{ψ_a} ‖ Q_ψ) subject to B = 0."
    S_a, m_a = amf_cov(ψ_a, T), amf_mean(ψ_a, T)

    def at(φ):
        Z = np.column_stack([np.ones(T), φ ** np.arange(T)])
        c, *_ = np.linalg.lstsq(Z, m_a, rcond=None)
        r = m_a - Z @ c
        F = np.sqrt((np.trace(S_a) + r @ r) / T)
        ψ = AMF(c[0], φ, 0.0, F, c[1])
        return family_divergence(ψ_a, ψ, T), ψ

    grid = np.linspace(0.01, 0.99, 99)
    φ0 = grid[int(np.argmin([at(φ)[0] for φ in grid]))]
    res = minimize(lambda u: at(1 / (1 + np.exp(-u[0])))[0],
                   [np.log(φ0 / (1 - φ0))], method="Nelder-Mead",
                   options=dict(xatol=1e-10, fatol=1e-12))
    return at(1 / (1 + np.exp(-res.x[0])))

print(f"{'':14}{'D at θ̂':>9}{'bound':>9}{'share':>8}{'D per year':>12}{'exp(D)':>12}")
for c, dy in data.items():
    T = len(dy)
    bound, _ = closest_with_B_zero(ψ_hat[c], T)
    print(f"{NAMES[c]:14}{D_kl[c]:9.3f}{bound:9.3f}{bound / D_kl[c]:8.1%}"
          f"{D_kl[c] / T:12.3f}{np.exp(D_kl[c]):12.0f}")
```

最后一列将散度转化为似然比。

由于 $D(Q_{\hat\psi}\|Q_{b})$ 是在 $Q_{\hat\psi}$ 下似然比对数的期望，它的指数就是在一个由 $T$ 个增长率构成的样本上两个模型之间似然比的几何平均值。

除以 $T$ 使三个经济体处于同一基准上，分别为每年 $0.21$、$0.03$ 和 $0.23$ 纳特；韩国更大的总量既反映了它更差的拟合度，也反映了它更长的样本期。

限制条件 $B = 0$ 解释了中国和韩国几乎全部的剩余散度，以及新加坡略多于一半的剩余散度。

新加坡拟合的 $B$ 为 $0.0032$，是中国的四分之一，因此它的散度来自这个来源的比例较小。

萨金特和杨的三个矩不包含任何自协方差，因此他们的准则数值都无法体现这一差异。

该投影将其定位到单个参数上，处于一个边界点。

### 关于 $B$ 的证据

该投影是针对 $\hat\psi$（一个后验中位数）来度量差异的。

数据是否坚持要求 $B > 0$ 是一个独立的问题，而且在每个经济体中答案都不同。

剖面对数似然在 $B$ 的每个值处对 $\nu$、$\phi$、$F$ 和 $x_0$ 进行最大化。

```{code-cell} ipython3
def profile_B(dy, B, starts=(0.3, 0.9)):
    "Maximized log likelihood of the growth path at a fixed B."
    def negative(u):
        ψ = AMF(u[0], 1 / (1 + np.exp(-u[1])), B, abs(u[2]), u[3])
        return -amf_loglike(ψ, dy)
    best = np.inf
    for φ0 in starts:
        res = minimize(negative, [0.03, np.log(φ0 / (1 - φ0)), 0.03, dy[0] - 0.03],
                       method="Nelder-Mead",
                       options=dict(maxiter=4000, maxfev=4000, fatol=1e-10, xatol=1e-8))
        best = min(best, res.fun)
    return -best


B_grid = np.array([0.0, 0.003, 0.006, 0.0139, 0.02])
print(f"{'':14}" + "".join(f"{b:>9.4f}" for b in B_grid) + f"{'median B':>11}")
for c, dy in data.items():
    prof = np.array([profile_B(dy, b) for b in B_grid])
    prof -= prof.max()
    print(f"{NAMES[c]:14}" + "".join(f"{v:>9.2f}" for v in prof)
          + f"{ψ_hat[c].B:>11.4f}")
```

每一行报告的剖面对数似然都相对于其网格上的最大值。

中国的似然在其后验中位数附近达到峰值，并在 $B = 0$ 处付出约五点五个对数点的代价。

新加坡和韩国的似然在 $B = 0$ 处达到峰值，并在其后验中位数处付出两到三个对数点的代价。

萨金特和杨的半正态先验在零以下不设质量，因此即使似然在 $B$ 上是平坦的甚至是下降的，它也会给出一个为正的后验中位数。

他们所报告的区间也说明了同一点：$B$ 的 95 百分比区间对中国为 $(0.0060, 0.0239)$，对新加坡为 $(0.0000, 0.0137)$，对韩国为 $(0.0000, 0.0136)$。

我们在每个区间的下端点处对散度进行评估。

```{code-cell} ipython3
B_low = {"CHN": 0.0060, "SGP": 0.0000, "KOR": 0.0000}

print(f"{'':14}{'D at median':>12}{'D at lower end':>16}{'share':>8}")
for c, dy in data.items():
    T = len(dy)
    b = binding(θ_kl[c], T)
    ψ_low = ψ_hat[c]._replace(B=max(B_low[c], 1e-6))
    D_low = family_divergence(ψ_low, b, T)
    print(f"{NAMES[c]:14}{D_kl[c]:12.3f}{D_low:16.3f}{D_low / D_kl[c]:8.1%}")
```

将 $B$ 移到其区间的下端，去除了中国约百分之六十的散度和韩国约百分之七十的散度。

这些比例与前一节的 $94$ 百分比和 $92$ 百分比不同，因为这两种计算提出的问题不同。

前者固定 $\hat\psi$，并询问任何 $B = 0$ 的模型能够多接近它；而此处是移动 $\hat\psi$ 本身，并询问当 $B$ 取到后验所允许的最小值时，还剩下多少距离。

两者都不是关于数据本身的陈述，因为它们都参照了一个后验中位数，而该后验中位数的其他四个分量仍固定在某些值上，但联合后验在 $B$ 的某个边际端点处未必支持这些值。

因此，拉姆齐模型未能产生正自相关的偏差，对中国而言是一个尖锐的发现——其似然和后验都要求 $B > 0$；而对新加坡和韩国而言则是一个软弱的发现——它们的似然并不要求这一点。

这正是 {cite:t}`leamer1978specification` 所得出的教训，萨金特和杨也用它作为摘要的结尾：他们的分析"说明了先验和似然如何共同决定后验分布以及关于参数的推断"。

该投影将一处差异定位在单个参数上，而只有先验和似然共同起作用，才能说明数据为该参数提供了多少信息。

下图比较了数据中的增长率，与拟合的描述性模型以及间接推断估计值下拉姆齐模型的增长率。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Growth rates in data and models
    name: fig-rp-fit
---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
rng = np.random.default_rng(7)
for ax, (c, dy) in zip(axes, data.items()):
    T = len(dy)
    m = ramsey_model(μ=θ_kl[c][0], σ_ξ=θ_kl[c][1])
    _, σ, _ = solve_ramsey(m)
    sim = simulate_ramsey(m, σ, θ_kl[c][2], T, 400, rng)
    lo, hi = np.percentile(sim, [5, 95], axis=0)
    ax.fill_between(np.arange(1, T + 1), lo, hi, alpha=0.2,
                    label="Ramsey, 90 percent band")
    ax.plot(np.arange(1, T + 1), sim.mean(axis=0), lw=2, label="Ramsey, mean")
    ax.plot(np.arange(1, T + 1), amf_mean(ψ_hat[c], T), "--", lw=2,
            label="descriptive, mean")
    ax.plot(np.arange(1, T + 1), dy, "k-", lw=1.2, label="data")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_title(NAMES[c])
    ax.set_xlabel("$t$")
axes[0].set_ylabel(r"$\Delta y_t$")
axes[0].legend(fontsize=8)
plt.show()
```

两个模型都使预期增长率从一个较高的初始值转向一个较低的长期值，而拉姆齐模型的区间带覆盖了大部分实际发生的路径。

这两个模型在区间带内部的年度模式上存在差异。

(rp_test)=
## 一项设定检验

上一节的散度是拟合对象之间的距离。

它们没有说明某个距离是否大于四十到六十年的样本中抽样变异所能产生的距离。

要回答这个问题，我们需要一个从数据计算出的统计量，以及在拉姆齐模型生成了数据这一假设下该统计量的分布。

### 统计量

描述性模型提供统计量，拉姆齐模型提供其分布。

设 $\ell_T(\psi)$ 为在 $Q_\psi$ 下所观测增长路径的对数似然，并将最佳描述性模型与拉姆齐模型所投影到的模型进行比较：

```{math}
:label: rp_lr

LR_T = 2\left[ \max_{\psi} \ell_T(\psi) - \ell_T\bigl(b(\hat\theta)\bigr) \right] .
```

$LR_T$ 度量了一个自由的描述性模型相较于结构性模型所隐含的描述性模型，在描述数据方面好出多少。

在 $P_{\hat\theta}$ 生成了数据这一假设下，$LR_T$ 是小的：下面的模拟将其中位数置于 $1.0$ 到 $1.6$ 之间。

为该投影服务的同一种消去方式，也为 {eq}`rp_lr` 中的最大化服务：在固定的 $\phi$ 和 $b = B/F$ 下，白化后的残差对 $(\nu, x_0)$ 是线性的，而 $F^2$ 是残差均方，因此似然函数化简为一个二维搜索。

```{code-cell} ipython3
def concentrated_loglike(φ, b, dy):
    "Log likelihood maximized over (ν, x0, F) at fixed (φ, b = B/F)."
    T = len(dy)
    unit = AMF(0.0, φ, b, 1.0, 0.0)
    Z = np.column_stack([np.ones(T), φ ** np.arange(T)])
    Z_w, d_w = whiten(unit, Z), whiten(unit, dy)[:, 0]
    c, *_ = np.linalg.lstsq(Z_w, d_w, rcond=None)
    rss = ((d_w - Z_w @ c) ** 2).sum()
    F = np.sqrt(rss / T)
    return -0.5 * T * (np.log(2 * np.pi * rss / T) + 1), AMF(c[0], φ, b * F, F, c[1])


def fit_descriptive(dy, φ_max=0.999, b_max=3.0):
    "Maximum likelihood by a two-dimensional search over (φ, b)."
    def negative(u):
        φ = φ_max / (1 + np.exp(-u[0]))
        return -concentrated_loglike(φ, min(abs(u[1]), b_max), dy)[0]

    best = None
    for φ0, b0 in ((0.4, 0.2), (0.9, 0.2)):
        res = minimize(negative, [np.log(φ0 / (1 - φ0)), b0], method="Nelder-Mead",
                       options=dict(maxiter=400, maxfev=400, fatol=1e-10, xatol=1e-8))
        if best is None or res.fun < best.fun:
            best = res
    φ = φ_max / (1 + np.exp(-best.x[0]))
    return concentrated_loglike(φ, min(abs(best.x[1]), b_max), dy)
```

约束 $\phi \leq 0.999$ 使最大化过程远离 {ref}`rp_ex4` 所考察的那条脊线，在那条脊线上 $\phi \to 1$，并且只有 $\nu + x_0$ 可识别。

若无此约束，最大值将无法取得。

### 零分布

标准渐近理论会使 $LR_T$ 趋向于一个自由度为 $\dim\psi - \dim\theta = 2$ 的卡方分布。

这个问题的两个特征使这种渐近理论超出了其适用范围：$b(\hat\theta)$ 最小化的是分布之间的散度而非样本似然，因此它并非受约束的极大似然估计；而萨金特和杨构造其模型类恰恰是为了违反渐近理论所假设的平稳性和遍历性。

因此，我们通过模拟来得到零分布：从拉姆齐模型在 $\hat\theta$ 处抽取相同长度的增长路径，并在每条路径上重新计算 {eq}`rp_lr`。

```{code-cell} ipython3
def specification_test(c, n_samples=400, seed=12345):
    "Parametric bootstrap of LR_T under the Ramsey model at θ̂."
    dy, T = data[c], len(data[c])
    μ, σ_ξ, k0 = θ_kl[c]
    m = ramsey_model(μ=μ, σ_ξ=σ_ξ)
    _, policy, _ = solve_ramsey(m)
    ψ_b = binding(θ_kl[c], T)

    def statistic(path):
        return 2 * (fit_descriptive(path)[0] - amf_loglike(ψ_b, path))

    paths = simulate_ramsey(m, policy, k0, T, n_samples, np.random.default_rng(seed))
    null = np.array([statistic(paths[i]) for i in range(n_samples)])
    observed = statistic(dy)
    p_value = (1 + (null >= observed).sum()) / (1 + n_samples)
    return observed, null, p_value


results = {c: specification_test(c) for c in data}

print(f"{'':14}{'LR':>8}{'null median':>13}{'null 95th':>11}"
      f"{'p value':>10}{'χ²(2) 95th':>12}")
for c in data:
    observed, null, p_value = results[c]
    print(f"{NAMES[c]:14}{observed:8.2f}{np.median(null):13.2f}"
          f"{np.percentile(null, 95):11.2f}{p_value:10.3f}"
          f"{chi2.ppf(0.95, 2):12.2f}")
```

模拟出的零分布与渐近理论本会建议的卡方分布十分接近，这令人安心，但这并不是检验所依赖的东西。

该检验拒绝了中国和韩国的拉姆齐模型，而没有拒绝新加坡的模型。

用其他随机种子以及两倍数量的人工样本重复该模拟，p 值的变动范围：中国在 $0.001$ 到 $0.005$ 之间，韩国在 $0.001$ 到 $0.002$ 之间，新加坡在 $0.11$ 到 $0.15$ 之间，所以蒙特卡洛误差并不是这些结论的决定因素。

### 检验拒绝的是什么

在 $B = 0$ 的最佳描述性模型处对 $LR_T$ 进行拆分，可以将增长的自相关与其他一切分开：

$$
LR_T = \underbrace{2\left[\max_{\psi} \ell_T(\psi) - \max_{\psi: B = 0} \ell_T(\psi)\right]}_{\text{from } B}
\; + \; \underbrace{2\left[\max_{\psi: B = 0} \ell_T(\psi) - \ell_T(b(\hat\theta))\right]}_{\text{from the rest}} .
$$

```{code-cell} ipython3
def fit_descriptive_B0(dy, φ_max=0.999):
    "Maximum likelihood subject to B = 0: a one-dimensional search over φ."
    def negative(u):
        return -concentrated_loglike(φ_max / (1 + np.exp(-u[0])), 0.0, dy)[0]

    best = min((minimize(negative, [np.log(φ0 / (1 - φ0))], method="Nelder-Mead",
                         options=dict(maxiter=200, maxfev=200,
                                      fatol=1e-10, xatol=1e-8))
                for φ0 in (0.4, 0.9)), key=lambda r: r.fun)
    return -best.fun


print(f"{'':14}{'LR':>8}{'from B':>9}{'from the rest':>15}")
for c, dy in data.items():
    observed = results[c][0]
    from_B = 2 * (fit_descriptive(dy)[0] - fit_descriptive_B0(dy))
    print(f"{NAMES[c]:14}{observed:8.2f}{from_B:9.2f}{observed - from_B:15.2f}")
```

中国统计量的三分之二来自 $B$，这正是 {ref}`rp_residual` 所度量的差异。

韩国的统计量则完全没有这一部分，因为其自身的 $B$ 极大似然估计就是零。

韩国的拒绝完全来自"其他"部分，即均值路径的形状：其似然要求 $\phi$ 取在边界值，并要求一个在六十年间近乎线性衰减的增长缺口，而 $b(\hat\theta)$ 给出的是 $\phi = 0.86$。

由于该似然没有极大值，韩国的 $LR_T$ 没有一个不受边界约束的值，我们所报告的 $22.4$ 是在 $\phi \leq 0.999$ 处取得的值。

自助法施加了相同的约束，因此即便该统计量不是无边界约束的，检验仍然是有效的。

新加坡的统计量也全部落在"其他"部分，而且数值很小。

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Simulated null distribution of $LR_T$
    name: fig-rp-test
---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, c in zip(axes, data):
    observed, null, p_value = results[c]
    ax.hist(null, bins=30, density=True, alpha=0.6, label="null distribution")
    ax.axvline(observed, color="k", lw=2,
               label=f"observed ({observed:.1f})")
    ax.axvline(np.percentile(null, 95), color="r", ls="--", lw=1.2,
               label="95th percentile")
    ax.set_title(f"{NAMES[c]}, p = {p_value:.3f}")
    ax.set_xlabel("$LR_T$")
    ax.set_xlim(0, max(observed, np.percentile(null, 99)) * 1.1)
axes[0].set_ylabel("density")
axes[0].legend(fontsize=8)
plt.show()
```

我们在所有人工样本中都固定 $\hat\theta$，而不是在每一个样本上重新估计它。

重新估计通常会提高每一个人工样本上的 $\ell_T(b(\theta))$，从而降低模拟出的统计量，而实际观测到的统计量本已受益于一个在其自身数据上拟合出来的 $\hat\theta$。

这两种效应都会相对于观测统计量提高临界值，所以该检验的倾向是偏保守，不易拒绝原假设。

该检验以 $\alpha$、$\beta$、$\gamma$ 和 $\delta$ 为条件，萨金特和杨对这些参数是固定而非估计的，所以它所询问的是三个自由参数能否使该校准与数据相调和，而不是是否存在某个拉姆齐模型能做到这一点。

### 两种诊断为何不同

{ref}`rp_residual` 将韩国散度的 $92$ 百分比归因于 $B = 0$ 这一限制，而该检验将韩国的拒绝完全没有归因于这一限制。

这两者是针对不同目标度量差异的。

该散度是将拉姆齐模型与 $Q_{\hat\psi}$ 比较，而后者的 $B$ 值 $0.0056$ 来自一个在零以下不设质量的先验。

该检验是将它与数据比较，而数据的似然将 $B$ 设为零。

当先验与似然在某个参数上存在分歧时，一个针对后验的诊断与一个针对数据的诊断，在结构性模型究竟哪里出错这一问题上会给出不同的答案。

## 结语

萨金特和杨的两个阶段，先对增长率拟合一个描述性模型，然后选择拉姆齐模型的参数以匹配该拟合的三个矩。

将第二阶段理解为向描述性族的信息投影，会改变三件事情。

准则由三个统计量之间的加权距离变为一个散度，它对微小偏离所隐含的度量是描述性模型的费希尔信息，而不是一个由估计矩方差构成的对角矩阵。

该投影在每一个候选 $\theta$ 处都给出全部五个描述性参数，因此与 $\hat\psi$ 的比较能够说明结构性模型能够触及哪些参数、无法触及哪些参数。

任何 $\theta$ 都无法消除的那部分散度，变成了一个数字，而对中国和韩国而言，一个限制条件就解释了其中的绝大部分。

而估计值本身几乎没有变化。

在我们所尝试的每一个参数向量下，具有独立同分布生产率冲击的拉姆齐模型所给出的增长率，其自相关都接近 $-0.48$，而这三个矩并没有对它提出其他要求。

似然比检验在百分之五的显著性水平上拒绝了中国和韩国的模型，而未拒绝新加坡的模型。

该检验与该散度在中国问题上意见一致，而在韩国问题上出现分歧,原因正如 {ref}`rp_test` 所阐述的那样。

{ref}`rp_ex3` 使生产率冲击具有持续性，并发现在 $\rho = 0.99$ 时持续性能将自相关移动到 $+0.30$，仍未达到中国的 $+0.57$。

{doc}`specification_tests` 发展了这一类检验，{doc}`approximation_errors` 研究了一个投影所舍弃的内容。

{doc}`divergence_measures` 和 {doc}`likelihood_ratio_process` 从另一个角度处理同样的问题，询问一个样本需要多大，似然比才能区分两个相隔给定散度的模型。

## 练习

```{exercise}
:label: rp_ex1

本练习建立本讲座所使用的描述性族的三个性质。

1. 证明 $\Sigma(\psi) = L(\psi)L(\psi)^\top$，其中 $L$ 如 {eq}`rp_gaussian` 所示，并由此得出 $\log\det\Sigma(\psi) = 2T\log F$。

2. 证明当 $k \geq 1$ 时 $\operatorname{Cov}(\Delta y_1, \Delta y_{1+k}) = BF\phi^{k-1}$，且对于更晚的一对数据，自协方差还带有额外的一项 $B^2\phi^k(1-\phi^{2(i-1)})/(1-\phi^2)$。由此得出：当 $B \geq 0$、$F > 0$ 且 $0 < \phi < 1$ 时，该族无法产生负的自协方差。

3. 用数值方法验证上述两个结论，并验证将 `whiten` 应用于一条模拟路径能够恢复出生成该路径的冲击。

4. 解释为什么向该族的 m-投影仅通过所投影分布的均值向量和协方差矩阵依赖于该分布，以及为什么 $Q_{\psi}$ 的投影就是 $Q_\psi$ 本身。

```

```{solution-start} rp_ex1
:class: dropdown
```

*第一部分。* 将 {eq}`rp_amf` 向前求解得到 $\Delta y_{i} = \nu + \phi^{i-1}x_0 + F z_i + B\sum_{j<i}\phi^{i-1-j}z_j$，于是 $\Delta y = m(\psi) + L z$，其中 $z \sim \mathcal{N}(0, I)$，而 $L$ 如上所示。

因此 $\Sigma = LL^\top$，而由于 $L$ 是对角线为常数的三角矩阵，$\det \Sigma = (\det L)^2 = F^{2T}$。

*第二部分。* $L$ 的第 $i$ 行以 $F$ 加载 $z_i$，并对 $j<i$ 以 $B\phi^{i-1-j}$ 加载 $z_j$。

第 $i$ 行和第 $i+k$ 行共享满足 $j \leq i$ 的冲击 $z_j$，所以

$$
\operatorname{Cov}(\Delta y_i, \Delta y_{i+k}) = BF\phi^{k-1} + B^2 \sum_{j<i} \phi^{i-1-j}\phi^{i+k-1-j} ,
$$

其中当 $B \geq 0$ 且 $F > 0$ 时每一项都是非负的。

对 $i = 1$ 而言，该求和为空，自协方差恰为 $BF\phi^{k-1}$。

*第三部分。*

```{code-cell} ipython3
ψ_e = AMF(0.04, 0.85, 0.012, 0.03, 0.06)
T_e = 10
Σ_e = amf_cov(ψ_e, T_e)

print(f"log det Σ: {np.linalg.slogdet(Σ_e)[1]:.8f}, "
      f"2T log F: {2 * T_e * np.log(ψ_e.F):.8f}")
print(f"first-row autocovariances: {np.round(Σ_e[0, 1:4], 8)}")
print(f"B F φ^(k-1):               "
      f"{np.round([ψ_e.B * ψ_e.F * ψ_e.φ ** k for k in range(3)], 8)}")
print(f"all autocovariances non-negative: {bool(np.all(Σ_e >= 0))}")

rng_e = np.random.default_rng(3)
z_e = rng_e.standard_normal(T_e)
dy_e = amf_mean(ψ_e, T_e) + amf_factor(ψ_e, T_e) @ z_e
print(f"whiten recovers the shocks: "
      f"{np.allclose(whiten(ψ_e, dy_e - amf_mean(ψ_e, T_e))[:, 0], z_e)}")
```

*第四部分。* $Q_\psi$ 的对数密度为

$$
\log q_\psi(\Delta y) = -\tfrac{T}{2}\log 2\pi - T \log F
- \tfrac{1}{2}(\Delta y - m)^\top \Sigma^{-1} (\Delta y - m) ,
$$

它是 $\Delta y$ 的二次函数。

因此它在 $P$ 下的期望仅涉及 $E_P \Delta y$ 和 $E_P \Delta y \Delta y^\top$，所以该交叉熵仅通过 $\mu_P$ 和 $S_P$ 依赖于 $P$，正如 {eq}`rp_crossent` 所展示的那样。

若 $P = Q_{\psi'}$，则 $D(P\|Q_\psi) \geq 0$，且在 $\psi = \psi'$ 处取等号，因此该投影返回 $\psi'$。

本讲座的幂等性检查将这一点验证到了小数点后八位。

```{solution-end}
```

```{exercise}
:label: rp_ex2

本练习针对一个经济体比较两种准则。

1. 利用 {eq}`rp_three` 的三个矩及其模拟得到的对应量，写出萨金特和杨的准则 $Q(\theta) = (\bar m(\theta) - \hat m)^\top W (\bar m(\theta) - \hat m)$，其中 $W$ 为单位矩阵。

2. 从萨金特和杨的估计值出发，通过最小化 $Q$ 来估计中国的 $\theta$。

3. 报告这两种估计值，以及每一种估计下的散度 $D(Q_{\hat\psi}\|Q_{b(\theta)})$ 和三个矩。

4. 解释为什么这两种准则对 $\mu$ 和 $\sigma_\xi$ 的定位如此相似，而对 $k_0$ 的定位却如此不同。

```

```{solution-start} rp_ex2
:class: dropdown
```

模拟得到的矩是讲座中 `structural_moments` 输出的三个统计量：平均增长率、均方根平均方差,以及第一期的平均增长率。

```{code-cell} ipython3
def msm_criterion(θ, c, T, W=np.eye(3)):
    "Sargent and Yang's criterion with weighting matrix W."
    μ_P, S_P = structural_moments(θ, T)
    model = np.array([μ_P.mean(), np.sqrt(np.diag(S_P).mean()), μ_P[0]])
    gap = model - three_moments(ψ_hat[c], T)
    return gap @ W @ gap

c = "CHN"
T = len(data[c])

def objective(u):
    θ = (1 + abs(u[0]), abs(u[1]), abs(u[2]))
    if not (1e-4 < θ[1] < 0.3 and 0.05 < θ[2] < 10 and θ[0] < 1.15):
        return 1e6
    return msm_criterion(θ, c, T)

u0 = np.array([θ_paper[c][0] - 1, θ_paper[c][1], θ_paper[c][2]])
res = minimize(objective, u0, method="Nelder-Mead",
               options=dict(maxiter=150, maxfev=150, fatol=1e-14, xatol=1e-7))
θ_msm = (1 + abs(res.x[0]), abs(res.x[1]), abs(res.x[2]))
```

```{code-cell} ipython3
rows = (("Sargent and Yang", θ_paper[c]), ("three moments", θ_msm),
        ("divergence", θ_kl[c]))
print(f"{'criterion':20}{'g_μ':>8}{'σ_ξ':>8}{'k0':>8}{'Q':>12}{'D':>9}"
      f"{'m1':>8}{'m2':>8}{'m3':>8}")
for name, θ in rows:
    μ_P, S_P = structural_moments(θ, T)
    mm = np.array([μ_P.mean(), np.sqrt(np.diag(S_P).mean()), μ_P[0]])
    print(f"{name:20}{100*(θ[0]-1):8.2f}{θ[1]:8.3f}{θ[2]:8.3f}"
          f"{msm_criterion(θ, c, T):12.2e}"
          f"{family_divergence(ψ_hat[c], binding(θ, T), T):9.3f}"
          f"{mm[0]:8.4f}{mm[1]:8.4f}{mm[2]:8.4f}")
print(f"\ntarget moments:     {'':24}{'':12}{'':9}"
      f"{three_moments(ψ_hat[c], T)[0]:8.4f}"
      f"{three_moments(ψ_hat[c], T)[1]:8.4f}"
      f"{three_moments(ψ_hat[c], T)[2]:8.4f}")
```

*第四部分。* 在两种准则下，平均增长率和增长的波动率都能确定 $\mu$ 和 $\sigma_\xi$，因为全要素生产率增长率进入每一个增长率，而冲击波动率进入每一个方差。

初始资本则作用于预期增长路径的形状，散度准则在每个日期都对此加以权衡，而三个矩准则仅通过 $m_3$ 一个量来概括它。

模型预期增长路径与描述性模型之间偏差的变化反映了这种取舍。

```{code-cell} ipython3
m_target = amf_mean(ψ_hat[c], T)
print(f"{'criterion':20}{'|deviation at t=1|':>20}{'RMS over t ≥ 2':>17}")
for name, θ in (("three moments", θ_msm), ("divergence", θ_kl[c])):
    d = structural_moments(θ, T)[0] - m_target
    print(f"{name:20}{abs(d[0]):>20.4f}{np.sqrt((d[1:] ** 2).mean()):>17.5f}")
```

三矩估计几乎完全匹配第一期,并在路径其余部分留下约 $0.006$ 的均方根偏差。

散度估计在第一期上偏离了 $0.013$，而将路径其余部分的偏差削减到约 $0.004$。

一个更大的 $k_0$ 是以第一期的拟合精度为代价，换取路径其余部分拟合精度的提升。

```{solution-end}
```

```{exercise}
:label: rp_ex3

拉姆齐模型中独立同分布的生产率冲击产生了负自相关的增长率。

将其替换为一个对数上的 AR(1) 过程，

$$
\log \xi_{t+1} = \rho \log \xi_t + \sigma_\eta \eta_{t+1} , \qquad \eta_{t+1} \sim \mathcal{N}(0,1) ,
$$

并将无条件标准差 $\sigma_\eta/\sqrt{1-\rho^2}$ 固定在萨金特和杨的 $\sigma_\xi$ 上，使得生产率风险的大小不随 $\rho$ 变化。

1. 用 {cite:t}`Tauchen1986` 的方法对该冲击进行离散化，在状态 $(k, \xi)$ 上求解该模型，并模拟增长率。

2. 对于中国的 $\theta$，针对 $\rho \in \{0, 0.5, 0.9, 0.99\}$，报告该模型增长率的平均滞后一期自相关以及投影 $b(\theta)$。

3. 在哪个 $\rho$ 处该投影离开边界 $B = 0$？是否存在某个 $\rho$ 能够达到中国数据中的自相关水平？

```

```{solution-start} rp_ex3
:class: dropdown
```

```{code-cell} ipython3
def tauchen(ρ, σ_η, n=7, width=3.0):
    "Discretize log ξ_{t+1} = ρ log ξ_t + σ_η η_{t+1} on n points."
    s = σ_η / np.sqrt(1 - ρ ** 2) if ρ > 0 else σ_η
    x = np.linspace(-width * s, width * s, n)
    step = x[1] - x[0]
    P = np.empty((n, n))
    for i in range(n):
        upper = (x + step / 2 - ρ * x[i]) / σ_η
        lower = (x - step / 2 - ρ * x[i]) / σ_η
        P[i] = norm.cdf(upper) - norm.cdf(lower)
        P[i, 0] = norm.cdf(upper[0])
        P[i, -1] = 1 - norm.cdf(lower[-1])
    return x, P


def stationary(P):
    w, v = np.linalg.eig(P.T)
    p = np.real(v[:, np.argmin(np.abs(w - 1))])
    return p / p.sum()
```

```{code-cell} ipython3
RamseyAR = namedtuple("RamseyAR", ("k", "ξ", "P", "β", "g", "α", "γ", "δ", "μ"))

def ramsey_ar1(μ, σ_ξ, ρ, α=0.35, β=0.96, γ=2.0, δ=0.03,
               k_min=0.05, k_max=12.0, n_k=400, n_ξ=7):
    "Ramsey model with persistent productivity, holding the unconditional sd at σ_ξ."
    if β * μ ** ((1 - γ) / (1 - α)) >= 1:
        raise ValueError("effective discount factor must be below one")
    σ_η = σ_ξ * np.sqrt(1 - ρ ** 2) if ρ > 0 else σ_ξ
    log_ξ, P = tauchen(ρ, σ_η, n_ξ)
    ξ = np.exp(log_ξ)
    ξ = ξ / (stationary(P) @ ξ)                   # normalize mean productivity to one
    return RamseyAR(k=np.linspace(k_min, k_max, n_k), ξ=ξ, P=P,
                    β=β * μ ** ((1 - γ) / (1 - α)), g=μ ** (1 / (1 - α)),
                    α=α, γ=γ, δ=δ, μ=μ)


def solve_ar1(m, tol=1e-8, max_iter=600, n_eval=25):
    "Optimistic policy iteration over the state (k, ξ)."
    resources = m.ξ[None, :] * m.k[:, None] ** m.α + (1 - m.δ) * m.k[:, None]
    c = resources[:, :, None] - m.g * m.k[None, None, :]
    R = np.where(c > 0, utility(c, m.γ), -np.inf)
    v = np.zeros((m.k.size, m.ξ.size))
    for sweep in range(max_iter):
        σ = (R + m.β * (v @ m.P.T).T[None, :, :]).argmax(axis=2)
        for _ in range(n_eval):
            cont = (v @ m.P.T).T[None, :, :]
            v_new = (np.take_along_axis(R, σ[:, :, None], 2)[:, :, 0]
                     + m.β * np.take_along_axis(cont, σ[:, :, None], 2)[:, :, 0])
            gap = np.max(np.abs(v_new - v))
            v = v_new
            if gap < tol:
                break
        if gap < tol:
            break
    return v, σ


def simulate_ar1(m, σ, k0, T, n_paths, rng):
    "Simulate growth rates when productivity follows the discretized AR(1)."
    drift = np.log(m.μ) / (1 - m.α)
    pol, cdf = m.k[σ], m.P.cumsum(axis=1)
    s = rng.choice(m.ξ.size, size=n_paths, p=stationary(m.P))
    k = np.full(n_paths, float(k0))
    log_y = np.empty((n_paths, T + 1))
    for t in range(T + 1):
        log_y[:, t] = np.log(m.ξ[s]) + m.α * np.log(k)
        if t < T:
            j = np.clip(np.searchsorted(m.k, k) - 1, 0, m.k.size - 2)
            w = np.clip((k - m.k[j]) / (m.k[j + 1] - m.k[j]), 0.0, 1.0)
            k = (1 - w) * pol[j, s] + w * pol[j + 1, s]
            s = (rng.random(n_paths)[:, None] > cdf[s]).sum(axis=1)
    return np.diff(log_y, axis=1) + drift
```

```{code-cell} ipython3
c = "CHN"
T = len(data[c])
μ_c, σ_c, k0_c = θ_kl[c]

print(f"{'ρ':>6}{'lag-1 autocorr':>16}{'ν':>9}{'φ':>8}{'B':>10}{'F':>9}")
for ρ in (0.0, 0.5, 0.9, 0.99):
    m_ar = ramsey_ar1(μ_c, σ_c, ρ)
    _, σ_ar = solve_ar1(m_ar)
    sim = simulate_ar1(m_ar, σ_ar, k0_c, T, 2000, np.random.default_rng(0))
    μ_P, S_P = sim.mean(axis=0), np.cov(sim, rowvar=False)
    b, _ = project(μ_P, S_P)
    print(f"{ρ:6.2f}{mean_autocorr(S_P):16.3f}{b.ν:9.4f}{b.φ:8.3f}"
          f"{b.B:10.5f}{b.F:9.4f}")

resid_c = data[c] - amf_mean(ψ_hat[c], T)
print(f"\nChina: fitted B = {ψ_hat[c].B:.5f}, data autocorrelation around "
      f"the fitted mean path = {np.corrcoef(resid_c[:-1], resid_c[1:])[0, 1]:.3f}")
```

持续性使该模型的自相关从约 $-0.48$ 移向零，然后超过零。

该投影在 $\rho = 0.9$ 和 $\rho = 0.99$ 之间离开边界，此时它所选择的 $B$ 仍比中国拟合值 $0.0139$ 低一个数量级。

没有任何 $\rho$ 值能够达到中国偏差中 $0.57$ 的自相关水平，并且在保持无条件方差固定的情况下提高 $\rho$，会使创新项 $\sigma_\eta$ 收缩，这会降低 $F$，从而低估增长的波动率。

持续性的生产率将模型推向了正确的方向，但还不够远。

一个对 $A_t$ 增长率而非其水平的冲击可能会表现得更好，因为这将把一个单位根引入对数产出中，并使增长率本身具有持续性,而非均值回复的特性。

这正是可加泛函分解中的鞅分量，而使拉姆齐模型具备这样一个鞅分量是自然的下一步。

```{solution-end}
```


```{exercise}
:label: rp_ex4

本讲座采用了萨金特和杨的后验中位数作为 $\hat\psi$，而不是极大似然估计。

本练习展示了这一选择为何重要。

1. 对每个经济体，从多个起始值出发，在 $\psi$ 上最大化增长路径在 {eq}`rp_amf` 下的对数似然，并将该最大值与 $\hat\psi$ 处的值进行比较。

2. 报告韩国的最大化估计值。$\nu$、$x_0$ 和 $\phi$ 发生了什么变化？

3. 沿 $\nu$ 追踪韩国的剖面对数似然，在其他四个参数上进行最大化。该剖面具有什么形状？

4. 解释萨金特和杨的哪一个先验消除了这个问题，以及这对本讲座所计算的散度意味着什么。

```

```{solution-start} rp_ex4
:class: dropdown
```

*第一和第二部分。*

```{code-cell} ipython3
def fit_mle(dy, starts=(0.3, 0.7, 0.95)):
    "Maximize the descriptive model's log likelihood over ψ."
    def negative(u):
        ψ = AMF(u[0], 1 / (1 + np.exp(-u[1])), abs(u[2]), abs(u[3]), u[4])
        return -amf_loglike(ψ, dy)
    best = None
    for φ0 in starts:
        res = minimize(negative, [0.03, np.log(φ0 / (1 - φ0)), 0.01, 0.03, dy[0] - 0.03],
                       method="Nelder-Mead",
                       options=dict(maxiter=40000, maxfev=40000,
                                    fatol=1e-12, xatol=1e-10))
        if best is None or res.fun < best.fun:
            best = res
    u = best.x
    return AMF(u[0], 1 / (1 + np.exp(-u[1])), abs(u[2]), abs(u[3]), u[4]), -best.fun


print(f"{'':14}{'log L at ψ̂':>12}{'max log L':>11}{'gap':>7}"
      f"{'ν at max':>11}{'φ at max':>10}{'x0 at max':>11}")
for c, dy in data.items():
    ψ_mle, ll_max = fit_mle(dy)
    print(f"{NAMES[c]:14}{amf_loglike(ψ_hat[c], dy):12.2f}{ll_max:11.2f}"
          f"{ll_max - amf_loglike(ψ_hat[c], dy):7.2f}"
          f"{ψ_mle.ν:11.3f}{ψ_mle.φ:10.3f}{ψ_mle.x0:11.3f}")
```

对中国而言，该最大值在后验中位数之上约半个对数点，且最大化估计值是一个普通的参数向量。

对韩国而言，最大化过程使 $\phi$ 趋向于一，$\nu$ 趋向于一个很大的负数，$x_0$ 趋向于一个大小几乎相同的大正数，而所带来的提升只有约三个对数点。

*第三部分。* 在 $\phi = 1$ 时，均值路径 $\nu + \phi^t x_0$ 变为常数 $\nu + x_0$，因此只有该和是可识别的，而似然函数沿着使该和保持不变的直线是平坦的。

```{code-cell} ipython3
dy_kor = data["KOR"]

def profile_ν(dy, ν):
    "Maximized log likelihood at a fixed ν."
    def negative(u):
        ψ = AMF(ν, 1 / (1 + np.exp(-u[0])), abs(u[1]), abs(u[2]), u[3])
        return -amf_loglike(ψ, dy)
    best = min((minimize(negative, [np.log(φ0 / (1 - φ0)), 0.01, 0.03, dy[0] - ν],
                         method="Nelder-Mead",
                         options=dict(maxiter=20000, maxfev=20000,
                                      fatol=1e-10, xatol=1e-8))
                for φ0 in (0.7, 0.95)), key=lambda r: r.fun)
    return -best.fun


ν_grid = np.array([-2.0, -0.5, -0.1, 0.0, 0.013, 0.05])
prof = np.array([profile_ν(dy_kor, v) for v in ν_grid])
print(f"{'ν':>8}{'profile log L':>16}{'relative to max':>18}")
for v, l in zip(ν_grid, prof):
    print(f"{v:8.3f}{l:16.2f}{l - prof.max():18.2f}")
```

该剖面在整个网格上都是递减的，因此该似然函数在 $\nu$ 上没有最大化点：随着 $\nu$ 沿着这条脊线下降，它持续上升。

从 $\nu = -2.0$ 到 $\nu = -0.1$ 之间，它只损失了半个对数点，所以数据几乎无法区分每年相差近两百个百分点的长期增长率。

*第四部分。* 有两个先验消除了这个问题。

对 $x_0$ 和 $\nu$ 设定标准差均为 $0.5$ 的正态先验，使得该脊线上的较大值变得极不可能：在 $\nu = -2$ 处，这两者合计付出约十七个对数点的代价，这远超似然函数所能提供的三个对数点。

对 $\phi$ 设定的平坦先验所起的作用较小，因为在 $\phi = 0.9999$ 处仍可以到达该脊线。

两者共同在该似然函数无法区分的一条脊线上选取了一个点，这正是韩国的 $\hat\psi$ 获得 $\nu = 0.013$ 和 $\phi = 0.9843$ 的方式。

本讲座为韩国所报告的每一个散度，都是针对那一个点来衡量的。

{ref}`rp_residual` 对 $B$ 也展示了同样的情形：该投影所比较的量都是后验对象，一次设定搜索应当报告这些量中有多少是由先验而非数据所提供的。

```{solution-end}
```