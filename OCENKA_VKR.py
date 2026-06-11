"""
=============================================================
 Оценивание скорости сходимости эмпирических функций
 распределения к теоретическим.

 Распределения : равномерное U(0,1), нормальное N(0,1),
                 экспоненциальное Exp(1), Коши Cauchy(0,1)
 Метрики       : D_n  — статистика Колмогорова (L∞)
                 W²_n — статистика Крамера–фон Мизеса (L²)
=============================================================
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import uniform, norm, expon, cauchy, kstwobign

np.random.seed(42)

N_VALUES      = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
N_SIMULATIONS = 1000   # повторений Монте-Карло
ALPHA         = 0.05   # уровень значимости для полос ДКВ

DISTRIBUTIONS = {
    "Равномерное U(0,1)":      uniform(loc=0, scale=1),
    "Нормальное N(0,1)":       norm(loc=0, scale=1),
    "Экспоненциальное Exp(1)": expon(loc=0, scale=1),
    "Коши Cauchy(0,1)":        cauchy(loc=0, scale=1),
}
COLORS = {
    "Равномерное U(0,1)":      "#2196F3",
    "Нормальное N(0,1)":       "#4CAF50",
    "Экспоненциальное Exp(1)": "#FF9800",
    "Коши Cauchy(0,1)":        "#F44336",
}

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "figure.dpi":     120,
})

def xlimits(label, sample):
    """Разумные границы отображения для каждого распределения."""
    if label.startswith("Коши"):
        return min(np.percentile(sample, 1), -6), max(np.percentile(sample, 99), 6)
    elif label.startswith("Равно"):
        return -0.1, 1.1
    elif label.startswith("Экспо"):
        return -0.2, max(np.percentile(sample, 99), 6)
    else:
        return -4.5, 4.5


def statist_Dn(sample, dist):
    """
    Статистика Колмогорова:
        D_n = sup_x |F_n(x) − F(x)|
    Вычисляется точно в точках выборки.
    """
    n  = len(sample)
    xs = np.sort(sample)
    F  = dist.cdf(xs)
    upper = np.arange(1, n + 1) / n   # F_n(x)  = k/n
    lower = np.arange(0, n)     / n   # F_n(x−) = (k−1)/n
    return float(max(np.max(np.abs(upper - F)),
                     np.max(np.abs(lower - F))))


def statist_Wn2(sample, dist):
    """
    Статистика Крамера–фон Мизеса (омега-квадрат):
        W²_n = (1/n) · Σ [F(X_(k)) − (2k−1)/(2n)]²  +  1/(12n²)
    Скорость сходимости: М[W²_n] ~ 1/(6n).
    """
    n  = len(sample)
    xs = np.sort(sample)
    F  = dist.cdf(xs)
    k  = np.arange(1, n + 1)
    return float(np.sum((F - (2*k - 1) / (2*n))**2) / n + 1.0 / (12*n**2))


def monte_carlo(dist, n, n_sim=N_SIMULATIONS):
    """Оценка М и std для D_n и W²_n методом Монте-Карло."""
    Dn_v  = np.empty(n_sim)
    Wn2_v = np.empty(n_sim)
    for i in range(n_sim):
        s = dist.rvs(n)
        Dn_v[i]  = statist_Dn(s,  dist)
        Wn2_v[i] = statist_Wn2(s, dist)
    return (Dn_v.mean(),  Dn_v.std(),
            Wn2_v.mean(), Wn2_v.std())


def dkw_epsilon(n, alpha=ALPHA):
    """Ширина (1−α)-доверительной полосы ДКВ: ε = √(ln(2/α)/(2n))."""
    return np.sqrt(np.log(2.0 / alpha) / (2.0 * n))


def asym_Dn(n):
    """Теоретическая асимптотика E[D_n] ≈ √(π/(4n))."""
    return np.sqrt(np.pi / (4.0 * np.asarray(n, float)))


def asym_Wn2(n):
    """Теоретическая асимптотика E[W²_n] ≈ 1/(6n)."""
    return 1.0 / (6.0 * np.asarray(n, float))


def plot1_emp_and_ter():
    """
    На каждом графике теор. ФР, ЭФР, доверительная полоса ДКВ.
    В заголовке D_n и W²_n для данной выборки.
    """
    sample_sizes = [20, 100, 500]
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), constrained_layout=True)
    fig.suptitle("ЭФР и теоретическая ФР при различных объёмах выборки",
                 fontsize=15, fontweight="bold")

    for row, (label, dist) in enumerate(DISTRIBUTIONS.items()):
        color = COLORS[label]
        for col, n in enumerate(sample_sizes):
            ax = axes[row, col]
            s  = dist.rvs(n)
            xs = np.sort(s)
            lo, hi = xlimits(label, s)
            xg = np.linspace(lo, hi, 600)

            # теоретическая ФР
            ax.plot(xg, dist.cdf(xg), color="black", lw=2,
                    label="F(x) теор.", zorder=3)

            # ЭФР
            Fn = np.arange(1, n + 1) / n
            ax.step(xs, Fn, where="post", color=color,
                    lw=1.8, alpha=0.9, label="Fₙ(x)", zorder=2)

            # доверительная полоса ДКВ
            eps    = dkw_epsilon(n)
            Fn_grid = np.array([np.mean(s <= xi) for xi in xg])
            ax.fill_between(xg,
                            np.clip(Fn_grid - eps, 0, 1),
                            np.clip(Fn_grid + eps, 0, 1),
                            alpha=0.18, color=color, label=f"ДКВ ±{eps:.3f}")

            Dn  = statist_Dn(s,  dist)
            Wn2 = statist_Wn2(s, dist)
            ax.set_title(f"{label}\nn={n}   Dₙ={Dn:.4f}   W²ₙ={Wn2:.5f}",
                         fontsize=10)
            ax.set_xlabel("x"); ax.set_ylabel("F(x)")
            ax.set_xlim(lo, hi); ax.set_ylim(-0.05, 1.05)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    plt.savefig("plot1_emp_or_teor.png", bbox_inches="tight")
    print("  Сохранён: plot1_emp_or_teor.png")
    plt.close()

def plot2_odna_vyborka():
    """
    Лог-лог графики D_n и W²_n для одной выборки при каждом n из N_VALUES.
    Пунктир — теоретическая асимптотика.
    """
    n_arr = np.array(N_VALUES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    fig.suptitle("Статистики Dₙ и W²ₙ для одной реализации выборки (лог-лог шкала)",
                 fontsize=13, fontweight="bold")

    for label, dist in DISTRIBUTIONS.items():
        color = COLORS[label]
        Dn_v  = [statist_Dn(dist.rvs(n),  dist) for n in n_arr]
        Wn2_v = [statist_Wn2(dist.rvs(n), dist) for n in n_arr]
        ax1.plot(n_arr, Dn_v,  "o-", color=color, lw=1.8, markersize=5,
                 label=label, alpha=0.85)
        ax2.plot(n_arr, Wn2_v, "s-", color=color, lw=1.8, markersize=5,
                 label=label, alpha=0.85)

    ax1.plot(n_arr, asym_Dn(n_arr),  "k--", lw=1.6, label="√(π/(4n)) — теория")
    ax2.plot(n_arr, asym_Wn2(n_arr), "k--", lw=1.6, label="1/(6n) — теория")

    for ax, title, ylabel in [
        (ax1, "Статистика Колмогорова Dₙ  ",         "Dₙ"),
        (ax2, "Статистика Крамера–Мизеса-Смирнова W²ₙ  ", "W²ₙ"),
    ]:
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("n (лог. шкала)"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.legend()

    plt.savefig("plot2_odna_vyborka.png", bbox_inches="tight")
    print("  Сохранён: plot2_odna_vyborka.png")
    plt.close()


def plot3_MDn_vs_n():
    """
    М[D_n] и М[W²_n] по N_SIMULATIONS повторений.
    Левый столбец — линейная шкала, правый — лог-лог.
    Закрашенная область — ±std.
    """
    n_arr = np.array(N_VALUES)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    fig.suptitle(f"M(Dₙ) и M(W²ₙ) по {N_SIMULATIONS} повторениям Монте-Карло",
                 fontsize=13, fontweight="bold")

    for label, dist in DISTRIBUTIONS.items():
        color = COLORS[label]
        print(f"    {label} ...")
        res   = [monte_carlo(dist, n) for n in n_arr]
        Dn_m  = np.array([r[0] for r in res])
        Dn_s  = np.array([r[1] for r in res])
        Wn2_m = np.array([r[2] for r in res])
        Wn2_s = np.array([r[3] for r in res])

        kw = dict(lw=2, markersize=5, alpha=0.9)
        # E[Dn]
        for ax in [axes[0, 0], axes[0, 1]]:
            ax.plot(n_arr, Dn_m, "o-", color=color, label=label, **kw)
        axes[0, 0].fill_between(n_arr, Dn_m - Dn_s, Dn_m + Dn_s,
                                alpha=0.13, color=color)
        # E[Wn2]
        for ax in [axes[1, 0], axes[1, 1]]:
            ax.plot(n_arr, Wn2_m, "s-", color=color, label=label, **kw)
        axes[1, 0].fill_between(n_arr,
                                np.maximum(Wn2_m - Wn2_s, 0),
                                Wn2_m + Wn2_s,
                                alpha=0.13, color=color)

    # теоретические асимптотики
    for ax in [axes[0, 0], axes[0, 1]]:
        ax.plot(n_arr, asym_Dn(n_arr),  "k--", lw=1.8, label="√(π/(4n))")
    for ax in [axes[1, 0], axes[1, 1]]:
        ax.plot(n_arr, asym_Wn2(n_arr), "k--", lw=1.8, label="1/(6n)")

    configs = [
        (axes[0, 0], "M(Dₙ) — линейная шкала",        "n",        "M(Dₙ)",  False),
        (axes[0, 1], "M(Dₙ) — логарифмическая шкала",  "n (лог.)", "M(Dₙ)",  True),
        (axes[1, 0], "M(W²ₙ) — линейная шкала",        "n",        "M(W²ₙ)", False),
        (axes[1, 1], "M(W²ₙ) — логарифмическая шкала", "n (лог.)", "M(W²ₙ)", True),
    ]
    for ax, title, xl, yl, log in configs:
        ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.legend()
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")

    plt.savefig("plot3_MDn_or_n.png", bbox_inches="tight")
    print("  Сохранён: plot3_MDn_or_n.png")
    plt.close()


def plot4_normirovann():
    """
    При n=200: гистограмма √n·D_n vs плотность Колмогорова (левый столбец)
               гистограмма  n·W²_n vs теор. среднее 1/6 (правый столбец).
    """
    n_fixed = 200
    fig, axes = plt.subplots(4, 2, figsize=(13, 18), constrained_layout=True)
    fig.suptitle(
        f"Нормированные статистики при n = {n_fixed}\n"
        "Левый: √n · Dₙ → распр. Колмогорова  |  "
        "Правый: n · W²ₙ  (теор. среднее = 1/6 ≈ 0.167)",
        fontsize=12, fontweight="bold"
    )

    x_kol   = np.linspace(0, 3, 400)
    pdf_kol = kstwobign.pdf(x_kol)

    for row, (label, dist) in enumerate(DISTRIBUTIONS.items()):
        color = COLORS[label]
        Dn_n  = np.empty(N_SIMULATIONS)
        Wn2_n = np.empty(N_SIMULATIONS)
        for i in range(N_SIMULATIONS):
            s = dist.rvs(n_fixed)
            Dn_n[i]  = np.sqrt(n_fixed) * statist_Dn(s,  dist)
            Wn2_n[i] = n_fixed           * statist_Wn2(s, dist)

        #левый: √n·D_n
        ax = axes[row, 0]
        ax.hist(Dn_n, bins=45, density=True,
                color=color, alpha=0.55, edgecolor="white",
                label="√n·Dₙ  эмп.")
        ax.plot(x_kol, pdf_kol, "k-", lw=2, label="Распр. Колмогорова")
        ax.axvline(Dn_n.mean(), color=color, lw=1.8, ls="--",
                   label=f"среднее = {Dn_n.mean():.3f}")
        ax.set_xlim(0, 3)
        ax.set_title(f"{label}\n√n · Dₙ", fontsize=10)
        ax.set_xlabel("√n · Dₙ"); ax.set_ylabel("Плотность")
        ax.legend(fontsize=8)
        ax.text(0.97, 0.95,
                f"mean = {Dn_n.mean():.3f}\nstd  = {Dn_n.std():.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        #правый: n·W²_n
        ax = axes[row, 1]
        q99 = np.percentile(Wn2_n, 99)
        ax.hist(Wn2_n, bins=45, density=True,
                color=color, alpha=0.55, edgecolor="white",
                label="n · W²ₙ  эмп.")
        ax.axvline(Wn2_n.mean(), color=color, lw=1.8, ls="--",
                   label=f"среднее = {Wn2_n.mean():.3f}")
        ax.axvline(1/6, color="black", lw=2, ls=":",
                   label="теор. среднее = 1/6")
        ax.set_xlim(0, min(q99 * 1.3, 1.5))
        ax.set_title(f"{label}\nn · W²ₙ", fontsize=10)
        ax.set_xlabel("n · W²ₙ"); ax.set_ylabel("Плотность")
        ax.legend(fontsize=8)
        ax.text(0.97, 0.95,
                f"mean = {Wn2_n.mean():.3f}\nstd  = {Wn2_n.std():.3f}\n"
                f"теор = {1/6:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    plt.savefig("plot4_normirovann.png", bbox_inches="tight")
    print("  Сохранён: plot4_normirovann.png")
    plt.close()


def plot5_dkw_polos():
    """
    Для каждого распределения при n=100
    ЭФР, теор. ФР и 95%-доверительная полоса ДКВ.
    D_n, W²_n и ε.
    """
    n = 100
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    fig.suptitle(f"Доверительные полосы ДКВ (уровень {int((1-ALPHA)*100)}%,  n = {n})",
                 fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for idx, (label, dist) in enumerate(DISTRIBUTIONS.items()):
        color = COLORS[label]
        ax    = axes[idx]
        s     = dist.rvs(n)
        xs    = np.sort(s)
        eps   = dkw_epsilon(n)
        lo, hi = xlimits(label, s)
        xg    = np.linspace(lo, hi, 700)
        Fn_g  = np.array([np.mean(s <= xi) for xi in xg])

        ax.fill_between(xg,
                        np.clip(Fn_g - eps, 0, 1),
                        np.clip(Fn_g + eps, 0, 1),
                        alpha=0.22, color=color, label=f"ДКВ-полоса ±{eps:.3f}")
        ax.plot(xg, np.clip(Fn_g - eps, 0, 1), "--", color=color, lw=1.2, alpha=0.7)
        ax.plot(xg, np.clip(Fn_g + eps, 0, 1), "--", color=color, lw=1.2, alpha=0.7)
        ax.step(xs, np.arange(1, n + 1) / n, where="post",
                color=color, lw=1.8, label="Fₙ(x)")
        ax.plot(xg, dist.cdf(xg), "k-", lw=2, label="F(x) теор.")

        Dn  = statist_Dn(s, dist)
        Wn2 = statist_Wn2(s, dist)
        ax.set_title(f"{label}\nDₙ = {Dn:.4f}   W²ₙ = {Wn2:.5f}   ε = {eps:.4f}")
        ax.set_xlabel("x"); ax.set_ylabel("F(x)")
        ax.set_xlim(lo, hi); ax.set_ylim(-0.05, 1.05)
        ax.legend()

    plt.savefig("plot5_dkw_polos.png", bbox_inches="tight")
    print("  Сохранён: plot5_dkw_polos.png")
    plt.close()

def plot6_convergence():
    """
    - Верхние М[статистика] / теор.асимптотика vs n
      (если кривая → 1, распределение вышло на асимптотику)
    - Нижни: ln(М[статистика]) vs ln(n) с МНК-наклонами
      (теор. наклон: −0.5 для D_n, −1.0 для W²_n)
    """
    n_arr  = np.array(N_VALUES)
    log_n  = np.log(n_arr)

    all_Dn_m  = {}
    all_Wn2_m = {}
    for label, dist in DISTRIBUTIONS.items():
        print(f"    {label} ...")
        res = [monte_carlo(dist, n, n_sim=600) for n in n_arr]
        all_Dn_m[label]  = np.array([r[0] for r in res])
        all_Wn2_m[label] = np.array([r[2] for r in res])

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    fig.suptitle("Скорость сходимости двух метрик для четырёх распределений",
                 fontsize=14, fontweight="bold")

    ax_norm_Dn  = axes[0, 0]   # М[Dn]  / asym_Dn
    ax_norm_Wn2 = axes[0, 1]   # М[Wn2] / asym_Wn2
    ax_slope_Dn  = axes[1, 0]  # ln(М[Dn])  vs ln(n)
    ax_slope_Wn2 = axes[1, 1]  # ln(М[Wn2]) vs ln(n)

    intercepts_Dn  = []
    intercepts_Wn2 = []

    for label, dist in DISTRIBUTIONS.items():
        color  = COLORS[label]
        Dn_m   = all_Dn_m[label]
        Wn2_m  = all_Wn2_m[label]

        # нормировка на теор. асимптотику
        ax_norm_Dn.plot(n_arr,  Dn_m  / asym_Dn(n_arr),  "o-", color=color,
                        lw=2, markersize=5, label=label, alpha=0.9)
        ax_norm_Wn2.plot(n_arr, Wn2_m / asym_Wn2(n_arr), "s-", color=color,
                         lw=2, markersize=5, label=label, alpha=0.9)

        #МНК наклоны
        log_Dn  = np.log(Dn_m)
        log_Wn2 = np.log(Wn2_m)
        cD  = np.polyfit(log_n, log_Dn,  1)
        cW  = np.polyfit(log_n, log_Wn2, 1)
        intercepts_Dn.append(cD[1])
        intercepts_Wn2.append(cW[1])

        ax_slope_Dn.plot(log_n,  log_Dn,  "o",  color=color, markersize=6, alpha=0.8)
        ax_slope_Dn.plot(log_n,  np.poly1d(cD)(log_n),  "-", color=color, lw=2,
                         label=f"{label}  (наклон = {cD[0]:.3f})")

        ax_slope_Wn2.plot(log_n, log_Wn2, "s",  color=color, markersize=6, alpha=0.8)
        ax_slope_Wn2.plot(log_n, np.poly1d(cW)(log_n), "-", color=color, lw=2,
                          label=f"{label}  (наклон = {cW[0]:.3f})")

    # горизонталь y = 1 (идеальная асимптотика)
    ax_norm_Dn.axhline(1.0,  color="black", lw=1.8, ls="--", label="y = 1 (теория)")
    ax_norm_Wn2.axhline(1.0, color="black", lw=1.8, ls="--", label="y = 1 (теория)")

    # теоретические прямые с усреднённым
    int_Dn  = np.mean(intercepts_Dn)
    int_Wn2 = np.mean(intercepts_Wn2)
    ax_slope_Dn.plot(log_n,  -0.5 * log_n + int_Dn,  "k--", lw=1.8,
                     label="теор. наклон −0.5")
    ax_slope_Wn2.plot(log_n, -1.0 * log_n + int_Wn2, "k--", lw=1.8,
                      label="теор. наклон −1.0")

    # оформление верхних графиков
    for ax, stat, asym_label in [
        (ax_norm_Dn,  "Dₙ  ",  "M(Dₙ) / √(π/(4n))"),
        (ax_norm_Wn2, "W²ₙ ", "M(W²ₙ) / (1/(6n))"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("n (лог. шкала)"); ax.set_ylabel(asym_label)
        ax.set_title(f"{stat}: нормировка на теор. асимптотику\n"
                     "(y → 1 означает выход на асимптотический режим)")
        ax.set_ylim(0.6, 2.8)
        ax.legend()

    # оформление нижних графиков
    for ax, stat, ylabel, theor in [
        (ax_slope_Dn,  "Dₙ  — скорость O(1/√n)", "ln(M(Dₙ))",  "−0.5"),
        (ax_slope_Wn2, "W²ₙ — скорость O(1/n)",  "ln(M(W²ₙ))", "−1.0"),
    ]:
        ax.set_xlabel("ln(n)"); ax.set_ylabel(ylabel)
        ax.set_title(f"{stat}\n(теор. наклон = {theor})")
        ax.legend()

    plt.savefig("plot6_naklon.png", bbox_inches="tight")
    print("  Сохранён: plot6_naklon.png")
    plt.close()


def print_summary_table():
    sep  = "=" * 88
    sep2 = "-" * 88
    hdr  = f"{'n':>6}  {'Равномерное':>13}  {'Нормальное':>13}  " \
           f"{'Экспоненц.':>13}  {'Коши':>13}  {'Теория':>10}"

    print(f"\n{sep}")
    print("  СВОДНАЯ ТАБЛИЦА   M(Dₙ)   (500 повторений Монте-Карло)")
    print(sep); print(hdr); print(sep2)
    for n in N_VALUES:
        row = f"{n:>6}  "
        for dist in DISTRIBUTIONS.values():
            m, *_ = monte_carlo(dist, n, n_sim=500)
            row += f"{m:>13.5f}  "
        row += f"{asym_Dn(n):>10.5f}"
        print(row)

    print(f"\n{sep}")
    print("  СВОДНАЯ ТАБЛИЦА   M(W²ₙ)   (500 повторений Монте-Карло)")
    print(sep); print(hdr); print(sep2)
    for n in N_VALUES:
        row = f"{n:>6}  "
        for dist in DISTRIBUTIONS.values():
            res = monte_carlo(dist, n, n_sim=500)
            row += f"{res[2]:>13.6f}  "
        row += f"{asym_Wn2(n):>10.6f}"
        print(row)

    print(sep)
    print("  Теория Dₙ : √(π/(4n))  |  Теория W²ₙ : 1/(6n)\n")

if __name__ == "__main__":
    print("=" * 58)
    print("  Скорость сходимости ЭФР: Dₙ и W²ₙ (омега-квадрат)")
    print("=" * 58)

    plot1_emp_and_ter()
    plot2_odna_vyborka()

    plot3_MDn_vs_n()
    plot4_normirovann()

    plot5_dkw_polos()
    plot6_convergence()

    print("\n[Таблица] Сводные таблицы M(Dₙ) и M(W²ₙ) ...")
    print_summary_table()

    print("Готово! Все графики сохранены в текущую папку.")