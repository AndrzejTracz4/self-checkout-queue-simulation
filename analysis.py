import math
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")   # rysujemy do plików PNG, bez otwierania okien
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import pos_data
from experiments import VARIANTS, confidence_interval, replicate

RESULTS = pos_data.RESULTS_DIR
FIGURES = pos_data.BASE_DIR / "figures"   # poza results/, żeby wykresy trafiły do repozytorium
ALPHA = 0.05
SMALL_DIFF_S = 30.0       # H3: różnica czekania uznana za małą (założenie)


def rate_from_share(share):
    # udział transakcji z co najmniej jednym wezwaniem -> średnia rozkładu Poissona
    # P(K >= 1) = 1 - e^(-nu), więc nu = -ln(1 - P)
    return -math.log(1 - share)


# scenariusze interwencji asystenta (H2 i odporność wniosku H1)
# w nazwie: udział transakcji z co najmniej jednym wezwaniem × średni czas interwencji;
# główny i pesymistyczny mają nu = 0,1 wezwania na transakcję (ECR), czyli 1 - e^(-0,1) = 9,5% transakcji
SCENARIOS = {
    "POS 1,33% × 143 s": {"intervention_rate": rate_from_share(0.0133), "intervention_mean_s": 143.0},
    "główny 9,5% × 30 s": {"intervention_rate": 0.1, "intervention_mean_s": 30.0},
    "częste 23,4% × 30 s": {"intervention_rate": rate_from_share(0.234), "intervention_mean_s": 30.0},
    "pesymistyczny 9,5% × 143 s": {"intervention_rate": 0.1, "intervention_mean_s": 143.0},
}
MAIN_SCENARIO = "główny 9,5% × 30 s"

# wygląd wykresów: stały kolor i znacznik dla każdego wariantu
COLORS = {"W0": "#2a78d6", "W1": "#eb6834", "W2": "#1baf7a", "W3": "#eda100", "W4": "#e87ba4"}
MARKERS = {"W0": "o", "W1": "s", "W2": "^", "W3": "D", "W4": "v"}
LABELS = {"W0": "W0 (stan obecny)", "W1": "W1 (+asystent)", "W2": "W2 (+kasa tradycyjna)",
          "W3": "W3 (+SCO)", "W4": "W4 (+SCO +asystent)"}
INK, QUIET, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


# --- statystyka ---

def paired_test(x, y):
    # x, y: wyniki dwóch wariantów w tych samych replikacjach (indeks = numer replikacji)
    d = (x - y).dropna()
    mean, half = confidence_interval(d)
    if np.isclose(d.std(ddof=1), 0):
        # identyczne wyniki w każdej parze: brak różnicy, testu nie da się policzyć
        return {"diff": mean, "ci": half, "p_t": 1.0, "p_wilcoxon": 1.0}
    p_t = stats.ttest_rel(x[d.index], y[d.index]).pvalue
    p_w = stats.wilcoxon(d).pvalue
    return {"diff": mean, "ci": half, "p_t": p_t, "p_wilcoxon": p_w}


def significant(test):
    return test["p_t"] < ALPHA and test["p_wilcoxon"] < ALPHA


def pick(results, variant, metric, level=None):
    # wyniki jednego wariantu jako Series z numerem replikacji w indeksie
    rows = results[results["variant"] == variant]
    if level is not None:
        rows = rows[np.isclose(rows["level"], level)]
    return rows.set_index("rep")[metric]


def describe(test, unit):
    return (f"{test['diff']:+.1f} ± {test['ci']:.1f} {unit} "
            f"(t: p = {test['p_t']:.3g}, Wilcoxon: p = {test['p_wilcoxon']:.3g})")


# --- analiza wrażliwości ---

def scenario_runs(variants, arrivals, **changes):
    # wszystkie scenariusze interwencji dla wybranych wariantów
    rows = []
    for scenario, values in SCENARIOS.items():
        for name in variants:
            p = replace(VARIANTS[name], arrivals_per_hour=arrivals, **values, **changes)
            res = replicate(p)
            res["variant"], res["scenario"] = name, scenario
            rows.append(res)
        print(f"  gotowe: {scenario}")
    return pd.concat(rows, ignore_index=True)


# --- wykresy ---

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=QUIET)
    ax.set_ylabel(ylabel, color=QUIET)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=QUIET)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


def plot_capacity(saturation):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(VARIANTS)
    for i, name in enumerate(names):
        mean, half = confidence_interval(saturation.loc[saturation["variant"] == name, "throughput_h"])
        ax.barh(i, mean, xerr=half, color=COLORS[name], height=0.6, capsize=3,
                error_kw={"ecolor": QUIET, "elinewidth": 1})
        ax.text(mean + half + 3, i, f"{mean:.1f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.invert_yaxis()
    style(ax, "Dodatkowa kasa tradycyjna podnosi przepustowość najbardziej",
          "przepustowość maksymalna [klienci/h], test nasycenia 400 kl./h", "")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    save(fig, "capacity.png")


def plot_wait_by_load(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    levels = sorted(results["level"].unique())
    for name in VARIANTS:
        means, halves = [], []
        for level in levels:
            mean, half = confidence_interval(pick(results, name, "wait_mean_s", level))
            means.append(mean)
            halves.append(half)
        x = [100 * lv for lv in levels]
        ax.errorbar(x, means, yerr=halves, color=COLORS[name], marker=MARKERS[name],
                    markersize=6, linewidth=2, capsize=3, label=LABELS[name])
    ax.set_yscale("log")
    ax.set_xticks([100 * lv for lv in levels])
    style(ax, "Drugi asystent nic nie zmienia: W1 pokrywa się z W0, a W4 z W3",
          "obciążenie [% przepustowości W0]", "średnie czekanie [s], skala logarytmiczna")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    save(fig, "wait_by_load.png")


def plot_welch(welch, warmup_h):
    fig, ax = plt.subplots(figsize=(8, 4))
    hours = welch["minute"] / 60
    ax.plot(hours, welch["wait_mean_s"], color=QUIET, linewidth=1, alpha=0.6, label="średnia z replikacji")
    ax.plot(hours, welch["smoothed_s"], color=COLORS["W0"], linewidth=2, label="średnia ruchoma (w = 3)")
    ax.axvline(warmup_h, color=INK, linestyle="--", linewidth=1)
    ax.text(warmup_h + 0.1, ax.get_ylim()[1] * 0.95, "koniec rozgrzewki", color=INK, fontsize=9, va="top")
    style(ax, "Czekanie rośnie przez 2 h, potem waha się w przedziale 200–300 s (W0, 90%)",
          "czas symulacji [h]", "średnie czekanie [s]")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    save(fig, "welch.png")


def plot_sensitivity(h2):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, scenario in enumerate(SCENARIOS):
        values = h2.loc[h2["scenario"] == scenario, "wait_sco_s"]
        mean, half = confidence_interval(values)
        ax.bar(i, mean, yerr=half, color=COLORS["W0"], width=0.6, capsize=3,
               error_kw={"ecolor": QUIET, "elinewidth": 1})
        ax.text(i + 0.32, mean, f"{mean:.0f} s", ha="left", va="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(SCENARIOS)), [s.replace(" × ", "\n× ") for s in SCENARIOS], fontsize=9)
    style(ax, "Częstsze i dłuższe interwencje wydłużają czekanie przy SCO",
          "scenariusz interwencji", "średnie czekanie przy SCO [s], W0, 90%")
    save(fig, "sensitivity.png")


if __name__ == "__main__":
    results = pd.read_csv(RESULTS / "replications.csv")
    saturation = pd.read_csv(RESULTS / "saturation.csv")
    welch = pd.read_csv(RESULTS / "welch_curve.csv")
    arrivals = results.groupby("level")["arrivals_h"].first()   # klienci/h na każdym poziomie
    rows = []

    # H1: drugi asystent (W1) a dodatkowa kasa tradycyjna (W2) przy wysokim obciążeniu
    print("H1: przyrost przepustowości W1 a W2 (różnica W1 - W2)")
    for label, data, level in [("test nasycenia", saturation, None), ("obciążenie 115%", results, 1.15)]:
        w0 = pick(data, "W0", "throughput_h", level)
        gain1 = paired_test(pick(data, "W1", "throughput_h", level), w0)
        gain2 = paired_test(pick(data, "W2", "throughput_h", level), w0)
        test = paired_test(pick(data, "W1", "throughput_h", level), pick(data, "W2", "throughput_h", level))
        accepted = test["diff"] > 0 and significant(test)
        print(f"  {label}: W1 - W0 = {gain1['diff']:+.1f}, W2 - W0 = {gain2['diff']:+.1f} kl./h")
        print(f"    W1 - W2 = {describe(test, 'kl./h')} -> H1 {'przyjęta' if accepted else 'odrzucona'}")
        rows.append({"hypothesis": "H1", "comparison": "W1 - W2", "metric": "throughput_h",
                     "condition": label, **test, "verdict": "przyjęta" if accepted else "odrzucona"})
    print()

    # H3: przy małym ruchu różnice między wariantami są małe
    print(f"H3: różnice czekania względem W0 przy 50% i 90% (próg małej różnicy {SMALL_DIFF_S:.0f} s)")
    largest = {}
    for level in [0.50, 0.90]:
        w0 = pick(results, "W0", "wait_mean_s", level)
        largest[level] = 0.0
        for name in list(VARIANTS)[1:]:
            test = paired_test(pick(results, name, "wait_mean_s", level), w0)
            largest[level] = max(largest[level], abs(test["diff"]))
            print(f"  {level:.0%} {name} - W0: {describe(test, 's')}")
            rows.append({"hypothesis": "H3", "comparison": f"{name} - W0", "metric": "wait_mean_s",
                         "condition": f"{level:.0%}", **test, "verdict": ""})
    accepted = largest[0.50] < SMALL_DIFF_S <= largest[0.90]
    print(f"  największa różnica: {largest[0.50]:.1f} s przy 50%, {largest[0.90]:.1f} s przy 90% "
          f"-> H3 {'przyjęta' if accepted else 'odrzucona'}")
    print()

    # H4: czy przy dużym ruchu asystent ogranicza strefę SCO (W4 a W3)
    print("H4: drugi asystent przy 5 SCO (różnica W4 - W3)")
    h4_accepted = False
    for level, metric, unit in [(1.15, "throughput_h", "kl./h"), (1.15, "wait_sco_s", "s"),
                                (0.90, "wait_sco_s", "s")]:
        test = paired_test(pick(results, "W4", metric, level), pick(results, "W3", metric, level))
        better = test["diff"] > 0 if metric == "throughput_h" else test["diff"] < 0
        h4_accepted = h4_accepted or (better and significant(test))
        print(f"  {level:.0%} {metric}: {describe(test, unit)}")
        rows.append({"hypothesis": "H4", "comparison": "W4 - W3", "metric": metric,
                     "condition": f"{level:.0%}", **test, "verdict": ""})
    util, _ = confidence_interval(pick(results, "W3", "assistant_util", 1.15))
    wait_a, _ = confidence_interval(pick(results, "W3", "assistant_wait_s", 1.15))
    print(f"  W3 przy 115%: asystent zajęty {util:.1%}, czekanie na asystenta {wait_a:.1f} s")
    print(f"  -> H4 {'przyjęta' if h4_accepted else 'odrzucona'}")
    print()

    # H2: wrażliwość czekania przy SCO na częstość i długość interwencji (W0, 90%)
    print("H2: scenariusze interwencji (W0, 90%), liczę...")
    h2 = scenario_runs(["W0"], arrivals[0.90])
    main = h2[h2["scenario"] == MAIN_SCENARIO].set_index("rep")["wait_sco_s"]
    for scenario, values in SCENARIOS.items():
        load = values["intervention_rate"] * values["intervention_mean_s"]
        sc = h2[h2["scenario"] == scenario].set_index("rep")["wait_sco_s"]
        mean, half = confidence_interval(sc)
        line = f"  {scenario}: ν·E[T] = {load:4.1f} s/transakcję, czekanie SCO {mean:.1f} ± {half:.1f} s"
        if scenario != MAIN_SCENARIO:
            test = paired_test(sc, main)
            line += f", względem głównego {describe(test, 's')}"
            rows.append({"hypothesis": "H2", "comparison": f"{scenario} - główny", "metric": "wait_sco_s",
                         "condition": "W0, 90%", **test, "verdict": ""})
        print(line)
    means = [h2.loc[h2["scenario"] == s, "wait_sco_s"].mean() for s in SCENARIOS]
    loads = [v["intervention_rate"] * v["intervention_mean_s"] for v in SCENARIOS.values()]
    order = np.argsort(loads)
    rising = all(np.diff(np.array(means)[order]) >= 0)
    top = list(SCENARIOS)[order[-1]]
    top_test = paired_test(h2[h2["scenario"] == top].set_index("rep")["wait_sco_s"], main)
    h2_accepted = rising and top_test["diff"] > 0 and significant(top_test)
    print(f"  czekanie rośnie z ν·E[T]: {'tak' if rising else 'nie'} -> H2 {'przyjęta' if h2_accepted else 'odrzucona'}")
    print()

    # odporność H1 na scenariusz interwencji (115%)
    print("Odporność H1: W1 - W2 przy 115% w każdym scenariuszu, liczę...")
    h1s = scenario_runs(["W1", "W2"], arrivals[1.15])
    for scenario in SCENARIOS:
        part = h1s[h1s["scenario"] == scenario]
        test = paired_test(pick(part, "W1", "throughput_h"), pick(part, "W2", "throughput_h"))
        print(f"  {scenario}: W1 - W2 = {describe(test, 'kl./h')}")
        rows.append({"hypothesis": "H1 (wrażliwość)", "comparison": "W1 - W2", "metric": "throughput_h",
                     "condition": scenario, **test, "verdict": ""})
    print()

    # rozgrzewka 3 h zamiast 2 h (pomiar nadal 8 h)
    print("Rozgrzewka 3 h zamiast 2 h (90%, średnie czekanie)")
    for name in ["W0", "W1", "W2"]:
        p = replace(VARIANTS[name], arrivals_per_hour=arrivals[0.90], warmup_h=3.0, hours=11.0)
        three, half3 = confidence_interval(replicate(p)["wait_mean_s"])
        two, half2 = confidence_interval(pick(results, name, "wait_mean_s", 0.90))
        print(f"  {name}: 2 h {two:.1f} ± {half2:.1f} s, 3 h {three:.1f} ± {half3:.1f} s")
    print()

    pd.DataFrame(rows).to_csv(RESULTS / "hypotheses.csv", index=False)
    plot_capacity(saturation)
    plot_wait_by_load(results)
    plot_welch(welch, VARIANTS["W0"].warmup_h)
    plot_sensitivity(h2)
    print("zapisano results/hypotheses.csv i wykresy w figures/")
