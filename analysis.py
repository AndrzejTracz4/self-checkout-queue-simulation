import math

import numpy as np
import pandas as pd
from scipy import stats

import pos_data
from experiments import BASE_SCO, DAYS, SCO_VARIANTS, SENSITIVITY, WALKS
from figures import AXIS, BLUE, INK, INK2, GRID, pl, plt, save, style   # ten sam wygląd co w figures.py

RESULTS = pos_data.RESULTS_DIR
ALPHA = 0.05


# --- statystyka ---

def col(days, name, **where):
    # wartości jednej miary z dni spełniających warunki, np. col(a, "wait_s", sco=4); bez pustych
    mask = np.ones(len(days), dtype=bool)
    for key, value in where.items():
        mask &= (days[key] == value).to_numpy()
    values = days.loc[mask, name].to_numpy(dtype=float)
    return values[~np.isnan(values)]


def mean_ci(values):
    # średnia i połowa szerokości 95% przedziału ufności (t-Student)
    values = np.asarray(values, dtype=float)
    t = stats.t.ppf(0.975, len(values) - 1)
    return values.mean(), t * values.std(ddof=1) / math.sqrt(len(values))


def compare(x, y):
    # dwie niezależne próby, np. 300 dni z 3 SCO i 300 dni z 4 SCO
    # test t Welcha i test Manna-Whitneya; różnica istotna, gdy oba dają p < 0,05
    t = stats.ttest_ind(x, y, equal_var=False)
    ci = t.confidence_interval(0.95)
    return {"diff": np.mean(x) - np.mean(y), "ci": (ci.high - ci.low) / 2,
            "p_t": t.pvalue, "p_mw": stats.mannwhitneyu(x, y).pvalue}


def contrast(groups, weights):
    # kombinacja średnich: suma w_i · średnia_i, np. (W3 - W4) - (W4 - W5) = W3 - 2 W4 + W5
    # błąd standardowy: pierwiastek z sumy w_i² · s_i² / n_i; test z (rozkład normalny)
    value = sum(w * np.mean(g) for g, w in zip(groups, weights))
    se = math.sqrt(sum(w ** 2 * np.var(g, ddof=1) / len(g) for g, w in zip(groups, weights)))
    return {"diff": value, "ci": 1.96 * se, "p": 2 * (1 - stats.norm.cdf(abs(value) / se))}


def significant(test):
    return all(test[k] < ALPHA for k in ["p_t", "p_mw", "p"] if k in test)


def verdict(results):
    # przyjęta: wszystkie porównania zgodne z hipotezą; częściowo: niektóre; odrzucona: żadne
    if all(results):
        return "przyjęta"
    return "częściowo" if any(results) else "odrzucona"


def fmt_p(p):
    # p tak jak w pracy: bardzo małe jako "p < 0,001"
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")


def describe(test, unit="s"):
    p = f"t: {fmt_p(test['p_t'])}, MW: {fmt_p(test['p_mw'])}" if "p_t" in test else fmt_p(test["p"])
    return f"{test['diff']:+.1f} ± {test['ci']:.1f} {unit}".replace(".", ",") + f" ({p})"


# --- podsumowanie wariantów ---

NAMES = {"customers": "klienci", "wait_s": "czekanie [s]", "wait_median_s": "czekanie, mediana [s]",
         "wait_p95_s": "czekanie, 95% [s]", "no_wait_share": "bez czekania", "wait_trad_s": "czekanie TRAD [s]",
         "wait_sco_s": "czekanie SCO [s]", "scan_trad_s": "skanowanie TRAD [s]", "scan_sco_s": "skanowanie SCO [s]",
         "service_trad_s": "obsługa TRAD [s]", "service_sco_s": "obsługa SCO [s]", "sco_share": "udział SCO",
         "switch_share": "zmiana kolejki", "util_trad": "zajętość TRAD", "util_sco": "zajętość SCO",
         "busy_h_trad": "czas pracy TRAD [h]", "busy_h_sco": "czas pracy SCO [h]",
         "queue_main_mean": "kolejka kasa 1, śr.", "queue_main_max": "kolejka kasa 1, max",
         "queue_sco_mean": "kolejka SCO, śr.", "queue_sco_max": "kolejka SCO, max",
         "help_calls": "wezwania pomocy", "help_wait_s": "czekanie na pomoc [s]",
         "help_from_checkout_share": "pomoc od osoby z kasy", "second_opens": "otwarcia kasy 2",
         "second_open_h": "kasa 2 czynna [h]", "assistant_away_h": "asystentki nie ma przy SCO [h]",
         "call_to_open_s": "od wołania do otwarcia [s]", "trips": "wyjścia osoby z kasy do SCO",
         "shopping_min": "zakupy [min]", "in_store_min": "w sklepie [min]", "last_exit_h": "ostatni klient [h]"}


def summary(a):
    # średnie z dni serii A dla każdej liczby SCO; wariant główny dodatkowo z przedziałem ufności
    table = a.groupby("sco")[list(NAMES)].mean().rename(columns=NAMES)
    table.T.round(3).to_csv(RESULTS / "summary.csv")
    print(f"Strefa kasowa, seria A (średnia z {DAYS} dni):")
    print(table.T.round(2).to_string())
    print()
    main = a[a["sco"] == BASE_SCO]
    print(f"Wariant główny ({BASE_SCO} SCO), średnia ± 95% przedział ufności:")
    for name in ["wait_s", "wait_trad_s", "wait_sco_s", "wait_p95_s", "help_wait_s", "second_open_h",
                 "call_to_open_s"]:
        m, h = mean_ci(col(main, name))
        print(f"  {NAMES[name]}: {pl(m, 1)} ± {pl(h, 1)}")
    print()


# --- hipotezy ---

def test_h0(a, rows):
    # H0: więcej SCO skraca czekanie; porównujemy sąsiednie warianty: W_k - W_k+1 > 0
    print("H0: czekanie w strefie, wariant k minus wariant k + 1 (dodatnie = przy k + 1 krócej)")
    ok = []
    for k in SCO_VARIANTS[:-1]:
        test = compare(col(a, "wait_s", sco=k), col(a, "wait_s", sco=k + 1))
        ok.append(test["diff"] > 0 and significant(test))
        print(f"  {k} -> {k + 1} SCO: {describe(test)}")
        rows.append({"hypothesis": "H0", "comparison": f"{k} - {k + 1} SCO", "metric": "wait_s", **test})
    print(f"  -> H0 {verdict(ok)}\n")
    return verdict(ok)


def test_h1(a, rows):
    # H1: mniej SCO -> asystentka dłużej przy kasie 2 i dłuższe czekanie na pomoc przy SCO
    print("H1: wariant k minus wariant k + 1 (dodatnie = przy mniejszej liczbie SCO więcej)")
    ok = []
    for name, unit in [("second_open_h", "h"), ("help_wait_s", "s")]:
        print(f"  {NAMES[name]}:")
        for k in SCO_VARIANTS[:-1]:
            test = compare(col(a, name, sco=k), col(a, name, sco=k + 1))
            ok.append(test["diff"] > 0 and significant(test))
            print(f"    {k} -> {k + 1} SCO: {describe(test, unit)}")
            rows.append({"hypothesis": "H1", "comparison": f"{k} - {k + 1} SCO", "metric": name, **test})
        rho, p = stats.spearmanr(a["sco"], a[name], nan_policy="omit")
        print(f"    trend (korelacja Spearmana z liczbą SCO): rho = {pl(rho, 2)}, {fmt_p(p)}")
    print(f"  -> H1 {verdict(ok)}\n")
    return verdict(ok)


def test_h2(a, rows):
    # H2: każda kolejna kasa SCO daje mniejszy zysk niż poprzednia
    # (W_k - W_k+1) - (W_k+1 - W_k+2) = W_k - 2 W_k+1 + W_k+2 > 0
    print("H2: zysk z kolejnej kasy SCO")
    w = {k: col(a, "wait_s", sco=k) for k in SCO_VARIANTS}
    for k in SCO_VARIANTS[:-1]:
        print(f"  {k} -> {k + 1} SCO: zysk {pl(w[k].mean() - w[k + 1].mean(), 1)} s")
    ok = []
    for k in SCO_VARIANTS[:-2]:
        test = contrast([w[k], w[k + 1], w[k + 2]], [1, -2, 1])
        ok.append(test["diff"] > 0 and significant(test))
        print(f"  zysk {k}->{k + 1} minus zysk {k + 1}->{k + 2}: {describe(test)}")
        rows.append({"hypothesis": "H2", "comparison": f"zysk {k}->{k + 1} - zysk {k + 1}->{k + 2}",
                     "metric": "wait_s", **test})
    print(f"  -> H2 {verdict(ok)}\n")
    return verdict(ok)


def test_h3(b, rows):
    # H3: częstsze wezwania wydłużają czekanie tym bardziej, im dłuższe przejście asystentki
    # część 1: przy każdym przejściu 0,3 wezwania daje dłuższe czekanie niż 0
    # część 2: (0,3 - 0 przy przejściu 40 lub 60 s) - (0,3 - 0 przy 20 s) > 0
    print(f"H3: wezwania pomocy i przejście asystentki ({BASE_SCO} SCO, {DAYS} dni na punkt)")
    print(b.pivot_table(index="nu", columns="walk", values="wait_s").round(1).to_string())
    w = {(nu, walk): col(b, "wait_s", nu=nu, walk=walk) for nu in [0.0, 0.3] for walk in WALKS}
    ok = []
    for walk in WALKS:
        test = compare(w[0.3, walk], w[0.0, walk])
        ok.append(test["diff"] > 0 and significant(test))
        print(f"  przejście {walk:.0f} s: 0,3 wezwania minus 0: {describe(test)}")
        rows.append({"hypothesis": "H3", "comparison": f"0,3 - 0 wezwań, przejście {walk:.0f} s",
                     "metric": "wait_s", **test})
    short = WALKS[0]
    for walk in WALKS[1:]:
        test = contrast([w[0.3, walk], w[0.0, walk], w[0.3, short], w[0.0, short]], [1, -1, -1, 1])
        ok.append(test["diff"] > 0 and significant(test))
        print(f"  wzrost przy {walk:.0f} s minus wzrost przy {short:.0f} s: {describe(test)}")
        rows.append({"hypothesis": "H3", "comparison": f"(0,3 - 0) przy {walk:.0f} s - przy {short:.0f} s",
                     "metric": "wait_s", **test})
    print(f"  -> H3 {verdict(ok)}\n")
    return verdict(ok)


# --- wrażliwość ---

def label(group, value):
    # opis ustawienia na wykresie: nowa wartość i wartość z wariantu głównego
    texts = {"pomoc": f"pomoc {pl(value)} s zamiast 30 s",
             "zakupy": f"zakupy {pl(value)} s na produkt zamiast 37,9 s",
             "reakcja": f"reakcja asystentki {pl(value)} s zamiast 60 s",
             "próg zmiany": f"próg zmiany kolejki {pl(value)} os. zamiast 2 os.",
             "wołanie": f"wołanie po {pl(value / 60)} min zamiast 2 min"}
    return texts[group]


def sensitivity(days, a):
    # każde ustawienie porównujemy z wariantem głównym (seria A, 4 SCO)
    main = a[a["sco"] == BASE_SCO]
    print(f"Wrażliwość: zmiana jednego założenia, {BASE_SCO} SCO, {DAYS} dni; "
          f"wariant główny {pl(main['wait_s'].mean(), 1)} s")
    rows = []
    for group, param, values in SENSITIVITY:
        for value in values:
            g = days[(days["group"] == group) & (days["value"] == value)]
            test = compare(col(g, "wait_s"), col(main, "wait_s"))
            rows.append({"group": group, "param": param, "value": value, "label": label(group, value),
                         "wait_s": g["wait_s"].mean(), **test, "significant": significant(test),
                         "wait_trad_s": g["wait_trad_s"].mean(), "wait_sco_s": g["wait_sco_s"].mean(),
                         "help_wait_s": g["help_wait_s"].mean(), "second_open_h": g["second_open_h"].mean(),
                         "call_to_open_s": g["call_to_open_s"].mean(), "switch_share": g["switch_share"].mean()})
            print(f"  {label(group, value)}: {pl(g['wait_s'].mean(), 1)} s, różnica {describe(test)}")
    table = pd.DataFrame(rows)
    table.round(4).to_csv(RESULTS / "sensitivity.csv", index=False)
    print()
    plot_sensitivity(table, main)


def signed(x):
    # +4,8 albo −6,2 (prawdziwy minus, jak w pozostałych wykresach)
    return f"{'+' if x >= 0 else '−'}{pl(abs(x), 1)}"


def plot_sensitivity(table, main):
    # kropka = średnie czekanie przy zmienionym założeniu, wąsy = 95% przedział ufności różnicy;
    # gdy wąsy nie sięgają pionowej linii (wariant główny), różnica jest istotna
    m = main["wait_s"].mean()
    y = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(table) + 1.6))
    ax.axvline(m, color=AXIS, linewidth=1.5, zorder=1)
    ax.text(m, y.max() + 0.6, f"wariant główny: {pl(m)} s", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.errorbar(table["wait_s"], y, xerr=table["ci"], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=2)
    ax.scatter(table["wait_s"], y, s=60, color=BLUE, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
    for yi, (_, r) in zip(y, table.iterrows()):
        text = f"{signed(r['diff'])} s" + ("" if r["significant"] else " (nieistotna)")
        ax.annotate(text, (1.01, yi), xycoords=("axes fraction", "data"),
                    va="center", fontsize=9.5, color=INK)   # różnice w jednej kolumnie po prawej
    ax.set_yticks(y, table["label"])
    ax.set_ylim(y.min() - 0.6, y.max() + 1.2)
    ax.set_xlabel("średnie czekanie [s]", color=INK2)
    top = table.loc[table["diff"].abs().idxmax()]
    style(ax, f"Zmiana jednego założenia przesuwa czekanie najwyżej o {pl(abs(top['diff']))} s "
              f"({top['label'].split(' zamiast')[0]})",
          f"{BASE_SCO} SCO, 2 osoby, {DAYS} dni na ustawienie")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    save(fig, "16_wrazliwosc.png")


if __name__ == "__main__":
    days = pd.read_csv(RESULTS / "days.csv")
    a = days[days["group"] == "A"]    # H0-H2: liczba SCO
    b = days[days["group"] == "B"]    # H3: wezwania x przejście

    summary(a)
    rows = []
    verdicts = {"H0": test_h0(a, rows), "H1": test_h1(a, rows), "H2": test_h2(a, rows), "H3": test_h3(b, rows)}
    pd.DataFrame(rows).to_csv(RESULTS / "hypotheses.csv", index=False)
    sensitivity(days, a)

    print("Stabilność: we wszystkich dniach wszyscy klienci wyszli (inaczej run_day przerywa symulację)")
    last = days["last_exit_h"].max()
    print(f"  ostatni klient najpóźniej o {int(last)}:{int(last % 1 * 60):02d}, "
          f"najdłuższa kolejka do kasy 1: {days['queue_main_max'].max():.0f} os., "
          f"do SCO: {days['queue_sco_max'].max():.0f} os.")
    print()
    print("Werdykty: " + ", ".join(f"{h} {v}" for h, v in verdicts.items()))
    print("zapisano results/summary.csv, hypotheses.csv, sensitivity.csv i figures/16_wrazliwosc.png")