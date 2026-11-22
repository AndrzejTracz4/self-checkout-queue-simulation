# wykresy do pracy: wyniki z experiments.py (results/days.csv, hourly.csv, customers_main.csv)
# i dane POS; rysuje 15 wykresów do figures/
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats

import calibration
import pos_data
from experiments import BASE_SCO, DAYS
from params import Params
from simulation import run_day

RESULTS = pos_data.RESULTS_DIR
OUT_DIR = Path(__file__).parent / "figures"

# kolory (paleta referencyjna, sprawdzona walidatorem: niebieski i pomarańczowy)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY = "#a8a69e"                                  # dane w tle
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # kolejne poziomy jednej cechy, jasny -> ciemny
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BAND = "#ecebe6"                                  # tło: kasa 2 otwarta


def pl(x, digits=0):
    # liczba z przecinkiem dziesiętnym, jak w pracy
    return f"{x:.{digits}f}".replace(".", ",")


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    print("zapisano", OUT_DIR / name)


def sco_labels(index):
    # podpisy osi: "3 SCO", "4 SCO / wariant główny", ...
    return [f"{sco} SCO" + ("\nwariant główny" if sco == BASE_SCO else "") for sco in index]


# --- wyniki symulacji (experiments.py) ---

def load_results():
    days = pd.read_csv(RESULTS / "days.csv")
    hours = pd.read_csv(RESULTS / "hourly.csv")
    people = pd.read_csv(RESULTS / "customers_main.csv")
    return days, hours, people


def fig_wait_vs_sco(days):
    a = days[days["group"] == "A"].groupby("sco")["wait_s"].agg(["mean", "std", "count"])
    a["ci"] = stats.t.ppf(0.975, a["count"] - 1) * a["std"] / np.sqrt(a["count"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(a))
    colors = [BLUE if sco == BASE_SCO else GREY for sco in a.index]
    ax.bar(x, a["mean"], width=0.6, color=colors, yerr=a["ci"], ecolor=INK2, capsize=4)
    for i, (sco, r) in enumerate(a.iterrows()):
        ax.text(i, r["mean"] + r["ci"] + 6, f"{pl(r['mean'])} s", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    for i in range(len(a) - 1):
        gain = a["mean"].iloc[i] - a["mean"].iloc[i + 1]
        ax.text(i + 0.5, (a["mean"].iloc[i] + a["mean"].iloc[i + 1]) / 2, f"−{pl(gain)} s",
                ha="center", fontsize=9.5, color=INK2)
    ax.set_xticks(x, sco_labels(a.index))
    ax.set_ylabel("średnie czekanie [s]", color=INK2)
    gains = -np.diff(a["mean"].to_numpy())
    style(ax, f"Każda kolejna kasa SCO skraca czekanie coraz mniej: o {pl(gains[0])}, {pl(gains[1])} i {pl(gains[2])} s",
          f"2 osoby, 0,1 wezwania pomocy na klienta SCO, {DAYS} dni na wariant")
    save(fig, "01_czekanie_a_liczba_SCO.png")


def fig_assistant_vs_sco(days):
    a = days[days["group"] == "A"].groupby("sco")[["second_open_h", "help_wait_s"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = [BLUE if sco == BASE_SCO else GREY for sco in a.index]
    panels = [("second_open_h", "Kasa 2 czynna [h dziennie]"), ("help_wait_s", "Czekanie na pomoc przy SCO [s]")]
    for ax, (col, name) in zip(axes, panels):
        ax.bar(range(len(a)), a[col], width=0.6, color=colors)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, 1) if v % 1 else pl(v, 0)))
        for i, v in enumerate(a[col]):
            ax.text(i, v + a[col].max() * 0.03, pl(v, 1), ha="center", fontsize=10.5, fontweight="bold", color=INK)
        ax.set_xticks(range(len(a)), sco_labels(a.index))
        style(ax, name, "")
    fig.suptitle("Mniej SCO: asystentka dłużej stoi przy kasie 2, więc przy SCO dłużej czeka się na pomoc",
                 x=0.04, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.0)
    fig.tight_layout()
    save(fig, "02_asystentka_a_liczba_SCO.png")


def fig_help_calls(days):
    b = days[days["group"] == "B"].groupby(["walk", "nu"])["wait_s"].mean().unstack("nu")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    nus = b.columns.to_numpy()
    for color, (walk, row) in zip(RAMP[1:], b.iterrows()):
        ax.plot(nus, row.to_numpy(), marker="o", markersize=6, linewidth=2, color=color)
        growth = row.iloc[-1] - row.iloc[0]
        ax.text(nus[-1] + 0.008, row.iloc[-1], f"przejście {pl(walk)} s: +{pl(growth)} s",
                va="center", fontsize=10, color=INK)
    ax.axvline(0.1, color=AXIS, linestyle="--", linewidth=1)
    ax.text(0.102, ax.get_ylim()[1], "poziom z raportu ECR", va="top", fontsize=9, color=INK2)
    ax.set_xticks(nus, [pl(v, 1) for v in nus])
    ax.set_xlim(-0.01, 0.39)
    ax.set_xlabel("wezwania pomocy na klienta SCO", color=INK2)
    ax.set_ylabel("średnie czekanie [s]", color=INK2)
    first, last = b.iloc[0], b.iloc[-1]
    style(ax, f"Częste wezwania kosztują +{pl(first.iloc[-1] - first.iloc[0])} s przy przejściu "
              f"{pl(b.index[0])} s, ale +{pl(last.iloc[-1] - last.iloc[0])} s przy {pl(b.index[-1])} s",
          f"{BASE_SCO} SCO, 2 osoby, {DAYS} dni na punkt")
    save(fig, "03_wezwania_i_przejscie.png")


def fig_wait_by_hour(hours):
    # średnie czekanie klienta w każdej godzinie dojścia do kas (ważone liczbą klientów)
    h = hours[(hours["group"] == "A") & (hours["hour"] <= 21)]
    h = h.assign(total=h["wait_s"] * h["customers"])
    g = h.groupby(["sco", "hour"])[["total", "customers"]].sum()
    w = (g["total"] / g["customers"]).unstack("sco") / 60
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for color, sco in zip(RAMP[::-1], w.columns):
        ax.plot(w.index, w[sco], linewidth=2, color=color, marker="o", markersize=4, label=f"{sco} SCO")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_xticks(range(6, 22, 2), [f"{x}:00" for x in range(6, 22, 2)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, 0)))
    ax.set_xlabel("godzina dojścia do kas", color=INK2)
    ax.set_ylabel("średnie czekanie [min]", color=INK2)
    peak_hour = w[BASE_SCO].idxmax()
    style(ax, f"Czekanie rośnie w szczycie: przy {BASE_SCO} SCO do {pl(w.loc[peak_hour, BASE_SCO], 1)} min "
              f"koło {peak_hour}:00",
          f"2 osoby, {DAYS} dni na wariant")
    save(fig, "04_czekanie_w_ciagu_dnia.png")


def fig_example_day(days):
    # dzień wariantu głównego, w którym kasa 2 otwierała się najczęściej; liczymy go jeszcze raz,
    # tym samym ziarnem co w experiments.py, żeby mieć zdjęcia strefy co 10 s
    main = days[(days["group"] == "A") & (days["sco"] == BASE_SCO)]
    pick = main.loc[main["second_opens"].idxmax()]
    _, s, _, _ = run_day(replace(Params(), sco_checkouts=BASE_SCO), int(pick["seed"]))
    s = s.assign(h=6 + s["time"] / 3600)
    s = s[s["h"] <= 22.5]
    q = s.assign(slot=s["time"] // 900).groupby("slot").agg(h=("h", "min"), k=("main_queue", "max"),
                                                            sco=("sco_queue", "max"))
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [4, 1.2]})

    # pasy: kiedy kasa 2 jest otwarta
    open_ = (s["trad_open"].to_numpy() == 2).astype(int)
    starts = s["h"].to_numpy()[np.flatnonzero(np.diff(np.r_[0, open_]) == 1)]
    ends = s["h"].to_numpy()[np.flatnonzero(np.diff(np.r_[open_, 0]) == -1)]
    for a, b in zip(starts, ends):
        ax.axvspan(a, b, color=BAND, zorder=0)
    ax.step(q["h"], q["sco"], where="post", color=GREY, linewidth=1.6, label="kolejka do SCO")
    ax.step(q["h"], q["k"], where="post", color=BLUE, linewidth=2, label="kolejka do kasy 1")
    ax.axhline(8, color=INK2, linestyle="--", linewidth=1)
    ax.text(6.1, 8.3, "próg wołania: 8 osób", fontsize=9, color=INK2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(color=BAND)], labels + ["kasa 2 otwarta"], frameon=False, loc="upper right", fontsize=9.5)
    ax.set_ylabel("osoby w kolejce", color=INK2)
    style(ax, f"Jeden dzień: kasa 2 otwiera się {len(starts)} razy, gdy kolejka do kasy 1 długo trzyma się 8 osób",
          f"{BASE_SCO} SCO, dzień {int(pick['day']) + 1} z {DAYS}; najdłuższa kolejka w każdym kwadransie")

    # pasek personelu: gdzie jest asystentka i kiedy osoba z kasy jest przy SCO
    colors = {"zbiera się": ORANGE, "idzie": ORANGE, "loguje się": ORANGE, "kasa 2": BLUE, "wraca": ORANGE}
    dt = 10 / 3600
    for place, color in colors.items():
        hs = s.loc[s["assistant_place"] == place, "h"].to_numpy()
        strip.broken_barh([(x, dt) for x in hs], (1.1, 0.8), color=color)
    hs = s.loc[s["cashier_at_sco"], "h"].to_numpy()
    strip.broken_barh([(x, dt) for x in hs], (0.1, 0.8), color=AQUA)
    strip.set_yticks([0.5, 1.5], ["osoba z kasy przy SCO", "asystentka"])
    strip.set_ylim(0, 2)
    strip.set_xticks(range(6, 23, 2), [f"{x}:00" for x in range(6, 23, 2)])
    strip.tick_params(colors=INK2, labelsize=9)
    for side in ["top", "right", "left"]:
        strip.spines[side].set_visible(False)
    strip.legend([Patch(color=BLUE), Patch(color=ORANGE), Patch(color=AQUA)],
                 ["przy kasie 2", "zbiera się, idzie, loguje się, wraca", "osoba z kasy przy SCO"],
                 frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "05_przykladowy_dzien.png")


def fig_wait_ecdf(people):
    w = np.sort(people["wait_s"].to_numpy()) / 60
    share = np.arange(1, len(w) + 1) / len(w) * 100
    med, p95 = np.percentile(w, 50), np.percentile(w, 95)
    zero = (w == 0).mean() * 100
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(w, share, color=BLUE, linewidth=2)
    for value, level, label in [(med, 50, f"połowa czeka krócej niż {pl(med, 1)} min"),
                                (p95, 95, f"95% czeka krócej niż {pl(p95, 1)} min")]:
        ax.plot([0, value], [level, level], color=AXIS, linestyle="--", linewidth=1)
        ax.plot([value, value], [0, level], color=AXIS, linestyle="--", linewidth=1)
        ax.plot(value, level, "o", color=BLUE, markersize=7)
        ax.text(value + 0.2, level - 6, label, fontsize=10, color=INK)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 101)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, 0)))
    ax.set_xlabel("czas czekania w kolejce [min]", color=INK2)
    ax.set_ylabel("klienci, którzy czekali krócej [%]", color=INK2)
    count = f"{len(w):,}".replace(",", " ")      # ze spacją co trzy cyfry, np. 1 234 567
    style(ax, f"{pl(zero)}% klientów nie czeka wcale, a 95% czeka krócej niż {pl(p95, 1)} min",
          f"{BASE_SCO} SCO, 2 osoby, {DAYS} dni, {count} klientów")
    save(fig, "06_rozklad_czekania.png")


def fig_validation(hours, df):
    model = hours[(hours["group"] == "A") & (hours["sco"] == BASE_SCO)].groupby("hour")["customers"].sum() / DAYS
    data = df["start"].dt.hour.value_counts().sort_index() / df["start"].dt.date.nunique() * Params().traffic_share
    hrs = range(6, 23)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(hrs, [data.get(h, 0) for h in hrs], color=GREY, linewidth=2, marker="o", markersize=5,
            label=f"dane POS × {pl(Params().traffic_share, 2)}")
    ax.plot(hrs, [model.get(h, 0) for h in hrs], color=BLUE, linewidth=2, marker="o", markersize=5,
            label=f"model, średnia z {DAYS} dni")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_xticks(list(hrs))
    ax.set_xlabel("godzina dojścia do kas", color=INK2)
    ax.set_ylabel("klienci na godzinę", color=INK2)
    style(ax, "Model odtwarza godzinowy profil klientów z danych POS",
          f"{BASE_SCO} SCO, {DAYS} dni; o 22:00 do kas idą naraz wszyscy, którzy jeszcze kupują")
    save(fig, "07_walidacja_godzinowa.png")


def fig_stability(days):
    main = days[(days["group"] == "A") & (days["sco"] == BASE_SCO)].sort_values("day")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(main["day"] + 1, main["queue_sco_max"], color=GREY, linewidth=1.2, label="kolejka do SCO")
    ax.plot(main["day"] + 1, main["queue_main_max"], color=BLUE, linewidth=1.2, label="kolejka do kasy 1")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5, ncol=2)
    ax.set_xlabel("dzień", color=INK2)
    ax.set_ylabel("najdłuższa kolejka w dniu [osoby]", color=INK2)
    style(ax, f"Kolejki nie rosną z dnia na dzień: {DAYS} dni bez narastania",
          f"{BASE_SCO} SCO, 2 osoby")
    save(fig, "08_stabilnosc.png")


def fig_shopping_hist(people):
    minutes = people["shopping_s"] / 60
    edges = [0, 2, 4, 6, 8, 10, 15, 20, 30, 45, np.inf]
    labels = ["0–2", "2–4", "4–6", "6–8", "8–10", "10–15", "15–20", "20–30", "30–45", "> 45"]
    values = [100 * minutes.between(a, b, inclusive="left").mean() for a, b in zip(edges[:-1], edges[1:])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bar_histogram(ax, labels, values, [False] * len(values))
    ax.set_xlabel("czas zakupów [min]", color=INK2)
    style(ax, f"Połowa klientów kupuje krócej niż {pl(minutes.median(), 0)} minut, średnio {pl(minutes.mean(), 1)} min",
          f"model, {BASE_SCO} SCO, {DAYS} dni")
    save(fig, "12_czas_zakupow.png")


def fig_wait_hist(people):
    w = people["wait_s"]
    edges = [(0, 0), (0, 30), (30, 60), (60, 120), (120, 180), (180, 300), (300, 600), (600, np.inf)]
    labels = ["0 s", "do 30 s", "30–60 s", "1–2 min", "2–3 min", "3–5 min", "5–10 min", "> 10 min"]
    values = [100 * (w == 0).mean()] + [100 * ((w > a) & (w <= b)).mean() for a, b in edges[1:]]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bar_histogram(ax, labels, values, [True] + [False] * (len(values) - 1))
    ax.set_xlabel("czas czekania w kolejce", color=INK2)
    style(ax, f"{pl(values[0])}% klientów nie czeka wcale, {pl(values[-1], 1)}% czeka ponad 10 minut",
          f"model, {BASE_SCO} SCO, 2 osoby, {DAYS} dni")
    save(fig, "13_czekanie_histogram.png")


# --- wejścia modelu: dane POS i krzywe ---

def load_pos():
    df = pos_data.clean(pos_data.load_transactions())
    dist = pd.read_csv(RESULTS / "basket_distribution.csv")
    return df, dist


def bar_histogram(ax, labels, values, accent):
    # słupki z wartością nad każdym; accent = które słupki niebieskie
    x = np.arange(len(values))
    ax.bar(x, values, width=0.7, color=[BLUE if a else GREY for a in accent])
    for i, v in enumerate(values):
        ax.text(i, v + max(values) * 0.015, f"{pl(v, 1)}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{pl(v, 1) if v % 1 else pl(v, 0)}%"))


def fig_basket(df, dist):
    edges = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 10 ** 6)]
    labels = [f"{a}" if a == b else (f"> {a - 1}" if b == 10 ** 6 else f"{a}–{b}") for a, b in edges]
    values = [100 * dist.loc[dist["n"].between(a, b), "share"].sum() for a, b in edges]
    mean_n = (dist["n"] * dist["share"]).sum()
    median_n = int(dist.loc[dist["cdf"] >= 0.5, "n"].iloc[0])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bar_histogram(ax, labels, values, [b <= median_n for a, b in edges])
    ax.set_xlabel("liczba produktów w koszyku", color=INK2)
    count = f"{len(df):,}".replace(",", " ")
    style(ax, f"Połowa klientów kupuje najwyżej {median_n} produktów (średnio {pl(mean_n, 1)})",
          f"dane POS, {count} transakcji z {df['start'].dt.date.nunique()} dni")
    save(fig, "09_rozklad_koszyka_dane.png")


def logit_levels(dist):
    # poziomy obu krzywych dobrane tak jak w simulation.Store (średnio 23,5% gotówki i 55% SCO)
    p = Params()
    n, w = dist["n"].to_numpy(), dist["share"].to_numpy()
    cash_a = calibration.intercept_for_share(p.cash_b, p.cash_share, n, w)
    card = 1 - calibration.logistic(cash_a + p.cash_b * np.log(n))
    pref_a = calibration.intercept_for_share(p.pref_b, p.sco_share, n, w * card)
    return cash_a, pref_a


def fig_logit(df, dist, which):
    p = Params()
    cash_a, pref_a = logit_levels(dist)
    n = np.arange(1, 41)
    if which == "cash":
        model = 100 * calibration.logistic(cash_a + p.cash_b * np.log(n))
        data = 100 * df[df["ArtNum"] <= 40].groupby("ArtNum")["TNcash"].mean()
        title = f"Mniejszy koszyk, częściej gotówka: {pl(model[0])}% przy 1 produkcie, {pl(model[-1])}% przy 40"
        sub = "nachylenie z danych POS 2017–2019, poziom z NBP 2023 (średnio 23,5%)"
        names, file = ("model (średnio 23,5%)", "dane POS 2017–2019"), "10_logit_gotowka.png"
    else:
        model = 100 * calibration.logistic(pref_a + p.pref_b * np.log(n))
        card = df[(~df["TNcash"]) & (df["ArtNum"] <= 40)]
        data = 100 * card.groupby("ArtNum")["checkout"].apply(lambda s: (s == "SCO").mean())
        title = f"Mały koszyk to prawie zawsze SCO: {pl(model[0])}% przy 1 produkcie, {pl(model[-1])}% przy 40"
        sub = "płacący kartą; nachylenie z danych POS 2017–2019, poziom: SCO woli 55% wszystkich klientów"
        names, file = ("model (55% wszystkich klientów)", "dane POS 2017–2019"), "11_logit_sco.png"
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(data.index, data.values, color=GREY, linewidth=2, marker="o", markersize=4, label=names[1])
    ax.plot(n, model, color=BLUE, linewidth=2.2, label=names[0])
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{pl(v, 0)}%"))
    ax.set_xlabel("liczba produktów n", color=INK2)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    style(ax, title, sub)
    save(fig, file)


def fig_scan_times(df):
    # mediana czasu transakcji przy danym n (dane) i mediana ze wzoru e^b * n^a (model)
    p = Params()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    n = np.arange(1, 61)
    for checkout, color, b, a, name in [("SCO", ORANGE, p.sco_scan_b, p.sco_scan_a, "SCO"),
                                        ("TRAD", BLUE, p.trad_scan_b, p.trad_scan_a, "kasa tradycyjna")]:
        g = df[(df["checkout"] == checkout) & (df["ArtNum"] <= 60)]
        med = g.groupby("ArtNum")["TranTime"].agg(["median", "size"])
        med = med[med["size"] >= 30]
        ax.plot(med.index, med["median"], "o", color=color, markersize=4, alpha=0.55, label=f"{name}: dane POS (mediana)")
        ax.plot(n, np.exp(b) * n ** a, color=color, linewidth=2.2, label=f"{name}: wzór {pl(np.exp(b), 1)} s × n^{pl(a, 2)}")
    ax.set_xlabel("liczba produktów n", color=INK2)
    ax.set_ylabel("czas skanowania i płatności [s]", color=INK2)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    style(ax, "Czas skanowania rośnie wolniej niż koszyk: 2 razy więcej produktów to ok. 1,6 razy dłużej",
          "dane POS; mediany tylko dla koszyków, które wystąpiły co najmniej 30 razy")
    save(fig, "14_czas_skanowania_dane_i_wzor.png")


def fig_break(df):
    p = Params()
    peak = df[df["hour"].isin(calibration.peak_hours(df))]
    breaks = calibration.without_idle(peak[peak["checkout"] == "TRAD"])["BreakTime"]
    count = f"{len(breaks):,}".replace(",", " ")      # ze spacją co trzy cyfry, np. 1 234 567
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.hist(breaks, bins=np.arange(0, 62, 2), density=True, color=GREY, edgecolor="#fcfcfb", label="dane POS")
    x = np.linspace(0, 60, 300)
    ax.plot(x, stats.gamma.pdf(x, p.break_k, scale=p.break_theta), color=BLUE, linewidth=2.2,
            label=f"rozkład gamma (k = {pl(p.break_k, 2)}, θ = {pl(p.break_theta, 2)} s)")
    ax.set_xlabel("przerwa przed następnym klientem [s]", color=INK2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    style(ax, f"Przerwa u kasjerki trwa średnio {pl(p.break_k * p.break_theta, 1)} s; rozkład gamma dobrze ją opisuje",
          f"dane POS, {count} przerw w godzinach szczytu, bez pustej kasy")
    save(fig, "15_przerwa_dane_i_gamma.png")


if __name__ == "__main__":
    days, hours, people = load_results()
    df, dist = load_pos()
    fig_wait_vs_sco(days)
    fig_assistant_vs_sco(days)
    fig_help_calls(days)
    fig_wait_by_hour(hours)
    fig_example_day(days)
    fig_wait_ecdf(people)
    fig_validation(hours, df)
    fig_stability(days)
    fig_basket(df, dist)
    fig_logit(df, dist, "cash")
    fig_logit(df, dist, "sco")
    fig_shopping_hist(people)
    fig_wait_hist(people)
    fig_scan_times(df)
    fig_break(df)