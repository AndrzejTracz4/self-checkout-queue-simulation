import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import calibration
import pos_data
import simulation
from calibration import OPEN_HOUR
from params import Params

DAYS = 300                                  # dni na wariant = 300 niezależnych powtórzeń, wszędzie tyle samo
SCO_VARIANTS = [3, 4, 5, 6]                 # seria A: liczba kas SCO; 4 = wariant główny
BASE_SCO = 4
INTERVENTION_RATES = [0.0, 0.1, 0.2, 0.3]   # seria B: wezwania pomocy na klienta SCO
WALKS = [20.0, 40.0, 60.0]                  # seria B: średnie przejście asystentki [s]

# analiza wrażliwości przy 4 SCO: (nazwa grupy, parametr, sprawdzane wartości)
SENSITIVITY = [
    ("pomoc", "intervention_mean_s", [15.0, 45.0, 60.0]),   # jedna pomoc; w modelu 30 s
    ("zakupy", "shop_per_item_s", [20.0, 60.0]),             # zakupy na produkt; w modelu 37,9 s (Larsen)
    ("reakcja", "react_mean_s", [0.0, 120.0]),               # asystentka się zbiera; w modelu 60 s
    ("próg zmiany", "switch_people", [1.0, 4.0]),            # zmiana kolejki; w modelu 2 osoby
    ("wołanie", "call_after_s", [300.0]),                    # wołanie po 5 min; w modelu po 2 min
]
LARSEN_ITEMS, LARSEN_SHOP_S = 6.06, 395.4   # u Larsena: średnio 6,06 produktu i 6,59 min zakupów


def larsen_changes(per_item_s, df):
    # inne nachylenie, ale prosta dalej przechodzi przez średni punkt Larsena;
    # profil wejść liczymy od nowa, bo godzinę wejścia odtwarzamy z czasu zakupów
    p = replace(Params(), shop_per_item_s=per_item_s,
                shop_base_s=LARSEN_SHOP_S - per_item_s * LARSEN_ITEMS)
    return {"shop_per_item_s": p.shop_per_item_s, "shop_base_s": p.shop_base_s,
            "arrivals_per_hour": tuple(calibration.arrival_profile(df, p))}


def build_jobs(df):
    # jedno zadanie = jeden dzień: (grupa, parametr, wartość, zmiany w Params, dzień, ziarno)
    # każdy dzień ma własne ziarno, więc dni są niezależne, a wynik da się powtórzyć
    jobs = []
    for sco in SCO_VARIANTS:                                   # seria A: H0, H1, H2
        jobs += [("A", "sco_checkouts", sco, {"sco_checkouts": sco}, i, 100000 + 1000 * sco + i)
                 for i in range(DAYS)]
    for j, nu in enumerate(INTERVENTION_RATES):                # seria B: H3, przy 4 SCO
        for k, walk in enumerate(WALKS):
            changes = {"intervention_rate": nu, "walk_mean_s": walk}
            jobs += [("B", "intervention_rate", nu, changes, i, 200000 + 10000 * j + 1000 * k + i)
                     for i in range(DAYS)]
    for g, (group, param, values) in enumerate(SENSITIVITY):   # wrażliwość: jeden parametr inny
        for k, value in enumerate(values):
            changes = larsen_changes(value, df) if param == "shop_per_item_s" else {param: value}
            jobs += [(group, param, value, changes, i, 500000 + 10000 * g + 1000 * k + i)
                     for i in range(DAYS)]
    return jobs


def summarize_day(customers, snaps, staff, trips, p):
    # jeden dzień -> jeden wiersz wyników
    # średnie kolejki i zajętość: godziny otwarcia 6:00-22:00; maksima kolejek: cały dzień, też po 22:00
    c = customers
    s = snaps[snaps["time"] < len(p.arrivals_per_hour) * 3600]
    trad = c[c["checkout"] == "TRAD"]
    sco = c[c["checkout"] == "SCO"]
    helped = sco[sco["help_calls"] > 0]
    who = helped["helped_by"].str.split(", ").explode()       # kto przyszedł do każdego wezwania
    at_sco = s["assistant_place"].isin(["SCO", "zbiera się"])  # asystentka stoi przy SCO
    return {
        "customers": len(c),
        "cash_share": c["cash"].mean(),
        "prefers_sco_share": c["prefers_sco"].mean(),
        "sco_share": len(sco) / len(c),
        "switch_share": (c["switches"] > 0).mean(),
        # czekanie w kolejce [s]
        "wait_s": c["wait_s"].mean(),
        "wait_median_s": c["wait_s"].median(),
        "wait_p95_s": c["wait_s"].quantile(0.95),
        "no_wait_share": (c["wait_s"] == 0).mean(),
        "wait_trad_s": trad["wait_s"].mean(),
        "wait_sco_s": sco["wait_s"].mean(),
        # obsługa [s]
        "scan_trad_s": trad["scan_s"].mean(),
        "scan_sco_s": sco["scan_s"].mean(),
        "service_trad_s": trad["service_s"].mean(),
        "service_sco_s": sco["service_s"].mean(),
        # pomoc przy SCO
        "help_calls": int(c["help_calls"].sum()),
        "help_wait_s": helped["help_wait_s"].mean() if len(helped) else np.nan,
        "help_from_checkout_share": (who != "asystentka").mean() if len(who) else np.nan,
        # zajętość: jaką część czasu kasy były zajęte
        "util_trad": s["trad_busy"].sum() / s["trad_open"].sum(),
        "util_sco": s["sco_busy"].mean() / p.sco_checkouts,
        "assistant_help_share": s.loc[at_sco, "assistant_busy"].mean(),   # część czasu przy SCO na pomocy
        "busy_h_trad": s["trad_busy"].sum() * p.snapshot_s / 3600,
        "busy_h_sco": s["sco_busy"].sum() * p.snapshot_s / 3600,
        # kolejki [osoby]
        "queue_main_mean": s["main_queue"].mean(),
        "queue_sco_mean": s["sco_queue"].mean(),
        "queue_main_max": snaps["main_queue"].max(),
        "queue_second_max": snaps["second_queue"].max(),
        "queue_sco_max": snaps["sco_queue"].max(),
        # personel
        "second_opens": len(staff),
        "second_open_h": (staff["closed"] - staff["opened"]).sum() / 3600,
        "assistant_away_h": (staff["back"] - staff["left_sco"]).sum() / 3600,
        "call_to_open_s": (staff["opened"] - staff["called"]).mean() if len(staff) else np.nan,
        "trips": trips,
        # czas w sklepie
        "shopping_min": c["shopping_s"].mean() / 60,
        "in_store_min": c["in_store_s"].mean() / 60,
        "last_exit_h": OPEN_HOUR + c["left"].max() / 3600,
    }


def hourly(customers, snaps, p):
    # profil godzinowy jednego dnia, godziny 6-22 (22 = klienci, którzy o 22:00 kończą zakupy naraz)
    s = snaps[snaps["time"] < (len(p.arrivals_per_hour) + 1) * 3600]
    s = s.assign(hour=OPEN_HOUR + (s["time"] // 3600).astype(int),
                 second_open=s["trad_open"] == 2,
                 assistant_away=~s["assistant_place"].isin(["SCO", "zbiera się"]))
    by_hour = s.groupby("hour").agg(queue_main=("main_queue", "mean"), queue_sco=("sco_queue", "mean"),
                                    sco_busy=("sco_busy", "mean"), second_open=("second_open", "mean"),
                                    assistant_away=("assistant_away", "mean"))
    by_hour["util_sco"] = by_hour.pop("sco_busy") / p.sco_checkouts
    c = customers.assign(hour=OPEN_HOUR + (customers["at_checkouts"] // 3600).astype(int))
    by_hour["customers"] = c.groupby("hour").size()
    by_hour["wait_s"] = c.groupby("hour")["wait_s"].mean()
    return by_hour.fillna({"customers": 0}).reset_index()


def run_job(job):
    # jeden dzień jednego wariantu -> wiersz wyników; dla serii A także profil godzinowy,
    # a dla wariantu głównego także klienci (do histogramów w figures.py)
    group, param, value, changes, day, seed = job
    p = replace(Params(), **changes)
    customers, snaps, staff, trips = simulation.run_day(p, seed)
    info = {"group": group, "param": param, "value": value, "day": day, "seed": seed,
            "sco": p.sco_checkouts, "nu": p.intervention_rate, "walk": p.walk_mean_s}
    row = {**info, **summarize_day(customers, snaps, staff, trips, p)}
    hours = hourly(customers, snaps, p).assign(**info) if group == "A" else None
    main = group == "A" and p.sco_checkouts == BASE_SCO
    people = customers[["at_checkouts", "wait_s", "shopping_s"]].assign(day=day) if main else None
    return row, hours, people


if __name__ == "__main__":
    start = time.time()
    df = pos_data.clean(pos_data.load_transactions())   # potrzebne tylko do wrażliwości czasu zakupów
    jobs = build_jobs(df)
    print(f"{len(jobs)} dni symulacji, {DAYS} na wariant: seria A {len(SCO_VARIANTS)} warianty, "
          f"seria B {len(INTERVENTION_RATES) * len(WALKS)} wariantów, "
          f"wrażliwość {sum(len(v) for _, _, v in SENSITIVITY)} ustawień")

    out = []
    with Pool() as pool:   # dni są niezależne, więc liczymy je równolegle na wszystkich rdzeniach
        for i, result in enumerate(pool.imap(run_job, jobs, chunksize=10), start=1):
            out.append(result)
            if i % (len(jobs) // 10) == 0:
                print(f"  {i / len(jobs):.0%} ({time.time() - start:.0f} s)")

    days = pd.DataFrame([row for row, _, _ in out])
    hours = pd.concat([h for _, h, _ in out if h is not None], ignore_index=True)
    people = pd.concat([c for _, _, c in out if c is not None], ignore_index=True)
    pos_data.RESULTS_DIR.mkdir(exist_ok=True)
    days.to_csv(pos_data.RESULTS_DIR / "days.csv", index=False)
    hours.to_csv(pos_data.RESULTS_DIR / "hourly.csv", index=False)
    people.to_csv(pos_data.RESULTS_DIR / "customers_main.csv", index=False)

    # krótkie podsumowanie: średnie z dni
    a = days[days["group"] == "A"]
    cols = ["wait_s", "wait_trad_s", "wait_sco_s", "sco_share", "util_sco", "queue_main_max",
            "second_open_h", "help_wait_s", "trips"]
    print(f"\nseria A ({DAYS} dni na wariant):")
    print(a.groupby("sco")[cols].mean().round(2).to_string())
    b = days[days["group"] == "B"]
    print("\nseria B, średnie czekanie [s]: wiersze = wezwania na klienta SCO, kolumny = przejście [s]")
    print(b.pivot_table(index="nu", columns="walk", values="wait_s").round(1).to_string())
    sens = days[~days["group"].isin(["A", "B"])]
    print(f"\nwrażliwość, średnie czekanie [s] (wariant główny: {a.loc[a['sco'] == BASE_SCO, 'wait_s'].mean():.1f} s):")
    print(sens.groupby(["group", "value"])["wait_s"].mean().round(1).to_string())
    print(f"\nzapisano results/days.csv, hourly.csv i customers_main.csv ({time.time() - start:.0f} s)")