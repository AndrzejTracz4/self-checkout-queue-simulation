import math
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

import calibration
import model
import pos_data
import simulation
from calibration import OPEN_HOUR
from experiments import BASE_SCO, DAYS
from params import Params

# regresja ln T = b + a ln n u Antczaka, Werona i Zabawy (2020): (b, a)
ANTCZAK = {"TRAD": (2.1219, 0.6984), "SCO": (3.1223, 0.6725)}
LAST_EXIT_LIMIT_H = 23.0   # test stabilności: ostatni klient musi wyjść przed 23:00


def mean_ci(values):
    # średnia i połowa szerokości 95% przedziału ufności (t-Student)
    values = np.asarray(values, dtype=float)
    return values.mean(), stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))


def erlang_c_wait(arrivals_per_hour, mean_service_s, servers):
    # średni czas czekania w kolejce w systemie M/M/c (wzór Erlanga C)
    lam = arrivals_per_hour / 3600     # klienci na sekundę
    mu = 1 / mean_service_s            # obsługi na sekundę na jedną kasę
    c = servers
    A = lam / mu                       # obciążenie w erlangach
    rho = A / c                        # obciążenie jednej kasy
    top = A ** c / math.factorial(c) / (1 - rho)
    bottom = sum(A ** k / math.factorial(k) for k in range(c)) + top
    p_wait = top / bottom              # szansa, że klient musi czekać
    return p_wait / (c * mu - lam)


def verification():
    # weryfikacja: uproszczony model M/M/4 a wzór Erlanga C i prawo Little'a
    lam, service, c = 80, 150, 4
    results = [model.run(c, lam, service, hours=10, seed=r) for r in range(30)]
    mean_wait, half = mean_ci([r["mean_wait_s"] for r in results])
    print(f"M/M/{c}: Erlang C {erlang_c_wait(lam, service, c):.1f} s, symulacja {mean_wait:.1f} ± {half:.1f} s")
    L = np.mean([r["mean_in_system"] for r in results])
    W = np.mean([r["mean_time_in_system_s"] for r in results])
    print(f"prawo Little'a: L = {L:.3f}, lambda * W = {lam / 3600 * W:.3f}")


def coefficients(df):
    # nasza regresja (ta sama metoda: wyjątki reguła Tukeya) a wartości opublikowane przez Antczaka i in.
    print("regresja ln T = b + a ln n: nasza / Antczak i in. (2020)")
    for checkout in ["TRAD", "SCO"]:
        g = df[df["checkout"] == checkout]
        r = calibration.scan_regression(g["ArtNum"], g["TranTime"])
        b0, a0 = ANTCZAK[checkout]
        print(f"  {checkout}: b = {r['b']:.4f} / {b0:.4f}, a = {r['a']:.4f} / {a0:.4f} "
              f"(różnica b {r['b'] - b0:+.4f}, a {r['a'] - a0:+.4f})")


def scan_times(df, p, rng):
    # czas transakcji z modelu dla prawdziwych koszyków z danych
    # kasa tradycyjna z opóźnieniami (1,8%); SCO tylko skanowanie, bo w modelu pomoc liczymy osobno
    print("czas skanowania [s] (średnia / mediana / 90. percentyl):")
    for checkout, b, a, sigma in [("TRAD", p.trad_scan_b, p.trad_scan_a, p.trad_scan_sigma),
                                  ("SCO", p.sco_scan_b, p.sco_scan_a, p.sco_scan_sigma)]:
        g = df[df["checkout"] == checkout]
        n = g["ArtNum"].to_numpy(dtype=float)
        model_t = np.exp(b + a * np.log(n) + sigma * rng.normal(size=len(n)))
        if checkout == "TRAD":
            s2 = math.log(1 + p.trad_exception_cv ** 2)   # opóźnienie: lognormalny, średnia 75,3 s
            extra = p.trad_exception_mean_s * np.exp(math.sqrt(s2) * rng.normal(size=len(n)) - s2 / 2)
            model_t += extra * (rng.random(len(n)) < p.trad_exception_p)
        data_t = g["TranTime"].to_numpy()
        print(f"  {checkout}: dane {data_t.mean():.1f} / {np.median(data_t):.0f} / {np.percentile(data_t, 90):.0f}"
              f" | model {model_t.mean():.1f} / {np.median(model_t):.0f} / {np.percentile(model_t, 90):.0f}")


def one_day(seed):
    customers, snaps, staff, trips = simulation.run_day(Params(), seed)
    return customers, snaps


def main_variant_days():
    # te same dni co wariant główny w experiments.py (te same ziarna)
    seeds = [100000 + 1000 * BASE_SCO + i for i in range(DAYS)]
    with Pool() as pool:
        return pool.map(one_day, seeds, chunksize=5)


def stability(runs, p):
    # czy model się nie zapycha: każdy dzień zaczyna się i kończy pustym sklepem
    close_s = len(p.arrivals_per_hour) * 3600
    last_exit = np.array([OPEN_HOUR + c["left"].max() / 3600 for c, _ in runs])
    daily_wait = np.array([c["wait_s"].mean() for c, _ in runs])
    rho, p_trend = stats.spearmanr(np.arange(len(runs)), daily_wait)
    back_to_zero = []   # czy po najdłuższej kolejce dnia kolejka spada do zera jeszcze przed 22:00
    for _, s in runs:
        open_hours = s[s["time"] < close_s]
        queue = open_hours["main_queue"] + open_hours["sco_queue"]
        after_peak = queue.loc[queue.idxmax():]
        back_to_zero.append((after_peak == 0).any())

    def result(ok):
        return "OK" if ok else "BŁĄD"

    def clock(h):
        return f"{int(h)}:{int(h % 1 * 60):02d}"

    print(f"stabilność, wariant główny, {len(runs)} dni:")
    print("  [OK] każdy dzień kończy się pustym sklepem (run_day przerywa symulację, gdy ktoś zostaje)")
    print(f"  [{result(last_exit.max() < LAST_EXIT_LIMIT_H)}] ostatni klient wychodzi przed {LAST_EXIT_LIMIT_H:.0f}:00: "
          f"najpóźniej o {clock(last_exit.max())}, mediana {clock(np.median(last_exit))}")
    print(f"  [{result(p_trend > 0.05)}] czekanie nie rośnie z dnia na dzień: korelacja Spearmana z numerem dnia "
          f"rho = {rho:.2f}, p = {p_trend:.2f}")
    print(f"  [{result(all(back_to_zero))}] po największej kolejce dnia kolejki wracają do zera przed 22:00: "
          f"{np.mean(back_to_zero):.0%} dni")
    print("  symulacja terminalna: dzień startuje z pustym sklepem, więc nie ucinamy okresu rozbiegu (Law)")


def hourly_customers(df, runs, p):
    # ilu klientów zaczyna obsługę w każdej godzinie: model a dane razy udział ruchu
    days = df["start"].dt.date.nunique()
    data = df.groupby(df["start"].dt.hour).size() / days * p.traffic_share
    sim = pd.concat([c for c, _ in runs])
    model_h = (OPEN_HOUR + sim["started"] // 3600).astype(int).value_counts().sort_index() / len(runs)
    table = pd.DataFrame({"dane x udział ruchu": data, "model": model_h}).fillna(0)
    print(f"klienci rozpoczynający obsługę w każdej godzinie (średnio na dzień, dane x {p.traffic_share:.0%}):")
    print(table.round(0).astype(int).to_string())
    print(f"klientów dziennie: dane x {p.traffic_share:.0%} = {len(df) / days * p.traffic_share:.0f}, "
          f"model {len(sim) / len(runs):.0f}")
    pos_data.RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(pos_data.RESULTS_DIR / "validation_hourly.csv")
    return sim


def shares_and_estimates(df, sim, p):
    # udziały z modelu a założenia; średnie zajęcie kasy a wartości do szacowania kolejki w params.py
    print(f"średni koszyk: dane {df['ArtNum'].mean():.1f}, model {sim['items'].mean():.1f}")
    print(f"płaci gotówką: założenie {p.cash_share:.1%}, model {sim['cash'].mean():.1%}")
    print(f"woli SCO: założenie {p.sco_share:.1%}, model {sim['prefers_sco'].mean():.1%}; "
          f"faktycznie przy SCO {(sim['checkout'] == 'SCO').mean():.1%}")
    trad = sim.loc[sim["checkout"] == "TRAD", "service_s"].mean()
    sco = sim.loc[sim["checkout"] == "SCO", "service_s"].mean()
    print(f"zajęcie kasy przez klienta: TRAD {trad:.1f} s (params.est_trad_s = {p.est_trad_s}), "
          f"SCO {sco:.1f} s (params.est_sco_s = {p.est_sco_s})")


if __name__ == "__main__":
    p = Params()
    df = pos_data.clean(pos_data.load_transactions())
    verification()
    print()
    coefficients(df)
    print()
    scan_times(df, p, np.random.default_rng(0))
    print()
    runs = main_variant_days()
    stability(runs, p)
    print()
    sim = hourly_customers(df, runs, p)
    print()
    shares_and_estimates(df, sim, p)
    print("\nzapisano results/validation_hourly.csv (wykres: figures.py, 07_walidacja_godzinowa.png)")