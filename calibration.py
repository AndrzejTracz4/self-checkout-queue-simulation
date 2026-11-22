import numpy as np
import pandas as pd
from scipy import optimize, stats

import pos_data
from params import Params

OPEN_HOUR = 6     # sklep otwierany o 6:00
CLOSE_HOUR = 22   # i zamykany o 22:00


def logistic(z):
    return 1 / (1 + np.exp(-z))


def fit_logit(n, success):
    # model logitowy P(n) = 1 / (1 + e^-(a + b ln n)), metoda największej wiarygodności
    # n: liczba produktów w każdej transakcji, success: True/False (np. czy płaci gotówką)
    table = pd.DataFrame({"n": n, "k": success}).groupby("n")["k"].agg(["sum", "size"])
    x = np.log(table.index.to_numpy(dtype=float))
    k = table["sum"].to_numpy()     # ile transakcji z sukcesem przy danym n
    m = table["size"].to_numpy()    # ile transakcji w sumie przy danym n

    def minus_log_likelihood(params):
        a, b = params
        z = a + b * x
        # ln L = suma k ln P + (m - k) ln(1 - P), zapisane w stabilnej postaci
        return -np.sum(k * z - m * np.logaddexp(0, z))

    a, b = optimize.minimize(minus_log_likelihood, x0=[0.0, -0.5]).x
    return a, b


def intercept_for_share(b, target, n, weight):
    # szuka takiego a, żeby suma weight * P(n) dała zadany udział (metoda Brenta)
    # b zostaje z danych, więc kształt krzywej się nie zmienia, przesuwa się tylko jej poziom
    x = np.log(np.asarray(n, dtype=float))

    def gap(a):
        return np.sum(weight * logistic(a + b * x)) - target

    return optimize.brentq(gap, -20, 20)


def regression(n, t):
    # ln t = b + a ln n + sigma z, metoda najmniejszych kwadratów
    x = np.log(n.to_numpy(dtype=float))
    y = np.log(t.to_numpy(dtype=float))
    r = stats.linregress(x, y)
    sigma = np.std(y - (r.intercept + r.slope * x), ddof=1)
    return r.intercept, r.slope, sigma, r.rvalue ** 2


def scan_regression(n, t):
    # ln t = b + a ln n + sigma z, tak jak u Antczaka i in. (2020):
    # 1) regresja na wszystkich transakcjach, 2) wyjątki reguła Tukeya na resztach, 3) regresja bez wyjątków
    x = np.log(n.to_numpy(dtype=float))
    y = np.log(t.to_numpy(dtype=float))

    first = stats.linregress(x, y)
    residuals = y - (first.intercept + first.slope * x)
    q1, q3 = np.percentile(residuals, [25, 75])
    is_exception = residuals > q3 + 1.5 * (q3 - q1)   # wyjątek = reszta powyżej Q3 + 1,5 IQR

    r = stats.linregress(x[~is_exception], y[~is_exception])
    fitted = r.intercept + r.slope * x
    sigma = np.std(y[~is_exception] - fitted[~is_exception], ddof=1)

    # o ile dłużej trwały wyjątki niż typowa transakcja z takim koszykiem
    typical_mean = np.exp(fitted + sigma ** 2 / 2)
    extra = t.to_numpy(dtype=float)[is_exception] - typical_mean[is_exception]
    ln_extra = np.log(extra[extra > 0])
    return {
        "b": r.intercept, "a": r.slope, "sigma": sigma, "r2": r.rvalue ** 2,
        "exception_p": is_exception.mean(),
        "extra_mean": np.exp(ln_extra.mean() + ln_extra.var(ddof=1) / 2),   # średnia z rozkładu lognormalnego
        "extra_cv": np.sqrt(np.exp(ln_extra.var(ddof=1)) - 1),
    }


def peak_hours(df, per_period=20):
    # 20 najbardziej ruchliwych godzin w każdym z trzech okresów danych;
    # przy remisie wygrywa wcześniejsza godzina, żeby wynik nie zależał od wersji pandas
    period = np.where(df["start"] < "2018-06-01", "2017-12",
                      np.where(df["start"] < "2019-03-15", "2019-02", "2019-03"))
    counts = df.assign(period=period).groupby(["period", "hour"]).size().rename("n").reset_index()
    top = (counts.sort_values(["n", "hour"], ascending=[False, True], kind="stable")
           .groupby("period").head(per_period))
    return top["hour"]


def without_idle(g):
    # reguła Tukeya: przerwa powyżej Q3 + 1,5 (Q3 - Q1) to pusta kasa, a nie obsługa
    q1, q3 = g["BreakTime"].quantile([0.25, 0.75])
    return g[(g["BreakTime"] > 0) & (g["BreakTime"] <= q3 + 1.5 * (q3 - q1))]


def arrival_profile(df, p):
    # godzina wejścia = początek transakcji - średni czas zakupów dla tego koszyka (bez górnej granicy)
    shopping = p.shop_base_s + p.shop_per_item_s * df["ArtNum"]
    entered = df["start"] - pd.to_timedelta(shopping, unit="s")
    hour = entered.dt.hour.clip(OPEN_HOUR, CLOSE_HOUR - 1)   # wejście możliwe tylko 6:00-21:59
    days = df["start"].dt.date.nunique()
    per_hour = hour.value_counts() / days                     # średnio klientów na godzinę
    return [round(float(per_hour.get(h, 0.0)), 1) for h in range(OPEN_HOUR, CLOSE_HOUR)]


if __name__ == "__main__":
    df = pos_data.clean(pos_data.load_transactions())
    df["cash"] = df["TNcash"]
    dist = pos_data.basket_distribution(df)
    n, w = dist["n"], dist["share"].to_numpy()
    p = Params()

    print(f"dni w danych: {df['start'].dt.date.nunique()}, transakcji: {len(df)}")
    print(f"w danych płaci gotówką {df['cash'].mean():.1%}, przy SCO {(df['checkout'] == 'SCO').mean():.1%}")
    print()

    # 1. gotówka: kształt z danych, poziom z NBP
    cash_a_data, cash_b = fit_logit(df["ArtNum"], df["cash"])
    cash_a = intercept_for_share(cash_b, p.cash_share, n, w)
    print(f"logit gotówki: b = {cash_b:.4f}; a = {cash_a_data:.4f} (dane), "
          f"a = {cash_a:.4f} (średnio {p.cash_share:.1%} jak w NBP)")

    # 2. preferencja SCO wśród płacących kartą: kształt z danych, poziom z danych sieci
    card = df[~df["cash"]]
    pref_a_data, pref_b = fit_logit(card["ArtNum"], card["checkout"] == "SCO")
    card_weight = w * (1 - logistic(cash_a + cash_b * np.log(n.to_numpy(dtype=float))))
    pref_a = intercept_for_share(pref_b, p.sco_share, n, card_weight)
    print(f"logit SCO wśród płacących kartą: b = {pref_b:.4f}; a = {pref_a_data:.4f} (dane), "
          f"a = {pref_a:.4f} (SCO woli {p.sco_share:.0%} wszystkich klientów)")
    print()

    # 3. czasy skanowania: regresja jak u Antczaka (bez wyjątków); wyjątki SCO pokrywają wezwania pomocy
    for checkout in ["TRAD", "SCO"]:
        g = df[df["checkout"] == checkout]
        r = scan_regression(g["ArtNum"], g["TranTime"])
        print(f"skanowanie {checkout}: b = {r['b']:.4f}, a = {r['a']:.4f}, sigma = {r['sigma']:.4f}, "
              f"R2 = {r['r2']:.2f}; wyjątki {r['exception_p']:.1%}, "
              f"dodatkowo średnio {r['extra_mean']:.1f} s, CV {r['extra_cv']:.2f}")

    # 4. przerwa u kasjera i pakowanie na SCO: tylko godziny szczytu, bez pustej kasy
    peak = df[df["hour"].isin(peak_hours(df))]
    breaks = without_idle(peak[peak["checkout"] == "TRAD"])
    k, _, theta = stats.gamma.fit(breaks["BreakTime"], floc=0)
    print(f"przerwa u kasjera: gamma k = {k:.3f}, theta = {theta:.3f} s, średnio {k * theta:.1f} s")
    packing = without_idle(peak[peak["checkout"] == "SCO"])
    b, a, sigma, _ = regression(packing["ArtNum"], packing["BreakTime"])
    print(f"pakowanie SCO: b = {b:.4f}, a = {a:.4f}, sigma = {sigma:.4f}, "
          f"średnio {packing['BreakTime'].mean():.1f} s")
    print()

    # 5. przyjścia w ciągu dnia (sklep z danych; model bierze z tego część traffic_share)
    arrivals = arrival_profile(df, p)
    print("przyjścia w sklepie z danych [kl./h] 6:00-21:00:", tuple(arrivals))
    print(f"razem {sum(arrivals):.0f} klientów dziennie; w modelu {p.traffic_share:.0%}: "
          f"{p.traffic_share * sum(arrivals):.0f} dziennie, szczyt {p.traffic_share * max(arrivals):.0f}/h")

    pos_data.RESULTS_DIR.mkdir(exist_ok=True)
    dist.to_csv(pos_data.RESULTS_DIR / "basket_distribution.csv", index=False)