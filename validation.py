import math

import numpy as np

import model
import pos_data
from params import Params
from simulation import lognormal_params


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


def confidence_interval(values):
    values = np.asarray(values)
    half = 2.045 * values.std(ddof=1) / math.sqrt(len(values))   # t(0,975; 29)
    return values.mean(), half


def model_transaction_times(df, p, rng):
    # czasy transakcji z modelu dla prawdziwych koszyków z danych (bez przerw i pakowania,
    # bo w danych POS TranTime też ich nie obejmuje)
    times = {}
    for checkout in ["TRAD", "SCO"]:
        n = df.loc[df["checkout"] == checkout, "ArtNum"].to_numpy(dtype=float)
        z = rng.normal(size=len(n))
        if checkout == "TRAD":
            t = np.exp(p.trad_b + p.trad_a * np.log(n) + p.trad_sigma * z)
            mu, s = lognormal_params(p.trad_exception_mean_s, p.trad_exception_cv)
            exception = rng.random(len(n)) < p.trad_exception_p
            t = t + exception * np.exp(mu + s * rng.normal(size=len(n)))
        else:
            t = np.exp(p.sco_b + p.sco_a * np.log(n) + p.sco_sigma * z)
        times[checkout] = t
    return times


def compare_with_pos():
    # walidacja: czy czasy transakcji z modelu wyglądają jak prawdziwe
    df = pos_data.clean(pos_data.load_transactions())
    times = model_transaction_times(df, Params(), np.random.default_rng(0))
    print("walidacja z danymi POS: czas transakcji [s] (średnia / mediana / 90. percentyl)")
    for checkout, t in times.items():
        data = df.loc[df["checkout"] == checkout, "TranTime"].to_numpy()
        print(f"  {checkout}: dane {data.mean():.1f} / {np.median(data):.0f} / {np.percentile(data, 90):.0f}"
              f" | model {t.mean():.1f} / {np.median(t):.0f} / {np.percentile(t, 90):.0f}")


if __name__ == "__main__":
    lam, service, c = 80, 150, 4
    replications = 30

    results = [model.run(c, lam, service, hours=10, seed=r) for r in range(replications)]

    theory = erlang_c_wait(lam, service, c)
    waits = [r["mean_wait_s"] for r in results]
    mean_wait, half = confidence_interval(waits)

    print(f"M/M/{c}, lambda = {lam}/h, obsługa {service} s, obciążenie {lam * service / 3600 / c:.0%}")
    print(f"Erlang C (wzór):   {theory:.1f} s")
    print(f"symulacja:         {mean_wait:.1f} ± {half:.1f} s")
    ok = abs(mean_wait - theory) <= half
    print("wzór mieści się w przedziale ufności:", "TAK" if ok else "NIE")

    L = np.mean([r["mean_in_system"] for r in results])
    W = np.mean([r["mean_time_in_system_s"] for r in results])
    print(f"\nprawo Little'a: L = {L:.3f}, lambda * W = {lam / 3600 * W:.3f}")

    print()
    compare_with_pos()
