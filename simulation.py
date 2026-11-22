import math

import numpy as np
import pandas as pd
import simpy

import calibration
import pos_data
from params import Params


def logistic(z):
    return 1 / (1 + math.exp(-z))


def lognormal(rng, mean, cv):
    # liczba losowa z rozkładu lognormalnego o zadanej średniej i współczynniku zmienności
    s2 = math.log(1 + cv ** 2)
    return mean * math.exp(math.sqrt(s2) * rng.normal() - s2 / 2)


class Store:

    def __init__(self, env, p, rng):
        self.env = env
        self.p = p
        self.rng = rng
        self.close_s = len(p.arrivals_per_hour) * 3600   # 16 h od otwarcia = 22:00
        self.threshold_s = p.switch_threshold_s()        # próg zmiany kolejki, zależy od liczby SCO

        # dwie kasy tradycyjne: [0] kasjerka cały dzień, [1] otwiera asystentka
        # PriorityResource: osoba z kasy, która idzie do SCO (priorytet -1), wchodzi przed klientów (0)
        self.trad = [simpy.PriorityResource(env, capacity=1) for _ in range(2)]
        self.trad_open = 1
        self.sco = simpy.Resource(env, capacity=p.sco_checkouts)   # jedna wspólna kolejka
        # asystentka: wezwania mają priorytet 0, wyjście do kasy 2 priorytet 1 (najpierw kończy pomoce)
        self.assistant = simpy.PriorityResource(env, capacity=1)

        # rozkład koszyka z danych i poziomy obu logitów dobrane do zadanych udziałów
        basket = pd.read_csv(pos_data.RESULTS_DIR / "basket_distribution.csv")
        self.basket_n = basket["n"].to_numpy()
        self.basket_cdf = basket["cdf"].to_numpy()
        n, w = self.basket_n, basket["share"].to_numpy()
        self.cash_a = calibration.intercept_for_share(p.cash_b, p.cash_share, n, w)
        card = 1 - calibration.logistic(self.cash_a + p.cash_b * np.log(n))
        self.pref_a = calibration.intercept_for_share(p.pref_b, p.sco_share, n, w * card)

        self.assistant_place = "SCO"   # gdzie jest asystentka: SCO, zbiera się, idzie, loguje się, kasa 2, wraca
        self.away = False              # True: asystentki nie ma przy SCO, wezwania obsługuje osoba z kasy
        self.pending_help = []         # wezwania czekające na osobę z kasy: (zdarzenie, czas pomocy)
        self.trip_active = False       # czy ktoś z kasy już idzie do SCO
        self.trips = 0                 # ile razy osoba z kasy poszła do SCO
        self.in_store = 0              # ilu klientów jest teraz w sklepie
        self.next_id = 0
        self.customers = []            # jeden wiersz na klienta
        self.snapshots = []            # co 10 s: kolejki, zajęte kasy, gdzie jest personel
        self.staff_log = []            # jeden wiersz na każde otwarcie kasy 2

    # --- cechy klienta ---

    def draw_basket(self):
        i = np.searchsorted(self.basket_cdf, self.rng.random())   # pierwsze n, dla którego F(n) >= u
        return int(self.basket_n[min(i, len(self.basket_n) - 1)])

    def pays_cash(self, n):
        return self.rng.random() < logistic(self.cash_a + self.p.cash_b * math.log(n))

    def prefers_sco(self, n):
        return self.rng.random() < logistic(self.pref_a + self.p.pref_b * math.log(n))

    def shopping_time(self, n):
        # średnia rośnie z koszykiem, bez górnej granicy; o 22:00 każdy kończy zakupy
        p = self.p
        t = lognormal(self.rng, p.shop_base_s + p.shop_per_item_s * n, p.shop_cv)
        return max(0.0, min(t, self.close_s - self.env.now))

    def scan_time(self, n, b, a, sigma):
        # ln T = b + a ln n + sigma z
        return math.exp(b + a * math.log(n) + sigma * self.rng.normal())

    def walk(self):
        return lognormal(self.rng, self.p.walk_mean_s, self.p.walk_cv)

    # --- wybór kasy ---

    def open_trad(self):
        return self.trad[:self.trad_open]

    def wait(self, checkout, ahead):
        # szacowane czekanie, gdy przed klientem stoi "ahead" osób
        if checkout is self.sco:
            c = self.p.sco_checkouts
            return max(0, checkout.count + ahead - c + 1) * self.p.est_sco_s / c
        return (checkout.count + ahead) * self.p.est_trad_s

    def choose_checkout(self, cash, prefers_sco):
        # klient szacuje obie strony naraz i idzie tam, gdzie woli,
        # chyba że druga strona jest szybsza o więcej niż próg
        best_trad = min(self.open_trad(), key=lambda r: self.wait(r, len(r.queue)))
        if cash:
            return best_trad          # gotówka: tylko kasa tradycyjna
        gain = self.wait(self.sco, len(self.sco.queue)) - self.wait(best_trad, len(best_trad.queue))
        if prefers_sco:
            return best_trad if gain > self.threshold_s else self.sco
        return self.sco if -gain > self.threshold_s else best_trad

    def better_checkout(self, current, request, cash):
        # czy stojący klient zyska na przejściu do innej kolejki (preferencja już się nie liczy)
        now = self.wait(current, current.queue.index(request))
        options = [r for r in self.open_trad() if r is not current]
        if not cash and current is not self.sco:
            options.append(self.sco)
        if not options:
            return None
        best = min(options, key=lambda r: self.wait(r, len(r.queue)))
        if now - self.wait(best, len(best.queue)) > self.threshold_s:
            return best
        return None

    def lane(self, checkout):
        if checkout is self.sco:
            return "SCO"
        return "kasa 1" if checkout is self.trad[0] else "kasa 2"

    # --- procesy ---

    def arrivals(self):
        # proces Poissona, w każdej godzinie z inną intensywnością
        for hour, rate in enumerate(self.p.arrivals_per_hour):
            rate *= self.p.traffic_share
            hour_end = (hour + 1) * 3600
            while rate > 0:
                gap = self.rng.exponential(3600 / rate)
                if self.env.now + gap >= hour_end:
                    break      # następne przyjście wypadłoby w kolejnej godzinie
                yield self.env.timeout(gap)
                self.env.process(self.customer())
            yield self.env.timeout(hour_end - self.env.now)

    def trad_service(self, n):
        # kasa tradycyjna: skanowanie, czasem opóźnienie, przerwa przed następnym klientem
        p = self.p
        scan = self.scan_time(n, p.trad_scan_b, p.trad_scan_a, p.trad_scan_sigma)
        exception = self.rng.random() < p.trad_exception_p
        if exception:
            scan += lognormal(self.rng, p.trad_exception_mean_s, p.trad_exception_cv)
        pause = self.rng.gamma(p.break_k, p.break_theta)
        yield self.env.timeout(scan + pause)
        return {"scan_s": scan, "exception": exception, "break_or_pack_s": pause,
                "help_calls": 0, "help_wait_s": 0.0, "help_s": 0.0, "helped_by": ""}

    def sco_service(self, n):
        # SCO: skanowanie, wezwania pomocy (kasa stoi), pakowanie
        p = self.p
        scan = self.scan_time(n, p.sco_scan_b, p.sco_scan_a, p.sco_scan_sigma)
        yield self.env.timeout(scan)
        calls = self.rng.poisson(p.intervention_rate)
        help_wait, help_time, helped_by = 0.0, 0.0, []
        for _ in range(calls):
            called = self.env.now
            duration = lognormal(self.rng, p.intervention_mean_s, p.intervention_cv)
            if not self.away:
                # asystentka jest przy SCO: od razu albo po kolei za innymi wezwaniami
                with self.assistant.request(priority=0) as request:
                    yield request
                    help_wait += self.env.now - called
                    yield self.env.timeout(duration)
                helped_by.append("asystentka")
            else:
                # asystentki nie ma: czeka na osobę z kasy, która pierwsza skończy paragon
                arrived = self.env.event()
                self.pending_help.append((arrived, duration))
                if not self.trip_active:
                    self.trip_active = True
                    self.env.process(self.cashier_trip())
                start, who = yield arrived
                help_wait += start - called
                yield self.env.timeout(duration)
                helped_by.append(who)
            help_time += duration
        pack = self.scan_time(n, p.pack_b, p.pack_a, p.pack_sigma)
        yield self.env.timeout(pack)
        return {"scan_s": scan, "exception": False, "break_or_pack_s": pack,
                "help_calls": calls, "help_wait_s": help_wait, "help_s": help_time,
                "helped_by": ", ".join(helped_by)}

    def customer(self):
        self.in_store += 1
        self.next_id += 1
        cid = self.next_id
        entered = self.env.now
        n = self.draw_basket()
        cash = self.pays_cash(n)

        yield self.env.timeout(self.shopping_time(n))
        at_checkouts = self.env.now
        prefers_sco = not cash and self.prefers_sco(n)   # krok 5: tylko płacący kartą

        checkout = self.choose_checkout(cash, prefers_sco)
        first_choice = self.lane(checkout)
        queue_seen = len(checkout.queue)                   # ile osób stało przed nim w kolejce
        wait_estimated = self.wait(checkout, queue_seen)
        request = checkout.request()
        switches = 0

        # stanie w kolejce: co 10 s klient sprawdza, czy opłaca się przejść do innej
        while True:
            yield request | self.env.timeout(self.p.check_every_s)
            if request.triggered:
                break
            better = self.better_checkout(checkout, request, cash)
            if better is not None:
                request.cancel()
                checkout = better
                request = checkout.request()
                switches += 1

        started = self.env.now
        if checkout is self.sco:
            service = yield from self.sco_service(n)
        else:
            service = yield from self.trad_service(n)
        checkout.release(request)

        self.customers.append({
            "id": cid,
            "entered": entered,                       # sekundy od 6:00
            "at_checkouts": at_checkouts,
            "started": started,
            "left": self.env.now,
            "items": n,
            "cash": cash,
            "prefers_sco": prefers_sco,
            "first_choice": first_choice,             # kasa wybrana przy dojściu
            "lane": self.lane(checkout),              # kasa, przy której był obsłużony
            "checkout": "SCO" if checkout is self.sco else "TRAD",
            "queue_seen": queue_seen,
            "wait_estimated_s": wait_estimated,
            "wait_s": started - at_checkouts,         # prawdziwe czekanie w kolejce
            "switches": switches,                     # ile razy zmienił kolejkę
            "shopping_s": at_checkouts - entered,
            "service_s": self.env.now - started,      # całe zajęcie kasy
            "in_store_s": self.env.now - entered,
            **service,                                # skan, opóźnienie, przerwa/pakowanie, pomoc
        })
        self.in_store -= 1

    # --- personel ---

    def since(self, start, condition):
        # od kiedy warunek trwa bez przerwy (None, gdy teraz nie trwa)
        if not condition:
            return None
        return self.env.now if start is None else start

    def staff_process(self):
        # asystentka: gdy przy kasie 1 stoi >= 8 osób przez 2 min, kasjerka ją woła;
        # asystentka się zbiera, kończy pomoce, idzie, loguje się i otwiera kasę 2
        p = self.p
        long_queue_since = None
        while self.env.now < self.close_s or self.in_store > 0:
            long_queue_since = self.since(long_queue_since, len(self.trad[0].queue) >= p.call_queue)
            if long_queue_since is not None and self.env.now - long_queue_since >= p.call_after_s:
                yield from self.open_second_checkout()
                long_queue_since = None
            yield self.env.timeout(p.check_every_s)

    def open_second_checkout(self):
        p = self.p
        called = self.env.now
        self.assistant_place = "zbiera się"
        yield self.env.timeout(lognormal(self.rng, p.react_mean_s, p.react_cv))   # nadal pomaga przy SCO
        hold = self.assistant.request(priority=1)    # najpierw kończy rozpoczęte i czekające pomoce
        yield hold
        left_sco = self.env.now
        self.away = True
        self.assistant_place = "idzie"
        yield self.env.timeout(self.walk())
        self.assistant_place = "loguje się"
        yield self.env.timeout(lognormal(self.rng, p.login_mean_s, p.login_cv))
        self.trad_open = 2
        self.assistant_place = "kasa 2"
        opened = self.env.now

        no_queue_since = None
        while True:   # zamyka kasę, gdy przy niej nikt nie stoi w kolejce przez 5 min
            yield self.env.timeout(p.check_every_s)
            no_queue_since = self.since(no_queue_since, not self.trad[1].queue)
            if no_queue_since is not None and self.env.now - no_queue_since >= p.close_after_s:
                break
        self.trad_open = 1                           # nowi klienci już do niej nie podchodzą
        while self.trad[1].count or self.trad[1].queue:
            yield self.env.timeout(p.check_every_s)  # obsługuje ostatniego klienta
        closed = self.env.now
        self.assistant_place = "wraca"
        yield self.env.timeout(self.walk())
        self.away = False
        self.assistant_place = "SCO"
        self.assistant.release(hold)
        self.staff_log.append({"called": called, "left_sco": left_sco, "opened": opened,
                               "closed": closed, "back": self.env.now})

    def cashier_trip(self):
        # osoba przy kasach, która pierwsza skończy paragon, idzie do SCO,
        # załatwia po kolei wszystkie czekające wezwania i wraca do swojej kasy
        requests = [c.request(priority=-1) for c in self.open_trad()]
        yield simpy.AnyOf(self.env, requests)
        got = next(r for r in requests if r.triggered)
        for r in requests:
            if r is not got:
                if r.triggered:
                    r.resource.release(r)
                else:
                    r.cancel()
        who = "kasjerka (kasa 1)" if got.resource is self.trad[0] else "asystentka (kasa 2)"
        self.trips += 1
        yield self.env.timeout(self.walk())
        while self.pending_help:
            arrived, duration = self.pending_help.pop(0)
            arrived.succeed((self.env.now, who))
            yield self.env.timeout(duration)
        self.trip_active = False
        yield self.env.timeout(self.walk())
        got.resource.release(got)

    # --- pomiar ---

    def monitor(self):
        # co 10 s "zdjęcie" strefy kasowej, aż wyjdzie ostatni klient
        while self.env.now < self.close_s or self.in_store > 0:
            self.snapshots.append({
                "time": self.env.now,
                "trad_open": self.trad_open,
                "trad_busy": sum(r.count for r in self.trad),
                "main_queue": len(self.trad[0].queue),          # kolejka do kasy 1
                "second_queue": len(self.trad[1].queue),        # kolejka do kasy 2
                "sco_busy": self.sco.count,
                "sco_queue": len(self.sco.queue),
                "assistant_place": self.assistant_place,
                "assistant_busy": self.assistant.count,
                "cashier_at_sco": self.trip_active,
                "help_waiting": len(self.assistant.queue) + len(self.pending_help),
            })
            yield self.env.timeout(self.p.snapshot_s)


def run_day(p=None, seed=0):
    # jeden dzień sklepu: otwarcie 6:00, wejścia do 22:00, symulacja trwa, aż wyjdzie ostatni klient
    p = p or Params()
    env = simpy.Environment()
    store = Store(env, p, np.random.default_rng(seed))
    env.process(store.arrivals())
    env.process(store.staff_process())
    env.process(store.monitor())
    env.run(until=48 * 3600)   # zabezpieczenie: dzień nie może trwać dłużej niż 48 h
    if store.in_store:
        raise RuntimeError(f"po 48 h w sklepie zostało {store.in_store} klientów")
    staff = pd.DataFrame(store.staff_log, columns=["called", "left_sco", "opened", "closed", "back"])
    return pd.DataFrame(store.customers), pd.DataFrame(store.snapshots), staff, store.trips


if __name__ == "__main__":
    p = Params()
    customers, snaps, staff, trips = run_day(p, seed=1)
    s = snaps[snaps["time"] < len(p.arrivals_per_hour) * 3600]   # godziny otwarcia
    c = customers

    print(f"jeden dzień: kasa 1 + {p.sco_checkouts} SCO, 2 osoby; próg zmiany kolejki {p.switch_threshold_s():.0f} s")
    print(f"klientów: {len(c)}, ostatni wyszedł o {6 + c['left'].max() / 3600:.2f} h")
    print(f"gotówka: {c['cash'].mean():.1%}, woli SCO: {c['prefers_sco'].mean():.1%}, "
          f"przy SCO: {(c['checkout'] == 'SCO').mean():.1%}, zmieniło kolejkę: {(c['switches'] > 0).mean():.1%}")
    print(f"czekanie: średnio {c['wait_s'].mean():.0f} s, mediana {c['wait_s'].median():.0f} s")
    print()
    print(c.groupby("lane")[["wait_s", "scan_s", "service_s"]].mean().round(1))
    print()
    print(f"zajętość kas tradycyjnych: {s['trad_busy'].sum() / s['trad_open'].sum():.1%}")
    print(f"zajętość kas SCO: {s['sco_busy'].mean() / p.sco_checkouts:.1%}")
    print(f"kolejka do kasy 1: śr. {s['main_queue'].mean():.1f}, max {s['main_queue'].max()}")
    print(f"kolejka do SCO: śr. {s['sco_queue'].mean():.1f}, max {s['sco_queue'].max()}")
    print(f"kasa 2: otwarta {len(staff)} razy, łącznie {(staff['closed'] - staff['opened']).sum() / 3600:.1f} h, "
          f"od wołania do otwarcia średnio {(staff['opened'] - staff['called']).mean():.0f} s")
    print(f"osoba z kasy szła do SCO {trips} razy")
    print()
    print(f"do params.py: est_trad_s = {c.loc[c.checkout == 'TRAD', 'service_s'].mean():.1f}, "
          f"est_sco_s = {c.loc[c.checkout == 'SCO', 'service_s'].mean():.1f}")