from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import simpy

from params import Params
from simulation import Store

SCO = 4                  # liczba kas SCO
SEED = 104000            # inne ziarno = inny dzień; 104000 = pierwszy dzień wariantu głównego w experiments.py
UPDATE_EVERY_S = 120     # co ile sekund symulacji odświeżamy wykres (2 min)
PAUSE_S = 0.05           # ile prawdziwych sekund trwa jedna klatka (mniej = szybciej)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a8a69e"
OUT = Path(__file__).parent / "figures" / "live_day.png"


def live_plot(env, store, fig, lines, title):
    # co 2 minuty symulacji dopisujemy nowe punkty i odświeżamy okno
    while env.now < store.close_s or store.in_store > 0:
        yield env.timeout(UPDATE_EVERY_S)
        snaps = store.snapshots
        hours = [6 + s["time"] / 3600 for s in snaps]
        lines["main"].set_data(hours, [s["main_queue"] for s in snaps])
        lines["second"].set_data(hours, [s["second_queue"] for s in snaps])
        lines["sco"].set_data(hours, [s["sco_queue"] for s in snaps])
        lines["sco_busy"].set_data(hours, [s["sco_busy"] for s in snaps])
        lines["trad_open"].set_data(hours, [s["trad_open"] for s in snaps])
        lines["help"].set_data(hours, [s["help_waiting"] for s in snaps])
        clock = 6 + env.now / 3600
        cashier = "   osoba z kasy idzie do SCO" if store.trip_active else ""
        title.set_text(f"{int(clock):02d}:{int(clock % 1 * 60):02d}   obsłużeni: {len(store.customers)}   "
                       f"asystentka: {store.assistant_place}{cashier}")
        longest = max(max(s["main_queue"], s["second_queue"], s["sco_queue"]) for s in snaps)
        fig.axes[0].set_ylim(0, max(10, longest + 1))   # oś rośnie razem z najdłuższą kolejką
        if matplotlib.get_backend().lower() == "agg":
            fig.canvas.draw()          # bez okna (np. na serwerze): tylko rysujemy
        else:
            plt.pause(PAUSE_S)         # okno: pokazujemy klatkę


if __name__ == "__main__":
    p = replace(Params(), sco_checkouts=SCO)
    env = simpy.Environment()
    store = Store(env, p, np.random.default_rng(SEED))

    fig, (ax_q, ax_b) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    title = fig.suptitle("", x=0.02, ha="left")
    lines = {
        "main": ax_q.plot([], [], color=BLUE, lw=1, label="kolejka do kasy 1 (kasjerka)")[0],
        "second": ax_q.plot([], [], color=AQUA, lw=1, label="kolejka do kasy 2 (asystentka)")[0],
        "sco": ax_q.plot([], [], color=ORANGE, lw=1, label="kolejka do SCO")[0],
        "sco_busy": ax_b.plot([], [], color=ORANGE, lw=1, label=f"zajęte kasy SCO (z {SCO})")[0],
        "trad_open": ax_b.plot([], [], color=BLUE, lw=2, label="czynne kasy tradycyjne")[0],
        "help": ax_b.plot([], [], color=GREY, lw=1, label="wezwania czekające na pomoc")[0],
    }
    ax_q.set_ylabel("osoby w kolejce")
    ax_b.set_ylabel("liczba")
    ax_b.set_xlabel("godzina")
    ax_q.set_xlim(6, 23)
    ax_q.set_ylim(0, 10)
    ax_b.set_ylim(0, SCO + 0.5)
    ax_q.legend(loc="upper left", fontsize=8)
    ax_b.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    env.process(store.arrivals())
    env.process(store.staff_process())
    env.process(store.monitor())
    env.process(live_plot(env, store, fig, lines, title))
    env.run()

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print(f"koniec dnia: {len(store.customers)} klientów, kasa 2 otwarta {len(store.staff_log)} razy, "
          f"osoba z kasy szła do SCO {store.trips} razy; wykres zapisany w figures/live_day.png")
    plt.show()   # okno zostaje otwarte, aż je zamkniesz