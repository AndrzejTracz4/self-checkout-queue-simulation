# Retail POS Queue Simulation

Discrete-event simulation of a small Polish supermarket checkout zone: one staffed checkout, self-checkouts (SCO) and two employees, a cashier and an SCO assistant who opens a second staffed checkout when the queue grows. Built with Python and SimPy and calibrated on real point-of-sale data.

This repository contains the code for my master's thesis *"Analysis of throughput and reliability of transaction processes in self-checkout systems"* (Computer Science, Lublin University of Technology).

## Research question

How does the number of self-checkouts change waiting times, queue lengths and the work of the staff in a small supermarket?

Main variant: checkout 1 with a cashier, 4 SCO and an SCO assistant who can open checkout 2. The number of SCO changes from 3 to 6.

Hypotheses (H0 is the main research hypothesis):

- **H0 (main):** more self-checkouts make the mean wait in the checkout zone shorter.
- **H1:** with fewer self-checkouts the assistant spends more time at checkout 2, so customers at SCO wait longer for help.
- **H2:** each additional self-checkout shortens the wait less than the previous one.
- **H3:** more frequent help calls make the wait longer, and the longer the assistant's walk, the stronger this effect.

## Model in short

One simulated day: the store opens at 6:00, customers enter until 22:00, and the simulation runs until the last customer leaves. Every day starts with an empty store, so this is a terminal simulation and no warm-up period is cut (Law). Every variant runs for 300 independent days.

1. **Arrivals:** Poisson process with a different rate every hour. The daily profile comes from the POS data (entry hour = transaction start minus the mean shopping time for that basket). The store gets 35% of that traffic: about 1,460 customers per day.
2. **Basket size:** empirical distribution from the POS data.
3. **Payment:** 23.5% pay cash on average (NBP 2023, supermarkets); smaller baskets pay cash more often (shape from the POS data). Cash payers go to a staffed checkout.
4. **Shopping time:** 166 s + 37.9 s per item (Larsen et al. 2020), lognormal spread, no upper limit. At 22:00 everyone who is still shopping goes to the checkouts.
5. **SCO preference:** drawn when the customer reaches the checkouts. Card payers prefer SCO so that 55% of all customers prefer SCO (Biedronka 2026); smaller baskets prefer SCO more often (shape from the POS data).
6. **Checkout choice:** the customer estimates the wait on both sides (78.8 s per customer at a staffed checkout, 204.4 s / c at c self-checkouts) and goes where they prefer, unless the other side is faster by more than the threshold 2 × (78.8 + 204.4 / c) / 2 (130 s with 4 SCO). Every 10 s a waiting customer checks the other queues and moves if the gain is larger than the same threshold.
7. **Staffed checkout:** scan time from a log-log regression on the POS data, fitted as in Antczak et al. (2020): regression, Tukey rule on the residuals, regression without the exceptions. 1.8% of transactions get an extra delay (mean 75.3 s). Then a gamma-distributed break (mean 17.1 s).
8. **Self-checkout:** scan and packing time from regressions on the POS data. One shared queue. On average 0.1 help calls per transaction (ECR 2026), 30 s each (assumption); the SCO is blocked until the help is done.
9. **Staff:** the cashier calls the assistant when 8 or more people wait at checkout 1 for 2 minutes. The assistant needs time to react (mean 60 s, still helping at SCO), finishes the started and waiting help calls, walks to the checkout (20 s), logs in (45 s) and opens checkout 2. She closes it after 5 minutes without a queue, serves the last customer and walks back. While she is away, a help call waits for the person at the checkouts who finishes a receipt first; that person walks to the SCO, handles all waiting calls and returns.

Measured: wait, scan and service time of every customer; every 10 s the queue lengths, busy checkouts and where the staff are; utilization and busy hours of each checkout group; help calls, wait for help, hours with checkout 2 open and trips of the checkout staff to the SCO.

## Project structure

```
self-checkout-queue-simulation/
├── data/pos/          POS transaction files (CC BY-NC, see below)
├── results/           generated output (not tracked)
├── figures/           charts made by figures.py, analysis.py and live.py
├── pos_data.py        loading, cleaning, basket size distribution
├── calibration.py     parameters estimated from the data
├── params.py          all model parameters with their sources
├── simulation.py      one day of the checkout zone
├── live.py            one day with charts drawn while it runs
├── model.py           simplified M/M/c model used for verification
├── validation.py      Erlang C, Little's law, regression vs Antczak et al., stability, POS comparison
├── experiments.py     3 to 6 SCO, help calls x assistant walk, sensitivity analysis
├── analysis.py        statistics, tests of H0 to H3, sensitivity chart
├── figures.py         charts from the results of experiments.py and from the POS data
└── requirements.txt
```

## Data

The model uses the open POS dataset by Antczak and Weron:

T. Antczak, R. Weron, *Point of Sale (POS) Data from a Supermarket: Transactions and Cashier Operations*, Data 4(2) (2019) 67, https://doi.org/10.3390/data4020067

The authors published the data under the CC BY-NC license (Creative Commons Attribution-NonCommercial). The three transaction files used here are included unchanged in `data/pos/` for non-commercial use in this thesis. Source, license and file list are described in [`data/pos/README.md`](data/pos/README.md).

The data files are not covered by any license of this repository. Any reuse must follow the CC BY-NC terms and credit the authors.

## Getting started

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pos_data.py
python calibration.py
python simulation.py    # one day, quick test
python live.py          # one day with live charts
python experiments.py   # 7,800 simulated days on all CPU cores, a few minutes
python analysis.py
python validation.py
python figures.py       # needs the results of experiments.py
```

## Results

Mean of 300 days per variant:

| SCO | Wait, all [s] | Wait, staffed [s] | Wait, SCO [s] | SCO utilization | Max queue, checkout 1 | Wait for help [s] | Checkout 2 open [h] |
|---|---|---|---|---|---|---|---|
| 3 | 239 | 253 | 223 | 82% | 12.0 | 16.4 | 4.2 |
| **4** | **152** | **175** | **136** | **74%** | **10.7** | **7.7** | **1.6** |
| 5 | 82 | 116 | 61 | 64% | 8.7 | 2.5 | 0.3 |
| 6 | 48 | 88 | 26 | 55% | 7.4 | 1.5 | 0.1 |

| Hypothesis | Result | Verdict |
|---|---|---|
| H0 | each additional SCO shortens the wait: by 86, 71 and 34 s (all p < 0.001) | accepted |
| H1 | with 3, 4, 5, 6 SCO checkout 2 is open 4.2, 1.6, 0.3, 0.1 h and the wait for help is 16.4, 7.7, 2.5, 1.5 s | accepted |
| H2 | the 5th SCO gains 16 ± 7 s less than the 4th, the 6th 37 ± 5 s less than the 5th (p < 0.001) | accepted |
| H3 | 0.3 instead of 0 help calls adds 34 s with a 20 s walk, 56 s with 40 s and 103 s with 60 s | accepted |

Sensitivity analysis: changing one assumption moves the mean wait of the main variant by at most 13 s (calling the assistant after 5 minutes instead of 2).

![Mean wait by number of SCO](figures/01_czekanie_a_liczba_SCO.png)

![Queues and staff during one day](figures/05_przykladowy_dzien.png)

## Author

Andrzej Tracz, Lublin University of Technology

Thesis supervisor: Prof. Marek Miłosz