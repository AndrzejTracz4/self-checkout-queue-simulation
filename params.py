from dataclasses import dataclass

# (dane)       policzył calibration.py na danych POS
# (symulacja)  średnia z dni wariantu głównego (simulation.py)
# (źródło)     wartość z badania albo raportu, opis w README
# (założenie)  wartość przyjęta przez autora, sprawdzana w analizie wrażliwości


@dataclass
class Params:
    # --- strefa kasowa: wariant główny ---
    sco_checkouts: int = 4               # kasy SCO; badamy 3-6 (założenie: wariant główny)

    # --- przyjścia do sklepu ---
    # klienci na godzinę od 6:00 do 21:00 w sklepie z danych (dane, calibration.arrival_profile)
    arrivals_per_hour: tuple = (21.3, 174.7, 217.1, 271.4, 340.2, 361.3, 363.9, 343.5,
                                323.6, 305.2, 305.6, 307.2, 294.3, 249.8, 187.6, 111.1)
    traffic_share: float = 0.35          # nasz sklep ma 35% tego ruchu (założenie)

    # --- czas zakupów: rośnie z liczbą produktów, bez górnej granicy ---
    shop_base_s: float = 166.0           # część stała: prosta przez 6,06 produktu i 6,59 min (źródło: Larsen i in. 2020)
    shop_per_item_s: float = 37.9        # 0,632 min na produkt (źródło: Larsen i in. 2020)
    shop_cv: float = 0.3                 # rozrzut wokół średniej (założenie)

    # --- płatność gotówką: P = 1 / (1 + e^-(a + b ln n)) ---
    cash_share: float = 0.235            # średnio 23,5% (źródło: NBP 2023, supermarkety)
    cash_b: float = -0.3457              # nachylenie: małe koszyki częściej gotówką (dane)

    # --- preferencja SCO wśród płacących kartą, ten sam wzór ---
    sco_share: float = 0.55              # SCO woli 55% wszystkich klientów (źródło: Biedronka 2026)
    pref_b: float = -0.8686              # nachylenie: małe koszyki częściej SCO (dane)

    # --- kasa tradycyjna: ln T = b + a ln n + sigma z, regresja jak u Antczaka (dane) ---
    trad_scan_b: float = 2.1218          # poziom
    trad_scan_a: float = 0.6972          # nachylenie
    trad_scan_sigma: float = 0.4150
    trad_exception_p: float = 0.018      # 1,8% transakcji z opóźnieniem, reguła Tukeya (dane)
    trad_exception_mean_s: float = 75.3  # opóźnienie średnio 75,3 s (dane)
    trad_exception_cv: float = 0.75
    break_k: float = 4.536               # przerwa przed następnym klientem, gamma, śr. 17,1 s (dane)
    break_theta: float = 3.771

    # --- kasa SCO: skanowanie i pakowanie, ten sam wzór (dane) ---
    sco_scan_b: float = 3.1117
    sco_scan_a: float = 0.6721
    sco_scan_sigma: float = 0.4166
    pack_b: float = 3.4315               # pakowanie, śr. 56,6 s (dane)
    pack_a: float = 0.2612
    pack_sigma: float = 0.4912

    # --- wybór kolejki i zmiana kolejki w trakcie stania ---
    est_trad_s: float = 78.8             # średnie zajęcie kasy tradycyjnej przez klienta (symulacja)
    est_sco_s: float = 204.4             # średnie zajęcie kasy SCO przez klienta (symulacja)
    switch_people: float = 2.0           # zmiana kolejki, gdy zysk > 2 przesunięcia kolejki (założenie)
    check_every_s: float = 10.0          # co ile sekund stojący klient sprawdza inne kolejki (założenie)

    # --- wezwania pomocy na SCO ---
    intervention_rate: float = 0.1       # 1000 wezwań na 10 000 transakcji (źródło: ECR 2026, rys. 7)
    intervention_mean_s: float = 30.0    # jedna pomoc średnio 30 s (założenie)
    intervention_cv: float = 0.5         # (założenie)

    # --- personel: kasjerka przy kasie 1, asystentka przy SCO otwiera kasę 2 ---
    call_queue: int = 8                  # kasjerka woła, gdy w kolejce stoi >= 8 osób (założenie)
    call_after_s: float = 120.0          # ... przez 2 min bez przerwy (założenie)
    react_mean_s: float = 60.0           # asystentka się zbiera, nadal przy SCO (założenie)
    react_cv: float = 0.5
    walk_mean_s: float = 20.0            # przejście między SCO a kasą (założenie)
    walk_cv: float = 0.3
    login_mean_s: float = 45.0           # logowanie i otwarcie kasy 2 (założenie)
    login_cv: float = 0.5
    close_after_s: float = 300.0         # zamyka kasę 2, gdy przez 5 min nikt w niej nie czeka (założenie)

    # --- pomiar ---
    snapshot_s: float = 10.0             # co ile sekund zapisujemy stan strefy kasowej

    def switch_threshold_s(self):
        # próg zmiany kolejki: 2 osoby × średni czas przesunięcia kolejki o jedną osobę
        # kasa przesuwa się co est_trad_s, SCO co est_sco_s / liczba SCO; bierzemy zwykłą średnią
        return self.switch_people * (self.est_trad_s + self.est_sco_s / self.sco_checkouts) / 2