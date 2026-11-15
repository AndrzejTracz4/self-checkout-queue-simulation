# POS data

The three CSV files in this folder come from:

T. Antczak, R. Weron, *Point of Sale (POS) Data from a Supermarket: Transactions and Cashier Operations*, Data 4(2) (2019) 67, https://doi.org/10.3390/data4020067

- Source: supplementary materials of the article, https://www.mdpi.com/2306-5729/4/2/67/s1
- License: CC BY-NC (Creative Commons Attribution-NonCommercial), as stated by the authors in the article. The article does not give the license version. Current version: https://creativecommons.org/licenses/by-nc/4.0/
- Changes: none. The files are copied unchanged. Cleaning (removing records with zero transaction time or zero items) is done in code, in `pos_data.py`.
- Use: non-commercial, for a master's thesis only.

Files:

- `POS_transactions_20171207-20171219.csv`
- `POS_transactions_20190213-20190226.csv`
- `POS_transactions_20190328-20190410.csv`

The operator log files from the same article are not used in this project and are not included.
