# Dataset notes

## Synthetic demonstration table

`data/sample_transactions.csv` is deterministically generated and contains 1,200 rows. Columns include transaction_id, timestamp, amount, card_id, device_id, merchant_id, ip_subnet, channel, country, account_age_days and is_fraud. The generator intentionally correlates some signals with the label. This makes the sample useful to exercise scoring, graph construction and display, but unsuitable as a scientific benchmark.

## IEEE-CIS

Acquire directly through Kaggle after account access and terms acceptance (see README). Use labeled training transaction rows only. Merge optional identity rows by `TransactionID`; retain `isFraud` as the label. `TransactionDT` is a seconds-like elapsed time; the parser maps it to a UTC-anchored timeline solely to preserve order and relative intervals. `card1`, `addr1`, `addr2` are available as entity graph keys and removed from predictive columns. The mapping is a research choice, not a claim of globally unique identities.

Record the source URL, download date, Kaggle terms version, row/column counts, merge cardinality, label prevalence, null rates and any subsampling in your experiment notes. Never publish raw competition data unless its terms explicitly allow it.
