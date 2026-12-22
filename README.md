# Instacart Market Basket Analysis (FP-Growth vs Apriori vs Eclat)

## Dataset
- Kaggle: [Instacart Market Basket Analysis](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis)
- Raw data is mounted directly on Kaggle (`/kaggle/input/instacart-market-basket-analysis`) and not committed to this repository.

## Project Structure
```text
.
├── configs/
├── src/
│   ├── data/            # Load & preprocess data from Kaggle input
│   ├── algorithms/      # Apriori, FP-Growth, Eclat (separate modules)
│   ├── experiments/     # Pilot study, benchmark, rule mining, offline evaluation
│   └── visualization/   # Charts & aisle network graph
├── notebooks/           # Full pipeline notebook for Kaggle
├── results/             # Output tables & figures (gitignored)
└── tests/               # Sanity & unit tests
```
