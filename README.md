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

## Preprocessing
In a Kaggle notebook with the dataset attached, from the repository root:
```bash
pip install -r requirements.txt
python -m src.data.preprocess
```
Settings are in `configs/data.toml`. Output goes to `/kaggle/working/cache`:

| File | Content | Used for |
|---|---|---|
| `{product,aisle}_bench_<n>.pkl` | Nested random samples of `mine` | RQ1 benchmark |
| `{product,aisle}_mine.pkl` | `prior` orders except each customer's last | RQ2 rule mining |
| `{product,aisle}_valid.pkl` | Each customer's last `prior` order, if it has 2+ products | Choosing thresholds and K |
| `{product,aisle}_test.pkl` | `train` orders with 2+ products | RQ3 final evaluation |
| `names.pkl` | ID to name maps | Labelling results |
| `stats.json` | Basket statistics of kept orders, count of every removed order | Report |

Run the tests with `python -m pytest tests`.
