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

## Data figures
After preprocessing:
```bash
python -m src.visualization.eda
```
Writes PNG figures, each with a CSV of the plotted numbers, to `results/figures`:

| Figure | Shows |
|---|---|
| `01_order_counts` | Orders per split, before and after filtering |
| `02_basket_size` | Aisle basket size, before and after removing duplicate and excluded aisles |
| `03_aisle_support` | Aisle support, before and after removing duplicate aisles |
| `04_aisle_correlation` | Phi correlation heatmap of the 20 most common aisles |
| `05_long_tail` | Item support by rank, product and aisle level |
| `06_cost_drivers` | Candidate pairs, FP-tree compression and TID-list length as `min_support` falls, on a benchmark sample |

Reading notes:
- Phi compares co-purchase with what independent aisles would give. Large baskets contain more of
  everything, which alone makes phi positive, so compare cells with each other, not only with 0.
- Figure 06 explains runtime but does not measure it. It covers single items and candidate pairs
  only. The FP-tree panel shows compression; the CSV also has the number of nodes.

## Algorithms
Each algorithm is a module `src/algorithms/<name>.py` with a function of the same name:
```python
fpgrowth(baskets: list[list[int]], min_support: float, max_len: int | None = None) -> dict[frozenset[int], int]
```
It returns every frequent itemset (single items included) with its count. Use
`src.algorithms.min_count` for the threshold, so all algorithms agree on it. The experiments
find a module by its name (`apriori`, `fpgrowth`, `eclat`) and skip any not yet written.

## Experiments
After preprocessing, from the repository root. Settings are in `configs/experiments.toml`.
```bash
python -m src.experiments.benchmark --pilot   # quick check: smallest sample, one repeat
python -m src.experiments.benchmark           # RQ1
python -m src.experiments.rules               # RQ2
python -m src.experiments.combos              # combo suggestions, from the RQ2 rules
python -m src.experiments.evaluate            # RQ3
```
Each writes CSV files to `results/experiments` (`--output` to change it):

| Script | Files | Content |
|---|---|---|
| `benchmark` | `benchmark.csv`, `benchmark_summary.csv` | Runtime and peak memory per algorithm, level, sample size and `min_support` |
| `rules` | `rules_{level}.csv`, `itemsets_{level}.csv`, `rules_summary.csv` | Rules from `mine` with support, confidence and lift, with names |
| `combos` | `combos.csv` | Product rules that join different aisles, one per set of products, with the suggested ones marked |
| `evaluate` | `evaluation_valid.csv`, `evaluation_test.csv` | Hit, precision and recall@K of rule-based recommendations against a popularity baseline |

Notes:
- `benchmark` runs each measurement in a fresh process, kills it after `timeout_seconds`, and
  then skips larger samples and lower supports for that algorithm. Memory is measured on Linux
  only. It warns if two algorithms find different numbers of itemsets on the same input.
- `combos` reads `rules_product.csv` from `--output`, or from `--rules` if given. An aisle is only
  a proxy for the kind of product, so check the suggested combos by hand.
- `evaluate` shows the first half of each basket in cart order and hides the rest. It chooses
  the rule thresholds (support, confidence, lift) and the way rules are scored (best rule or
  sum of rules, weighted by lift or not) on `valid`, then runs `test` once with those choices.

## Tests
Run the tests with `python -m pytest tests`.
