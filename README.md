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

## Eclat
Own implementation in `src/algorithms/eclat.py` (vertical TID-lists, depth-first search over
equivalence classes, pair counting at the first level). After preprocessing:
```bash
python -m src.algorithms.eclat --level aisle --min-support 0.01
python -m src.algorithms.eclat --level product --split bench_100000 --min-support 0.001 --max-len 3
```
Writes `results/eclat/<level>_<split>_s<min_support>.csv` (size, count, support, ids, names) and
prints runtime, the TID-list representation used and the number of itemsets by size.
`--representation tidset|bitset` overrides the automatic choice (bitset for dense data).

From Python:
```python
from src.algorithms.eclat import eclat
from src.data.preprocess import load_baskets

baskets = load_baskets("/kaggle/working/cache/aisle_mine.pkl")
stats = {}
itemsets = eclat(baskets, min_support=0.01, stats=stats)  # [(itemset, count), ...]
```

## Tests
Run the tests with `python -m pytest tests`.
