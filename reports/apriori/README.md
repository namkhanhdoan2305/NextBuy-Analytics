# Báo cáo triển khai & kiểm chứng thuật toán Apriori

> Do `.gitignore` loại trừ `*.csv`, `*.pkl`, `/data/` và `results/*`, các bảng kết quả được lưu trực tiếp trong báo cáo này. Script tái tạo kết quả nằm tại `reports/apriori/run_apriori_check.py` (ghi CSV vào `results/apriori/`).

## 1. Phạm vi
- Triển khai thuật toán **Apriori** (`src/algorithms/apriori.py`) bằng Python thuần để cắm vào pipeline chung của nhóm (phục vụ benchmark RQ1 trong `src/experiments/benchmark.py`).
- Dùng chung giao diện với `src/algorithms/__init__.py` và `fpgrowth`:
  ```python
  apriori(baskets: list[list[int]], min_support: float, max_len: int | None = None) -> dict[frozenset[int], int]
  ```
- Dùng chung ngưỡng `min_count(min_support, len(baskets))`, khử trùng lặp item trong từng giỏ, trả về mọi tập phổ biến (bao gồm tập 1 phần tử) ánh xạ tới số lần xuất hiện (`count`).

## 2. Cách cài đặt
Trong `src/algorithms/apriori.py`:
1. **L1**: Đếm tần suất từng item (khử trùng lặp trong mỗi giỏ bằng `set`), giữ các item có `count >= min_count`. Trả về sớm nếu ít hơn 2 item phổ biến hoặc `max_len == 1`.
2. **Thu gọn & gộp giỏ**: Giữ lại các item phổ biến đã sắp xếp trong mỗi giỏ, loại giỏ có độ dài `< 2`, và gộp các giỏ giống hệt nhau kèm trọng số (`weight`) bằng `Counter`.
3. **L2**: Đếm trực tiếp toàn bộ cặp `combinations(items, 2)` trên các giỏ có trọng số, giữ các cặp đạt ngưỡng `min_count`.
4. **L_k (k ≥ 3)**: Join các cặp trong `L_{k-1}` có chung `k - 2` phần tử đầu, tỉa mọi ứng viên thiếu tập con `(k - 1)` trong `L_{k-1}` (downward closure), sau đó đếm các ứng viên còn lại bằng **prefix trie** chỉ trên các giỏ có độ dài `≥ k`.

## 3. Kiểm thử (`tests/test_apriori.py`)
Các nhóm test đã kiểm tra:
- `test_textbook_example`: ví dụ giáo khoa Han, Pei & Kamber (Table 6.1, 13 tập phổ biến).
- `test_matches_brute_force`: 20 seed ngẫu nhiên có phân phối tần suất lệch, đối chiếu với vét cạn.
- `test_max_len`: kiểm tra giới hạn `max_len` ∈ `{1, 2, 3}`.
- `test_higher_k_and_pruning`: tập phổ biến bậc 4–5 và kiểm tra bước tỉa ứng viên.
- `test_duplicates_and_empty_baskets`: giỏ chứa ID trùng lặp và giỏ rỗng.
- `test_downward_closed`: kiểm tra tính chất đóng ngược của tập đầu ra.
- `test_min_count_and_validation`: kiểm tra biên làm tròn `min_count` và các lỗi đầu vào không hợp lệ.
- `test_registry_load`: kiểm tra đăng ký và nạp qua `src.algorithms.available()` / `load("apriori")`.
- `test_matches_pyfim`: đối chiếu trực tiếp với thư viện `pyfim`.

Kết quả chạy:
- `python -m pytest tests/test_apriori.py -q`: **30 passed** (bao gồm `test_matches_pyfim`).
- `python -m pytest tests -q`: **42 passed**.

## 4. Dữ liệu
Dữ liệu **Instacart Market Basket Analysis** được tiền xử lý bằng `src/data/preprocess.py` (cấu hình trong `configs/data.toml`, `seed = 42`, loại aisle `missing` và `other`). Số đơn giữ lại theo `data/cache/stats.json`:

| Tập | Đơn gốc (`orders.csv`) | Loại (không có aisle hợp lệ) | Loại (chỉ 1 sản phẩm) | Giữ lại |
|---|---:|---:|---:|---:|
| `mine` | 3.008.665 | 578 | 0 | **3.008.087** |
| `valid` | 206.209 | 60 | 10.723 | **195.426** |
| `test` | 131.209 | 50 | 6.804 | **124.355** |

Các mẫu benchmark lồng nhau trích từ `mine`: `20.000`, `50.000`, `100.000` và `200.000` đơn (ở cả 2 cấp `aisle` với 132 mục và `product` với 21.549–40.446 mục tùy mẫu).

## 5. Kết quả trên dữ liệu thật
Mỗi cấu hình trong lưới RQ1 được chạy trong tiến trình con `spawn` riêng (timeout `600s`), đo riêng thời gian khai phá (`seconds`), bộ nhớ sau khi nạp và đỉnh khi chạy (`peak_mb`), và đối chiếu khớp toàn bộ `{itemset: count}` với `pyfim` (tách khỏi phần bấm giờ).

**32/32 cấu hình hoàn thành sạch, 0 timeout, 0 lỗi, 32/32 khớp `pyfim`.**

| Level | Sample | `min_support` | `min_count` | Thời gian (s) | Số itemsets | `longest` | `base_mb` | `peak_mb` | Khớp `pyfim` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| aisle | 20.000 | 0.05 | 1.000 | 0.2495 | 156 | 4 | 48.9 | 53.1 | YES |
| aisle | 20.000 | 0.02 | 400 | 0.4772 | 834 | 5 | 49.0 | 54.5 | YES |
| aisle | 20.000 | 0.01 | 200 | 0.8667 | 2.957 | 6 | 49.2 | 55.7 | YES |
| aisle | 20.000 | 0.005 | 100 | 1.7633 | 10.423 | 7 | 49.3 | 60.6 | YES |
| aisle | 50.000 | 0.05 | 2.500 | 0.6069 | 155 | 4 | 53.7 | 63.4 | YES |
| aisle | 50.000 | 0.02 | 1.000 | 1.2816 | 838 | 5 | 54.1 | 65.5 | YES |
| aisle | 50.000 | 0.01 | 500 | 2.5862 | 2.948 | 6 | 53.8 | 67.2 | YES |
| aisle | 50.000 | 0.005 | 250 | 5.1052 | 10.426 | 7 | 54.0 | 72.4 | YES |
| aisle | 100.000 | 0.05 | 5.000 | 1.3368 | 156 | 4 | 61.5 | 80.9 | YES |
| aisle | 100.000 | 0.02 | 2.000 | 2.6874 | 834 | 5 | 61.2 | 83.1 | YES |
| aisle | 100.000 | 0.01 | 1.000 | 4.7882 | 2.914 | 6 | 60.7 | 85.4 | YES |
| aisle | 100.000 | 0.005 | 500 | 7.5395 | 10.242 | 7 | 60.8 | 91.3 | YES |
| aisle | 200.000 | 0.05 | 10.000 | 2.4671 | 155 | 4 | 75.7 | 113.0 | YES |
| aisle | 200.000 | 0.02 | 4.000 | 4.9741 | 830 | 5 | 75.2 | 118.2 | YES |
| aisle | 200.000 | 0.01 | 2.000 | 8.6806 | 2.882 | 6 | 75.3 | 122.5 | YES |
| aisle | 200.000 | 0.005 | 1.000 | **15.4198** | 10.100 | 7 | 75.3 | 128.1 | YES |
| product | 20.000 | 0.01 | 200 | 0.1116 | 117 | 2 | 55.5 | 58.4 | YES |
| product | 20.000 | 0.005 | 100 | 0.1676 | 336 | 2 | 55.8 | 63.0 | YES |
| product | 20.000 | 0.002 | 40 | 0.4343 | 1.461 | 3 | 55.6 | 75.5 | YES |
| product | 20.000 | 0.001 | 20 | 0.7435 | 4.144 | 4 | 55.7 | 93.7 | YES |
| product | 50.000 | 0.01 | 500 | 0.3771 | 117 | 2 | 70.3 | 76.1 | YES |
| product | 50.000 | 0.005 | 250 | 0.4795 | 333 | 2 | 70.2 | 81.5 | YES |
| product | 50.000 | 0.002 | 100 | 1.0592 | 1.441 | 3 | 70.3 | 104.9 | YES |
| product | 50.000 | 0.001 | 50 | 1.5462 | 4.000 | 4 | 70.0 | 138.1 | YES |
| product | 100.000 | 0.01 | 1.000 | 0.7209 | 120 | 2 | 93.5 | 104.5 | YES |
| product | 100.000 | 0.005 | 500 | 1.0238 | 332 | 2 | 94.0 | 112.0 | YES |
| product | 100.000 | 0.002 | 200 | 2.4039 | 1.439 | 3 | 93.3 | 141.5 | YES |
| product | 100.000 | 0.001 | 100 | 3.3093 | 4.014 | 4 | 93.7 | 214.8 | YES |
| product | 200.000 | 0.01 | 2.000 | 1.0747 | 118 | 2 | 140.6 | 160.1 | YES |
| product | 200.000 | 0.005 | 1.000 | 1.6439 | 335 | 2 | 140.7 | 173.6 | YES |
| product | 200.000 | 0.002 | 400 | 4.3885 | 1.435 | 3 | 140.6 | 209.7 | YES |
| product | 200.000 | 0.001 | 200 | 6.5105 | 3.951 | 4 | 140.5 | **287.7** | YES |

### Top 10 tập phổ biến (size ≥ 2) ở cấp `aisle` (`bench_20000`, `min_support = 0.05`, 156 itemsets, 0.25s)

| # | Support | Count | Tập aisle |
|---:|---:|---:|---|
| 1 | 0.3136 | 6.272 | `fresh fruits + fresh vegetables` |
| 2 | 0.2701 | 5.402 | `fresh fruits + packaged vegetables fruits` |
| 3 | 0.2300 | 4.600 | `fresh vegetables + packaged vegetables fruits` |
| 4 | 0.1857 | 3.714 | `fresh fruits + yogurt` |
| 5 | 0.1822 | 3.645 | `fresh fruits + fresh vegetables + packaged vegetables fruits` |
| 6 | 0.1644 | 3.288 | `fresh fruits + milk` |
| 7 | 0.1529 | 3.058 | `packaged cheese + fresh fruits` |
| 8 | 0.1419 | 2.839 | `fresh vegetables + yogurt` |
| 9 | 0.1320 | 2.639 | `packaged cheese + fresh vegetables` |
| 10 | 0.1261 | 2.522 | `yogurt + packaged vegetables fruits` |

### Top 10 tập phổ biến (size ≥ 2) ở cấp `product` (`bench_20000`, `min_support = 0.005`, 336 itemsets, 0.14s)

| # | Support | Count | Tập sản phẩm |
|---:|---:|---:|---|
| 1 | 0.0190 | 379 | `Bag of Organic Bananas + Organic Hass Avocado` |
| 2 | 0.0186 | 371 | `Bag of Organic Bananas + Organic Strawberries` |
| 3 | 0.0173 | 346 | `Organic Strawberries + Banana` |
| 4 | 0.0160 | 320 | `Organic Baby Spinach + Banana` |
| 5 | 0.0159 | 318 | `Bag of Organic Bananas + Organic Baby Spinach` |
| 6 | 0.0159 | 318 | `Banana + Organic Avocado` |
| 7 | 0.0134 | 267 | `Bag of Organic Bananas + Organic Raspberries` |
| 8 | 0.0124 | 249 | `Strawberries + Banana` |
| 9 | 0.0122 | 244 | `Banana + Large Lemon` |
| 10 | 0.0121 | 243 | `Organic Strawberries + Organic Hass Avocado` |

## 6. Nhận xét
- Mọi cấu hình đều hoàn thành rất xa giới hạn `600s`: lần chạy chậm nhất là `aisle`, `200.000` đơn, `min_support = 0.005` mất **15,42s** (`10.100` tập phổ biến).
- Khi giữ cố định `min_support`, thời gian chạy tăng gần như tỷ lệ thuận với số đơn (từ `20.000` lên `200.000` đơn, tức `10×`, thời gian tăng khoảng `8,7–10,4×`).
- Khi hạ `min_support`, cả số tập phổ biến lẫn thời gian chạy đều tăng mạnh (ví dụ ở `aisle 200.000`: từ `155` lên `10.100` itemsets và từ `2,47s` lên `15,42s`).
- Ở cấp `aisle`, độ dài tập phổ biến lớn nhất (`longest`) đạt tới **7** tại `min_support = 0.005`; trong khi ở cấp `product`, `longest` chỉ đạt tối đa **4** tại `min_support = 0.001`.
- Đỉnh bộ nhớ cao nhất là **287,7 MB** (`base_mb = 140,5 MB`) tại `product`, `200.000` đơn, `min_support = 0.001`.

## 7. Môi trường & hạn chế
- **Môi trường**: `13th Gen Intel(R) Core(TM) i7-13620H` (10 nhân, 16 luồng), RAM `15,7 GB`, `Microsoft Windows NT 10.0.26300.0`, `Python 3.12.10`, `polars 2.2.0`, `pyfim 6.28`, `psutil 7.2.2`.
- **Hạn chế**:
  - Mỗi cấu hình chỉ chạy **1 lần** (chưa lặp lại để lấy trung vị).
  - Bộ nhớ `peak_mb` được đo bằng **Windows peak working set** (`psutil.peak_wset`), còn `src/experiments/benchmark.py` chỉ đo bộ nhớ trên Linux (`VmRSS`/`VmHWM`).
  - Chưa chạy trên toàn bộ tập `mine` (`3.008.087` đơn).

## 8. Cách chạy lại
Từ thư mục gốc của repository:
```bash
pip install -r requirements.txt psutil
python -m src.data.preprocess --input <thư_mục_csv_instacart> --output data/cache
python reports/apriori/run_apriori_check.py --cache data/cache
python -m pytest tests/test_apriori.py
```
