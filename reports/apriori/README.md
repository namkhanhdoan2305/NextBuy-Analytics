# Báo cáo thuật toán Apriori: Độ chính xác, Luật kết hợp & Đánh giá gợi ý

> Do `.gitignore` loại trừ `*.csv`, `*.pkl`, `/data/` và `results/*`, toàn bộ bảng số liệu được lưu trực tiếp trong báo cáo này. Script tái tạo kết quả nằm tại `reports/apriori/run_apriori_check.py` (ghi CSV vào `results/apriori/`).

## 1. Phạm vi
- Triển khai thuật toán **Apriori** (`src/algorithms/apriori.py`) bằng Python thuần, hỗ trợ **cả 2 chuẩn giao diện** trong repository:
  ```python
  # Chuẩn nhánh huyhung (support tương đối, qua src/algorithms/__init__.py)
  apriori(baskets: list[list[int]], min_support: float, max_len: int | None = None) -> dict[frozenset[int], int]

  # Chuẩn nhánh main (count tuyệt đối + bộ đếm công việc `work`, kèm alias join_and_prune)
  mine(baskets: list[list[int]], min_count: int, work: Counter | None = None) -> dict[frozenset[int], int]
  ```
- Báo cáo này tập trung vào **3 tầng đánh giá chất lượng & độ chính xác**:
  1. **Độ chính xác của chính thuật toán Apriori** (khớp tuyệt đối tập phổ biến và số đếm).
  2. **Chất lượng luật kết hợp khai phá bằng Apriori (RQ2)** ở cấp `aisle` (`support`, `confidence`, `lift`).
  3. **Độ chính xác gợi ý giỏ hàng ngoại tuyến bằng luật Apriori (RQ3)** ở cấp `aisle` (`hit@K`, `precision@K`, `recall@K`, `coverage`).
- Phần thời gian chạy và bộ nhớ trên lưới RQ1 được đưa xuống **Phụ lục**.

## 2. Độ chính xác của thuật toán Apriori (Exactness: 100%)
Apriori là thuật toán **khai phá chính xác** (đếm trực tiếp, không xấp xỉ). Vì vậy, độ chính xác của cài đặt được đo bằng việc **có tìm đủ mọi tập phổ biến và đúng từng con số đếm (`count`) hay không**, không phải tỷ lệ dự đoán.

| Tầng kiểm chứng | Phạm vi kiểm tra | Kết quả |
|---|---|---|
| **Ví dụ giáo khoa & đơn vị** (`tests/test_apriori.py`) | Han, Pei & Kamber Table 6.1 (13 tập phổ biến), `max_len` ∈ `{1, 2, 3}`, bậc cao `k=4..5`, bước tỉa ứng viên, giỏ trùng/rỗng, tính chất đóng ngược, biên làm tròn `min_count`, đăng ký `load("apriori")` | **Pass toàn bộ** |
| **Đối chiếu vét cạn (`brute_force`)** | 20 bộ dữ liệu ngẫu nhiên có phân phối tần suất lệch | **20/20 khớp 100%** (0 sai số `count`) |
| **Đối chiếu thư viện chuẩn C (`pyfim`) — Unit test** | `test_matches_pyfim` (1.000 giỏ ngẫu nhiên) | **35/35** test Apriori pass (**47/47** toàn repo) |
| **Kiểm tra chuẩn `main` (`mine` & `work`)** | Ví dụ trong `docs/thuat-toan-luat-ket-hop.md`, tỉa ứng viên có tập con không phổ biến, đối chiếu cả `{itemset: count}` và `work = {candidates, scans}` trên 10 seed + edge cases với Apriori tham chiếu | **Pass 100%** (khớp tuyệt đối cả `itemsets`, `candidates`, `scans`) |
| **Đối chiếu `pyfim` — Dữ liệu thật Instacart** | Toàn bộ **32 cấu hình** lưới RQ1 (`aisle` & `product`, `20.000`–`200.000` đơn; xem Phụ lục) | **32/32 khớp 100%** (`YES` toàn bộ) |

## 3. Chất lượng luật kết hợp khai phá bằng Apriori (RQ2 — cấp `aisle`)
Khai phá trên toàn bộ tập `aisle_mine.pkl` (**3.008.087 đơn**) bằng `apriori` ở `min_support = 0.01` (`count ≥ 30.081`), `min_confidence = 0.1`, `max_len = 3`, `max_consequent = 1`:

| Chỉ số | Giá trị |
|---|---:|
| Số đơn hàng (`mine`) | 3.008.087 |
| Tổng tập phổ biến (size 1 / 2 / 3) | **2.088** (94 / 817 / 1.177) |
| Tổng số luật giữ lại (1→1 / 2→1) | **4.546** (1.240 / 3.306) |
| Số luật có tương quan dương (`lift > 1`) | **4.513** (99,27%) |
| `confidence` cao nhất | **0.9128** |
| `lift` cao nhất / trung vị | **4.6494** / **1.4946** |

### Top 15 luật kết hợp theo `lift` (`aisle`, `min_support = 0.01`, `min_confidence = 0.1`)

| # | `lift` | `confidence` | `support` | Count | Luật (`antecedent → consequent`) |
|---:|---:|---:|---:|---:|---|
| 1 | 4.6494 | 0.2866 | 0.010415 | 31.329 | `packaged vegetables fruits + dry pasta → pasta sauce` |
| 2 | 4.5756 | 0.3225 | 0.010415 | 31.329 | `pasta sauce + packaged vegetables fruits → dry pasta` |
| 3 | 4.5186 | 0.3185 | 0.012832 | 38.601 | `pasta sauce + fresh vegetables → dry pasta` |
| 4 | 4.5017 | 0.3173 | 0.013333 | 40.107 | `pasta sauce + fresh fruits → dry pasta` |
| 5 | 4.4727 | 0.2757 | 0.013333 | 40.107 | `fresh fruits + dry pasta → pasta sauce` |
| 6 | 4.4310 | 0.3123 | 0.019255 | 57.920 | `pasta sauce → dry pasta` |
| 7 | 4.4310 | 0.2731 | 0.019255 | 57.920 | `dry pasta → pasta sauce` |
| 8 | 4.3957 | 0.2710 | 0.012832 | 38.601 | `fresh vegetables + dry pasta → pasta sauce` |
| 9 | 4.0883 | 0.2996 | 0.014880 | 44.761 | `canned meals beans + fresh vegetables → canned jarred vegetables` |
| 10 | 3.8891 | 0.2698 | 0.010394 | 31.265 | `canned jarred vegetables + packaged vegetables fruits → canned meals beans` |
| 11 | 3.8797 | 0.2691 | 0.013323 | 40.076 | `fresh fruits + canned jarred vegetables → canned meals beans` |
| 12 | 3.8450 | 0.2667 | 0.014880 | 44.761 | `canned jarred vegetables + fresh vegetables → canned meals beans` |
| 13 | 3.8160 | 0.2796 | 0.010394 | 31.265 | `canned meals beans + packaged vegetables fruits → canned jarred vegetables` |
| 14 | 3.6973 | 0.2709 | 0.013323 | 40.076 | `fresh fruits + canned meals beans → canned jarred vegetables` |
| 15 | 3.5675 | 0.2614 | 0.018132 | 54.542 | `canned meals beans → canned jarred vegetables` |

### Top 10 tập phổ biến (size ≥ 2) trên mẫu `bench_20000`
- **Cấp `aisle`** (`min_support = 0.05`, 156 itemsets):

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

- **Cấp `product`** (`min_support = 0.005`, 336 itemsets):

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

## 4. Độ chính xác gợi ý giỏ hàng bằng luật Apriori (RQ3 — cấp `aisle`)
Đánh giá ngoại tuyến khớp đúng định nghĩa của `configs/experiments.toml` & `evaluate.py` (trên nhánh `huyhung`):
- Tập phổ biến được khai phá **một lần** bằng `apriori` trên `aisle_mine.pkl` (**3.008.087 đơn**) ở `min_support = 0.001`, `max_len = 3` (**31.999** tập phổ biến, **90.380** luật ở `c = 0.02`).
- Với mỗi giỏ hàng `valid`/`test` có ít nhất 2 aisle: giữ thứ tự bỏ vào giỏ (vị trí sản phẩm đầu tiên của aisle), hiển thị **50% đầu** (`known_share = 0.5`), ẩn phần còn lại.
- So sánh 3 phương pháp:
  - `popular` (baseline): gợi ý `K` aisle phổ biến nhất trong `mine` chưa có trong nửa đầu giỏ.
  - `rules`: gợi ý bằng luật Apriori (xếp hạng theo `confidence`, hòa lấy `lift`).
  - `rules+popular`: ưu tiên gợi ý từ `rules`, phần thiếu lấp đầy tới `K` bằng `popular`.
- Lưới tìm ngưỡng trên `valid` (`192.625` giỏ có ≥ 2 aisle): `min_support ∈ {0.005, 0.002, 0.001}`, `min_confidence ∈ {0.02, 0.05, 0.1, 0.2}`, chọn theo `recall@K` cao nhất.

### Cấu hình tốt nhất chọn trên `valid` (`192.625` giỏ)

| Phương pháp | `K` | `min_support` | `min_confidence` | Số luật | `hit@K` | `precision@K` | `recall@K` | `coverage` | `mean_rec` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules` | 5 | 0.001 | 0.1 | 69.534 | 0.66967 | 0.20966 | 0.26867 | 0.99948 | 4.993 |
| `rules` | 10 | 0.001 | 0.1 | 69.534 | 0.80202 | 0.15422 | 0.39051 | 0.99948 | 9.982 |
| `rules+popular` | 5 | 0.001 | 0.1 | 69.534 | 0.66978 | 0.20969 | 0.26876 | 1.00000 | 5.000 |
| `rules+popular` | 10 | 0.001 | 0.1 | 69.534 | 0.80240 | 0.15426 | 0.39079 | 1.00000 | 10.000 |

### Kết quả cuối cùng trên `test` (`122.480` giỏ)

| Phương pháp | `K` | Cấu hình | Số luật | `hit@K` | `precision@K` | `recall@K` | `coverage` | `mean_rec` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `popular` (baseline) | 5 | — | — | 0.65746 | 0.20373 | 0.25959 | 1.00000 | 5.000 |
| `rules` | 5 | `s=0.001, c=0.1` | 69.534 | 0.67276 | 0.21219 | 0.26927 | 0.99957 | 4.994 |
| `rules+popular` | 5 | `s=0.001, c=0.1` | 69.534 | **0.67290** | **0.21222** | **0.26939** | 1.00000 | 5.000 |
| `popular` (baseline) | 10 | — | — | 0.79225 | 0.15086 | 0.37840 | 1.00000 | 10.000 |
| `rules` | 10 | `s=0.001, c=0.1` | 69.534 | 0.80445 | 0.15588 | 0.39059 | 0.99957 | 9.983 |
| `rules+popular` | 10 | `s=0.001, c=0.1` | 69.534 | **0.80495** | **0.15594** | **0.39099** | 1.00000 | 10.000 |

### Nhận xét từ số liệu
- Trên tập `test`, **luật kết hợp vượt baseline `popular` ở cả 3 chỉ số độ chính xác** (`hit@K`, `precision@K`, `recall@K`):
  - Tại `K = 5`: `rules+popular` đạt `hit@5 = 0.67290` (**+0.01544**), `precision@5 = 0.21222` (**+0.00849**), `recall@5 = 0.26939` (**+0.00980**).
  - Tại `K = 10`: `rules+popular` đạt `hit@10 = 0.80495` (**+0.01270**), `precision@10 = 0.15594` (**+0.00508**), `recall@10 = 0.39099` (**+0.01259**).
- Riêng `rules` đã phủ **99,957%** số giỏ hàng ở cấp `aisle` (`mean_rec = 4.994` khi `K = 5` và `9.983` khi `K = 10`), nên `rules+popular` chỉ nhỉnh hơn `rules` một phần rất nhỏ (`+0.00012` ở `recall@5`, `+0.00040` ở `recall@10`).
- Các cặp luật mạnh nhất theo `lift` đều hợp lý về hành vi mua sắm thực tế: nhóm nấu mì Ý (`pasta sauce ↔ dry pasta`, `lift` 4.43–4.65), nhóm đồ hộp đậu/rau (`canned meals beans ↔ canned jarred vegetables`, `lift` 3.57–4.09), và gia vị/rau thơm (`spices seasonings + fresh vegetables → fresh herbs`, `lift` 3.44).
- **Lưu ý minh bạch**: Vì Apriori là thuật toán chính xác 100%, tập luật và các chỉ số `hit@K`, `precision@K`, `recall@K`, `coverage` ở đây là **chất lượng của phương pháp luật kết hợp ở cấp `aisle`** (mọi thuật toán khai phá tập phổ biến chính xác đều cho cùng kết quả này).

## 5. Cách cài đặt & Dữ liệu
### Các bước trong `src/algorithms/apriori.py`
1. **L1**: Đếm tần suất từng item (khử trùng lặp trong mỗi giỏ bằng `set`), giữ các item đạt `min_count`. Trả về sớm nếu `< 2` item phổ biến hoặc `max_len == 1`.
2. **Thu gọn & gộp giỏ**: Giữ item phổ biến đã sắp xếp trong mỗi giỏ, loại giỏ `< 2` mục, gộp các giỏ giống nhau kèm trọng số (`weight`) bằng `Counter`.
3. **L2**: Đếm trực tiếp toàn bộ cặp `combinations(items, 2)` từ các giỏ có trọng số.
4. **L_k (k ≥ 3)**: Join các cặp trong `L_{k-1}` có chung `k - 2` phần tử đầu, tỉa mọi ứng viên thiếu tập con `(k - 1)` trong `L_{k-1}` (downward closure), sau đó đếm các ứng viên còn lại bằng **prefix trie** chỉ trên các giỏ có độ dài `≥ k`.

### Số đơn hàng sau tiền xử lý (`data/cache/stats.json`)
Dữ liệu **Instacart Market Basket Analysis** xử lý qua `src/data/preprocess.py` (`configs/data.toml`, `seed = 42`, loại aisle `missing` và `other`):

| Tập | Đơn gốc (`orders.csv`) | Loại (không có aisle hợp lệ) | Loại (chỉ 1 sản phẩm) | Giữ lại |
|---|---:|---:|---:|---:|
| `mine` | 3.008.665 | 578 | 0 | **3.008.087** |
| `valid` | 206.209 | 60 | 10.723 | **195.426** |
| `test` | 131.209 | 50 | 6.804 | **124.355** |

*(Khi đánh giá cấp `aisle` ở RQ3, các giỏ chỉ còn 1 aisle sau khi gom nhóm được bỏ qua, nên còn `192.625` giỏ `valid` và `122.480` giỏ `test`.)*

## 6. Phụ lục: Hiệu năng thời gian & bộ nhớ trên lưới RQ1
Chạy mỗi cấu hình trong tiến trình con `spawn` riêng (timeout `600s`), đo riêng thời gian khai phá (`seconds`), bộ nhớ sau khi nạp (`base_mb`), đỉnh bộ nhớ (`peak_mb`), và kiểm tra khớp `pyfim` ngoài phần bấm giờ. **32/32 cấu hình hoàn thành sạch, chậm nhất 15,42s (rất xa ngưỡng 600s).**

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

### Khối lượng công việc nội tại trên `bench_20000` (`mine(..., work)` — chuẩn `main`)

| Level | `min_support` | `min_count` | Thời gian (s) | Số itemsets | `longest` | `candidates` | `scans` |
|---|---:|---:|---:|---:|---:|---:|---:|
| aisle | 0.05 | 1.000 | 0.3146 | 156 | 4 | 1.360 | 4 |
| aisle | 0.02 | 400 | 0.6282 | 834 | 5 | 4.356 | 5 |
| aisle | 0.01 | 200 | 1.1621 | 2.957 | 6 | 11.536 | 6 |
| aisle | 0.005 | 100 | 2.3609 | 10.423 | 7 | 36.128 | 7 |
| product | 0.01 | 200 | 0.1620 | 117 | 2 | 26.704 | 3 |
| product | 0.005 | 100 | 0.2268 | 336 | 2 | 55.036 | 3 |
| product | 0.002 | 40 | 0.4495 | 1.461 | 3 | 388.352 | 4 |
| product | 0.001 | 20 | 0.6578 | 4.144 | 4 | 1.749.099 | 4 |

- Khi khai phá toàn bộ `aisle_mine.pkl` (`3.008.087` đơn) ở `min_support = 0.001`, `max_len = 3` (để chạy RQ2/RQ3), Apriori mất **156,63s**.
- **Môi trường**: `13th Gen Intel(R) Core(TM) i7-13620H` (10 nhân, 16 luồng), RAM `15,7 GB`, `Microsoft Windows NT 10.0.26300.0`, `Python 3.12.10`, `polars 2.2.0`, `pyfim 6.28`, `psutil 7.2.2`.
- **Hạn chế**:
  - Mỗi cấu hình lưới RQ1 chỉ chạy **1 lần** (chưa lặp lấy trung vị).
  - `peak_mb` là Windows peak working set (`psutil.peak_wset`), còn `src/experiments/benchmark.py` chỉ đo bộ nhớ trên Linux (`VmRSS`/`VmHWM`).
  - Đánh giá RQ2/RQ3 ở báo cáo này chạy trên cấp `aisle`; cấp `product` trên toàn bộ `3M` đơn ở ngưỡng rất thấp (`0.0001`) chưa chạy trong script này.

## 7. Cách chạy lại
Từ thư mục gốc của repository:
```bash
pip install -r requirements.txt psutil
python -m src.data.preprocess --input <thư_mục_csv_instacart> --output data/cache
python reports/apriori/run_apriori_check.py --cache data/cache --section all   # chạy cả RQ1 check + RQ2/RQ3 + work
python reports/apriori/run_apriori_check.py --cache data/cache --section grid  # chỉ lưới RQ1 + pyfim
python reports/apriori/run_apriori_check.py --cache data/cache --section eval  # chỉ RQ2/RQ3 cấp aisle
python reports/apriori/run_apriori_check.py --cache data/cache --section work  # chỉ đếm candidates & scans (bench_20000)
python -m pytest tests/test_apriori.py
```
