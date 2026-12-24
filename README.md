# Phân tích giỏ hàng Instacart

Bài tập lớn môn Khai phá dữ liệu: so sánh các thuật toán Apriori, FP-Growth và Eclat trên dữ liệu mua hàng của Instacart.

## Mục tiêu

- Tìm những sản phẩm và nhóm hàng thường được mua cùng nhau.
- So sánh thời gian chạy, bộ nhớ và khả năng mở rộng của các thuật toán.
- Dùng kết quả để gợi ý cách xếp kệ hàng và tạo combo.

## Dữ liệu

[Instacart Market Basket Analysis](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis) trên Kaggle: hơn 3 triệu đơn hàng, khoảng 50.000 sản phẩm, 134 nhóm hàng (aisle).

Dữ liệu được gom thành danh sách sản phẩm theo từng đơn, rồi phân tích ở hai mức: sản phẩm và nhóm hàng.

## Thuật toán

| Thuật toán | Ý tưởng | Ưu điểm | Nhược điểm |
|---|---|---|---|
| **Apriori** | Tạo các nhóm sản phẩm lớn dần, loại sớm nhóm không phổ biến | Dễ hiểu, dễ cài đặt | Quét dữ liệu nhiều lần, nhiều ứng viên |
| **FP-Growth** | Nén đơn hàng vào cây FP-tree rồi tìm trên cây | Chỉ quét dữ liệu 2 lần, không sinh ứng viên | Cây lớn khi các đơn ít giống nhau |
| **Eclat** | Lưu danh sách đơn hàng của từng sản phẩm, lấy phần giao | Không phải quét lại dữ liệu | Tốn bộ nhớ khi danh sách dài |
| **dEclat** | Như Eclat, nhưng chỉ lưu phần khác nhau giữa các danh sách | Gọn hơn khi dữ liệu dày | Kém lợi khi dữ liệu thưa |

Chi tiết và ví dụ từng bước: [docs/thuat-toan-luat-ket-hop.md](docs/thuat-toan-luat-ket-hop.md).

## Kết quả chính

Báo cáo đầy đủ: [docs/bao-cao.pdf](docs/bao-cao.pdf). Notebook đã chạy trên Kaggle: [result_pipline.ipynb](notebooks/result_pipline.ipynb).

### So sánh thuật toán

Thời gian tính bằng giây, số in đậm là nhanh nhất trong cùng mức.

| Mức | Thuật toán | ~100 tập (giây) | ~1.000 tập (giây) | ~10.000 tập (giây) | ~100.000 tập (giây) | 20.000 đơn (giây) | 50.000 đơn (giây) | 100.000 đơn (giây) | 200.000 đơn (giây) | Bộ nhớ (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sản phẩm | Apriori | **0,243** | **0,288** | 0,469 | – | 0,148 | 0,237 | **0,459** | **0,850** | 29,0 |
| Sản phẩm | FP-Growth | 0,262 | 0,316 | **0,446** | – | **0,072** | **0,197** | 0,473 | 0,978 | 28,1 |
| Sản phẩm | Eclat | 0,285 | 1,06 | 5,19 | – | 1,22 | 2,68 | 5,17 | 10,19 | 14,5 |
| Sản phẩm | dEclat | 0,294 | 1,25 | 6,68 | – | 1,44 | 3,34 | 6,62 | 13,45 | 15,0 |
| Nhóm hàng | Apriori | **0,093** | 0,192 | 0,343 | 0,982 | 0,196 | 0,453 | 0,983 | 2,25 | 11,5 |
| Nhóm hàng | FP-Growth | 0,098 | **0,170** | **0,254** | **0,412** | **0,088** | **0,207** | **0,418** | **0,936** | 39,3 |
| Nhóm hàng | Eclat | 0,128 | 0,282 | 0,550 | 1,15 | 0,245 | 0,592 | 1,15 | 2,30 | 11,6 |
| Nhóm hàng | dEclat | 0,133 | 0,335 | 0,846 | 1,90 | 0,395 | 0,966 | 1,89 | 3,78 | 11,7 |

Đo trên Kaggle bằng thư viện `pyfim`, cấu hình tắt các tối ưu thêm (`pyfim_basic`).

- Các cột "tập": thời gian khi số tập phổ biến tăng, đo trên 100.000 đơn. Mức sản phẩm không đạt được mốc 100.000 tập với ngưỡng tối thiểu 50 đơn.
- Các cột "đơn": thời gian khi số đơn hàng tăng, giữ nguyên `min_support`.
- Bộ nhớ: đo ở `min_support` thấp nhất.

Nhận xét:

- **Mức nhóm hàng:** FP-Growth nhanh nhất từ mốc 1.000 tập trở lên. Ở mốc 100.000 tập, nó nhanh hơn Apriori 2,4 lần nhưng tốn bộ nhớ nhất.
- **Mức sản phẩm:** Apriori và FP-Growth gần ngang nhau. FP-Growth nhanh hơn khi ít đơn, Apriori nhanh hơn ở 200.000 đơn.
- **Eclat** phụ thuộc nhiều vào cách cài đặt. Với 10.000 tập ở mức sản phẩm, cấu hình cơ bản mất 5,19 giây, còn cấu hình mặc định của `pyfim` chỉ mất 0,398 giây và nhanh nhất.
- **dEclat** chậm hơn Eclat ở mọi mốc trong bảng.
- Các thuật toán đều cho cùng kết quả.

### Xếp kệ và combo

Học từ 3.008.087 đơn: 611 luật giữa các nhóm hàng, 7.907 luật giữa các sản phẩm (4.338 luật khác nhóm hàng).

- **Xếp kệ:** 35 nhóm hàng được gom thành 6 khu vực. Cặp gắn kết nhất là pasta sauce và dry pasta (lift 4,43).
- **Combo nên thử:** Organic Cilantro + Limes (lift 5,75), Authentic Red Curry Paste + Organic Coconut Milk (lift 31,17), Organic Simply Naked Pita Chips + Roasted Pine Nut Hummus (lift 47,61).

### Kiểm chứng trên đơn hàng mới

Cho xem nửa đầu giỏ hàng, đoán nửa còn lại, trên 124.355 đơn của tập `test`:

| K | Cách gợi ý | Hit | Precision | Recall | F1 | Số sản phẩm được gợi ý |
|---|---|---|---|---|---|---|
| 5 | Món bán chạy | 15,35% | 3,38% | 3,61% | 3,09% | 13 |
| 5 | Chỉ luật kết hợp | 18,93% | 4,34% | 4,93% | 4,06% | 1.141 |
| 5 | Luật kết hợp + bổ sung bán chạy | 19,15% | 4,39% | 5,06% | 4,13% | 1.141 |
| 10 | Món bán chạy | 22,93% | 2,76% | 5,64% | 3,34% | 18 |
| 10 | Chỉ luật kết hợp | 27,12% | 3,42% | 7,47% | 4,21% | 1.259 |
| 10 | Luật kết hợp + bổ sung bán chạy | 27,59% | 3,47% | 7,72% | 4,29% | 1.259 |

Luật tốt hơn cách gợi ý món bán chạy ở mọi độ đo. Giá trị tuyệt đối còn thấp vì phải chọn trong gần 50.000 sản phẩm và không dùng lịch sử mua của khách.

## Cách chạy

Trên Kaggle: tạo notebook từ [kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb), thêm dataset `psparks/instacart-market-basket-analysis`, bật Internet rồi chạy hết các ô.

Chạy từng bước từ thư mục gốc của repo (phần đo tốc độ cần Linux):

```bash
pip install -r requirements.txt
python -m src.data.preprocess          # tiền xử lý, chia tập mine / valid / test
python -m src.visualization.eda        # hình về dữ liệu
python -m src.experiments.pilot        # chọn min_support để đo
python -m src.experiments.benchmark    # so sánh thuật toán
python -m src.experiments.summary      # bảng so sánh
python -m src.experiments.rules        # luật kết hợp
python -m src.experiments.recommend    # đánh giá gợi ý
python -m src.visualization.insights   # khu vực kệ hàng, combo, hình kết quả
```

Mặc định dữ liệu đọc từ `/kaggle/input`, bản đã xử lý lưu ở `/kaggle/working/cache`, kết quả ghi vào `results/`. Chạy test: `python -m pytest tests`.

## Cấu trúc

```text
configs/              ngưỡng và cấu hình thí nghiệm
docs/                 báo cáo, tài liệu thuật toán, hình
notebooks/            notebook chạy trên Kaggle và bản đã có kết quả
src/data/             tiền xử lý
src/algorithms/       Apriori, FP-Growth, Eclat, dEclat, sinh luật
src/experiments/      đo tốc độ, tìm luật, đánh giá gợi ý
src/visualization/    hình và đề xuất xếp kệ, combo
tests/                kiểm thử
```
