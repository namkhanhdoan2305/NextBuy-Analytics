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

## Kết quả so sánh

Notebook: [kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb)

| Mức | Thuật toán | ~100 tập (giây) | ~1.000 tập (giây) | ~10.000 tập (giây) | ~100.000 tập (giây) | Bộ nhớ (MB) | 20.000 đơn (giây) | 50.000 đơn (giây) | 100.000 đơn (giây) | 200.000 đơn (giây) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sản phẩm | Apriori | | | | | | | | | |
| Sản phẩm | FP-Growth | | | | | | | | | |
| Sản phẩm | Eclat | | | | | | | | | |
| Sản phẩm | dEclat | | | | | | | | | |
| Nhóm hàng | Apriori | | | | | | | | | |
| Nhóm hàng | FP-Growth | | | | | | | | | |
| Nhóm hàng | Eclat | | | | | | | | | |
| Nhóm hàng | dEclat | | | | | | | | | |

Bốn cột đầu là thời gian chạy khi số tập phổ biến tăng, đo trên 100.000 đơn. Bốn cột cuối là thời gian chạy khi số đơn hàng tăng.
