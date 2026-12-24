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
| Sản phẩm | Apriori | **0,254** | **0,303** | **0,453** | – | 29,0 | 0,141 | 0,244 | **0,452** | **0,843** |
| Sản phẩm | FP-Growth | **0,254** | 0,327 | 0,460 | – | 28,0 | **0,069** | **0,205** | 0,462 | 0,984 |
| Sản phẩm | Eclat | 0,283 | 1,01 | 4,88 | – | **14,5** | 1,14 | 2,51 | 4,91 | 9,63 |
| Sản phẩm | dEclat | 0,291 | 1,21 | 6,45 | – | 14,9 | 1,39 | 3,22 | 6,45 | 12,89 |
| Nhóm hàng | Apriori | **0,095** | 0,186 | 0,326 | 0,910 | **11,5** | 0,192 | 0,444 | 0,937 | 2,20 |
| Nhóm hàng | FP-Growth | 0,098 | **0,170** | **0,254** | **0,405** | 39,3 | **0,085** | **0,198** | **0,412** | **0,879** |
| Nhóm hàng | Eclat | 0,128 | 0,274 | 0,536 | 1,11 | **11,5** | 0,234 | 0,571 | 1,11 | 2,21 |
| Nhóm hàng | dEclat | 0,137 | 0,325 | 0,822 | 1,84 | 11,8 | 0,382 | 0,933 | 1,84 | 3,66 |

Đo trên Kaggle bằng thư viện `pyfim`, cấu hình tắt các tối ưu thêm (`pyfim_basic`). Số in đậm là tốt nhất trong cùng mức.

- Các cột "tập": thời gian khi số tập phổ biến tăng, đo trên 100.000 đơn. Mức sản phẩm không đạt được mốc 100.000 tập với ngưỡng tối thiểu 50 đơn.
- Các cột "đơn": thời gian khi số đơn hàng tăng, giữ nguyên `min_support`.
- Bộ nhớ: đo ở `min_support` thấp nhất.

### Nhận xét

- **Mức nhóm hàng:** FP-Growth nhanh nhất từ mốc 1.000 tập trở lên. Ở mốc 100.000 tập, nó nhanh hơn Apriori khoảng 2,2 lần nhưng tốn bộ nhớ nhất.
- **Mức sản phẩm:** Apriori và FP-Growth gần như ngang nhau trên 100.000 đơn. FP-Growth nhanh hơn khi ít đơn, Apriori nhanh hơn ở 200.000 đơn.
- **Eclat** phụ thuộc nhiều vào cách cài đặt. Với 10.000 tập ở mức sản phẩm, cấu hình cơ bản mất 4,88 giây, còn cấu hình mặc định của `pyfim` chỉ mất 0,39 giây và nhanh nhất.
- **dEclat** chậm hơn Eclat ở mọi mốc. Ở mức sản phẩm, dữ liệu rất thưa nên dEclat phải lưu nhiều hơn Eclat khoảng 4 lần.
- Các thuật toán đều cho cùng kết quả.
