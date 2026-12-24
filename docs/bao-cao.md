# Phân tích giỏ hàng siêu thị bằng FP-Growth

Đề tài: dùng FP-Growth để tìm các sản phẩm hay được mua cùng nhau, từ đó gợi ý cách sắp xếp kệ hàng và combo khuyến mãi.

Mọi số liệu trong báo cáo lấy từ lần chạy trên Kaggle lưu ở [result_pipline.ipynb](../notebooks/result_pipline.ipynb) (phiên bản code `a497d25`).

## Tóm tắt

Nhóm khai phá hơn 3 triệu đơn hàng của Instacart ở hai mức: nhóm hàng (aisle) để xếp kệ và sản phẩm để làm combo. Kết quả chính:

- **Chọn thuật toán:** ở mức nhóm hàng, FP-Growth nhanh nhất từ mốc khoảng 1.000 tập phổ biến trở lên và nhanh hơn Apriori 2,4 lần ở mốc khoảng 100.000 tập. Đổi lại, nó dùng nhiều bộ nhớ nhất. Ở mức sản phẩm, FP-Growth và Apriori gần ngang nhau.
- **Luật kết hợp:** có 611 luật giữa các nhóm hàng và 7.907 luật giữa các sản phẩm, trong đó 4.338 luật nối các sản phẩm khác nhóm hàng.
- **Xếp kệ:** 35 nhóm hàng được gom thành 6 khu vực. Cặp gắn kết nhất là sốt mì Ý và mì Ý khô (lift 4,43).
- **Combo:** các cặp nên thử gồm rau mùi và chanh xanh, sốt cà ri đỏ và nước cốt dừa, bánh pita chips và hummus.
- **Kiểm chứng:** trên 124.355 đơn chưa dùng để học, gợi ý theo luật đạt Recall@10 là 7,72%, so với 5,64% khi luôn gợi ý món bán chạy.

## 1. Bài toán

Một siêu thị có thể tăng số món trong mỗi giỏ bằng cách đặt các món hay mua cùng nhau ở gần nhau, hoặc bán chúng theo combo. Muốn vậy phải biết những món nào thật sự đi cùng nhau, thay vì chỉ cùng bán chạy.

Báo cáo trả lời ba câu hỏi:

1. FP-Growth có phù hợp với dữ liệu này hơn Apriori, Eclat và dEclat không, xét về thời gian và bộ nhớ?
2. Những nhóm hàng và sản phẩm nào hay được mua cùng nhau, và từ đó nên xếp kệ, làm combo thế nào?
3. Các luật tìm được có còn đúng trên những đơn hàng mới không?

### Các độ đo

Với luật $X \rightarrow Y$ (đơn có $X$ thì thường có $Y$):

| Độ đo | Cách tính | Ý nghĩa |
|---|---|---|
| Support | số đơn chứa cả $X$ và $Y$ / tổng số đơn | Luật xuất hiện nhiều đến đâu |
| Confidence | support của $X \cup Y$ / support của $X$ | Trong các đơn có $X$, bao nhiêu phần có $Y$ |
| Lift | confidence / support của $Y$ | Lớn hơn 1 nghĩa là mua cùng nhau nhiều hơn mức ngẫu nhiên |
| Zhang | từ −1 đến 1 | Dương là hút nhau, âm là đẩy nhau |

Chỉ dùng confidence thì dễ nhầm: món nào cũng "dẫn tới" chuối, vì chuối có mặt trong rất nhiều đơn. Vì vậy các luật được lọc thêm bằng lift và Zhang.

## 2. Dữ liệu

Bộ [Instacart Market Basket Analysis](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis) có 3.214.874 đơn trong phần `prior`, 32.434.489 dòng sản phẩm, 49.688 sản phẩm và 134 nhóm hàng. Một đơn có trung bình 10,1 món.

### 2.1. Vấn đề và cách xử lý

- **Dữ liệu rất thưa.** Nếu lưu thành bảng 0/1 thì 99,98% số ô là 0, và 100.000 đơn đã cần khoảng 5 GB. Mỗi đơn vì thế được lưu thành danh sách mã sản phẩm.
- **Nhóm hàng bị đếm trùng.** 71,4% số đơn có ít nhất hai món cùng nhóm. Đếm theo món thì "fresh fruits" có support 113,3%, vượt quá 100%. Đếm mỗi nhóm một lần trong một đơn thì con số đúng là 55,7%.
- **Nhóm không có ý nghĩa.** Hai nhóm `missing` và `other` không giúp gì cho việc xếp kệ nên bị bỏ ở mức nhóm hàng.

![Support của 15 nhóm hàng phổ biến nhất trước và sau khi bỏ đếm trùng](images/03_aisle_support.png)

*Hình 1. Support của 15 nhóm hàng phổ biến nhất, trước và sau khi bỏ đếm trùng.*

Support giảm rất nhanh theo thứ hạng: chỉ khoảng 100 sản phẩm có mặt trong hơn 1% số đơn. Muốn tìm được các cặp sản phẩm thì phải đặt ngưỡng support thấp, và đây là lý do tốc độ của thuật toán quan trọng.

![Support theo thứ hạng của sản phẩm và nhóm hàng](images/05_long_tail.png)

*Hình 2. Phân phối đuôi dài của sản phẩm và nhóm hàng.*

### 2.2. Chia dữ liệu theo thời gian

Đơn của mỗi khách được chia theo thứ tự mua, để không dùng đơn tương lai khi học.

| Tập | Nội dung | Số đơn ban đầu | Số đơn còn lại | Dùng để |
|---|---|---|---|---|
| `mine` | Các đơn cũ | 3.008.665 | 3.008.087 | Tìm luật, đo tốc độ |
| `valid` | Đơn `prior` cuối của mỗi khách | 206.209 | 195.426 | Chọn cấu hình gợi ý |
| `test` | Đơn cuối cùng (`train`) | 131.209 | 124.355 | Đánh giá cuối |

Các đơn bị loại gồm đơn chỉ có nhóm vô nghĩa, và đơn một món ở `valid`, `test` vì không thể vừa cho xem vừa giấu. Đơn một món vẫn được giữ trong `mine` để support không bị lệch.

## 3. Thuật toán

Cả bốn thuật toán đều tìm chính xác mọi tập phổ biến, nên cho cùng một kết quả và chỉ khác chi phí. Chúng cùng dựa trên một tính chất: nếu một tập không phổ biến thì mọi tập chứa nó cũng không phổ biến.

| Thuật toán | Cách làm | Chi phí chính |
|---|---|---|
| Apriori | Ghép tập nhỏ thành ứng viên lớn hơn, quét dữ liệu để đếm | Số ứng viên và số lần quét |
| FP-Growth | Nén các đơn vào cây FP-tree rồi tìm trên cây | Số nút của cây |
| Eclat | Lưu danh sách đơn chứa mỗi món, đếm bằng phép giao | Độ dài các danh sách |
| dEclat | Như Eclat nhưng lưu phần chênh lệch giữa các danh sách | Độ dài phần chênh lệch |

### 3.1. FP-Growth hoạt động thế nào

1. Quét lần một: đếm từng món, bỏ món không đủ ngưỡng, xếp các món còn lại từ phổ biến đến ít phổ biến.
2. Quét lần hai: đưa từng đơn vào cây theo thứ tự đó. Các đơn có phần đầu giống nhau dùng chung nhánh.
3. Với mỗi món, lấy các đường đi từ nó lên gốc.
4. Dựng cây con từ các đường đi này rồi lặp lại.

Ví dụ với 5 đơn `ABC`, `AB`, `ACD`, `BCD`, `ABCE` và ngưỡng 2 đơn. Món E chỉ có trong 1 đơn nên bị loại. Cây thu được:

```text
gốc
├── A:4
│   ├── B:3
│   │   └── C:2
│   └── C:1
│       └── D:1
└── B:1
    └── C:1
        └── D:1
```

Từ cây này tìm được 9 tập phổ biến: A, B, C, D, AB, AC, BC, CD và ABC. Cả bốn thuật toán đều cho đúng 9 tập này.

Giải thích chi tiết từng thuật toán: [thuat-toan-luat-ket-hop.md](thuat-toan-luat-ket-hop.md).

## 4. So sánh thuật toán

### 4.1. Cách đo

- Đo trên các mẫu ngẫu nhiên từ 20.000 đến 200.000 đơn lấy từ `mine`.
- Ngưỡng `min_support` được chọn sao cho số tập phổ biến vào khoảng 100, 1.000, 10.000 và 100.000. Mức sản phẩm không đạt mốc cuối, vì ngưỡng khi đó sẽ thấp hơn 50 đơn.
- Mỗi lần đo chạy trong một tiến trình riêng. Mỗi cấu hình ở bảng 1 đo 5 lần theo thứ tự xáo trộn, lấy trung vị.
- Bảng 1 dùng thư viện `pyfim` (viết bằng C) với các tối ưu thêm đã tắt, để so các thuật toán ở dạng gần bản gốc nhất. Bản Python tự viết dùng để đếm khối lượng việc.

### 4.2. Thời gian và bộ nhớ

**Bảng 1. Thời gian chạy (giây) và bộ nhớ.** Số in đậm là nhanh nhất trong cùng mức.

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

Các cột "tập" đo trên 100.000 đơn. Các cột "đơn" giữ nguyên ngưỡng thấp nhất và tăng số đơn. Bộ nhớ đo ở ngưỡng thấp nhất.

![Thời gian chạy khi giảm min_support](images/07_benchmark_runtime.png)

*Hình 3. Thời gian chạy khi giảm `min_support` (trục dọc thang log).*

![Thời gian chạy khi tăng số đơn](images/08_benchmark_scale.png)

*Hình 4. Thời gian chạy khi tăng số đơn hàng.*

**Mức nhóm hàng.** FP-Growth nhanh nhất từ mốc khoảng 1.000 tập và khoảng cách rộng dần khi ngưỡng giảm. Ở mốc khoảng 100.000 tập, nó mất 0,412 giây, còn Apriori mất 0,982 giây. Khi tăng lên 200.000 đơn, FP-Growth vẫn nhanh hơn Apriori 2,4 lần. Cái giá là bộ nhớ: 39,3 MB so với 11,5 MB.

**Mức sản phẩm.** FP-Growth và Apriori gần ngang nhau. FP-Growth nhanh hơn khi có 20.000 và 50.000 đơn, Apriori nhanh hơn ở 200.000 đơn (0,850 so với 0,978 giây). Trên 100.000 đơn, khoảng 0,22 giây trong các con số này chỉ là thời gian chép dữ liệu vào `pyfim`. Eclat và dEclat ở cấu hình cơ bản chậm hơn FP-Growth hơn 10 lần ở mốc khoảng 10.000 tập.

### 4.3. Vì sao có sự khác biệt

**Bảng 2. Khối lượng việc khi giảm ngưỡng**, đếm bằng bản Python tự viết trên 20.000 đơn.

| Mức | min_support | Apriori | FP-Growth | Eclat | dEclat |
|---|---|---|---|---|---|
| Sản phẩm | 0,23% | 288.045 ứng viên | 72.479 nút | 135.172 mã đơn | 278.026 mã đơn |
| Sản phẩm | 0,06% | 4.881.780 ứng viên | 170.813 nút | 294.260 mã đơn | 1.243.009 mã đơn |
| Nhóm hàng | 0,56% | 30.417 ứng viên | 257.865 nút | 2.041.625 mã đơn | 2.260.600 mã đơn |
| Nhóm hàng | 0,15% | 235.029 ứng viên | 881.406 nút | 6.118.477 mã đơn | 5.714.426 mã đơn |

Các đơn vị khác nhau nên chỉ so mức tăng của từng thuật toán. Ở mức sản phẩm, khi ngưỡng giảm từ 0,23% xuống 0,06%, số ứng viên của Apriori tăng gần 17 lần, còn số nút của FP-Growth chỉ tăng 2,4 lần. Với bản Python, Apriori vì thế mất 12,53 giây còn FP-Growth mất 1,06 giây.

dEclat không có lợi ở mức sản phẩm: dữ liệu quá thưa nên phần chênh lệch dài hơn cả danh sách gốc, phải lưu nhiều hơn Eclat 4,2 lần.

![Các yếu tố làm tăng chi phí của từng thuật toán](images/06_cost_drivers.png)

*Hình 5. Số cặp ứng viên, độ nén của FP-tree và độ dài TID-list khi giảm ngưỡng.*

### 4.4. Kết luận có phụ thuộc cách cài đặt không

Có, và cần nói rõ điều này:

- Với cấu hình mặc định của `pyfim`, Eclat tự chọn cách làm phù hợp và nhanh nhất ở mức sản phẩm tại ngưỡng 0,23% và 0,06% (0,308 và 0,398 giây).
- Với bản Python tự viết, Eclat nhanh nhất ở mức nhóm hàng.
- Với cả hai cấu hình `pyfim`, FP-Growth nhanh nhất ở mức nhóm hàng từ ngưỡng 1,7% trở xuống. Hai mẫu ngẫu nhiên khác, đo ở ngưỡng 0,56%, cũng cho kết quả này.

Nhóm chọn FP-Growth vì nó ổn định: trong bảng 1, nó luôn nhanh nhất hoặc gần nhanh nhất ở cả hai mức, và thời gian tăng chậm khi ngưỡng giảm. Điều đó cần thiết, vì muốn tìm combo phải dùng ngưỡng thấp.

## 5. Luật kết hợp

Luật được học từ 3.008.087 đơn của tập `mine` bằng FP-Growth, với các ngưỡng sau:

| | Nhóm hàng (xếp kệ) | Sản phẩm (combo) |
|---|---|---|
| Support tối thiểu | 1% | 0,03% (khoảng 900 đơn) |
| Confidence tối thiểu | 10% | 10% |
| Lift tối thiểu | 1,2 | 1,5 |
| Zhang tối thiểu | 0,1 | 0,1 |
| Số món tối đa trong một luật | 2 | 3 |
| Số luật còn lại | 611 | 7.907 |

Luật thừa cũng bị bỏ: nếu $X' \rightarrow Y$ đã có confidence bằng hoặc cao hơn thì không giữ $X \rightarrow Y$ với $X$ chứa $X'$. Mỗi tập chỉ giữ một chiều, là chiều có confidence cao nhất.

**Bảng 3. Mười cặp nhóm hàng có lift cao nhất**

| Mua | Thường mua thêm | Số đơn | Support | Confidence | Lift | Zhang |
|---|---|---|---|---|---|---|
| pasta sauce | dry pasta | 57.920 | 1,925% | 31,2% | 4,43 | 0,83 |
| canned meals beans | canned jarred vegetables | 54.542 | 1,813% | 26,1% | 3,57 | 0,77 |
| spices seasonings | canned jarred vegetables | 32.268 | 1,073% | 20,7% | 2,83 | 0,68 |
| canned jarred vegetables | soup broth bouillon | 49.372 | 1,641% | 22,4% | 2,71 | 0,68 |
| spices seasonings | fresh herbs | 38.961 | 1,295% | 25,0% | 2,68 | 0,66 |
| frozen appetizers sides | frozen meals | 30.357 | 1,009% | 19,6% | 2,68 | 0,66 |
| fruit vegetable snacks | energy granola bars | 31.743 | 1,055% | 22,8% | 2,63 | 0,65 |
| tortillas flat bread | canned meals beans | 30.689 | 1,02% | 18,2% | 2,62 | 0,66 |
| breakfast bakery | other creams cheeses | 46.561 | 1,548% | 22,5% | 2,60 | 0,66 |
| dry pasta | canned jarred vegetables | 39.910 | 1,327% | 18,8% | 2,57 | 0,66 |

Đọc dòng đầu: trong 100 đơn có sốt mì Ý, khoảng 31 đơn có cả mì Ý khô, gấp 4,43 lần tỷ lệ mua mì Ý khô chung.

Ở mức sản phẩm, các luật có lift cao nhất phần lớn nối các vị khác nhau của cùng một món, ví dụ sữa chua hạnh nhân vị việt quất và vị dâu. Vì vậy luật combo chỉ lấy các sản phẩm khác nhóm hàng, còn lại 4.338 luật.

## 6. Đề xuất

### 6.1. Sắp xếp kệ hàng

Từ 45 cặp nhóm hàng gắn kết nhất, thuật toán phân cụm Greedy Modularity gom 35 nhóm hàng thành 6 khu vực.

![Mạng lưới các nhóm hàng và 6 khu vực](images/09_aisle_network.png)

*Hình 6. Mạng lưới nhóm hàng. Mỗi màu là một khu vực, cạnh càng dày thì lift càng cao.*

**Bảng 4. Sáu khu vực kệ hàng**

| Khu vực (Zone) | Số kệ | Lift TB nội khu | Các nhóm hàng (aisle) nên bố trí liền kề | Liên kết mạnh nhất |
|---|---|---|---|---|
| Zone 1 | 9 | 2,10 | crackers, chips pretzels, fruit vegetable snacks, fresh dips tapenades, energy granola bars, cookies cakes, popcorn jerky, preserved dips spreads, instant foods | energy granola bars ↔ fruit vegetable snacks (lift 2,63) |
| Zone 2 | 9 | 2,61 | fresh herbs, canned jarred vegetables, canned meals beans, dry pasta, soup broth bouillon, spices seasonings, pasta sauce, tortillas flat bread, fresh vegetables | dry pasta ↔ pasta sauce (lift 4,43) |
| Zone 3 | 8 | 2,14 | frozen breakfast, lunch meat, frozen meals, hot dogs bacon sausage, packaged cheese, cereal, frozen appetizers sides, bread | frozen meals ↔ frozen appetizers sides (lift 2,68) |
| Zone 4 | 5 | 2,26 | baking ingredients, other creams cheeses, butter, oils vinegars, breakfast bakery | breakfast bakery ↔ other creams cheeses (lift 2,60) |
| Zone 5 | 2 | 2,06 | granola, yogurt | yogurt ↔ granola (lift 2,06) |
| Zone 6 | 2 | 1,97 | soy lactosefree, tofu meat alternatives | soy lactosefree ↔ tofu meat alternatives (lift 1,97) |

Cách áp dụng:

- Zone 2 là khu nấu ăn: đặt sốt mì Ý cạnh mì Ý khô, đặt rau củ đóng hộp, đậu đóng hộp và nước dùng gần nhau.
- Zone 1 là khu đồ ăn vặt: đặt thanh granola cạnh snack trái cây.
- Zone 4 là khu làm bánh và bữa sáng: đặt phô mai kem (`other creams cheeses`) gần bánh mì ăn sáng.
- Rau tươi và trái cây tươi có mặt cùng nhau trong 31,75% số đơn. Đây là nhóm hàng thiết yếu, nên siêu thị có thể thử dùng chúng để dẫn khách đi qua các kệ khác. Hiệu quả của cách này cần kiểm chứng tại cửa hàng.

### 6.2. Combo khuyến mãi

Bảng 5 là các combo nhóm chọn từ hai bảng đề xuất trong notebook: combo có nhiều đơn và combo gắn kết mạnh.

**Bảng 5. Các combo nên thử**

| Mua | Tặng kèm hoặc giảm giá | Số đơn | Confidence | Lift | Gợi ý dùng |
|---|---|---|---|---|---|
| Organic Raspberries | Organic Strawberries | 31.583 | 24,6% | 2,97 | Combo quả mọng, phù hợp khuyến mãi rộng |
| Organic Yellow Onion | Organic Hass Avocado | 18.816 | 17,7% | 2,63 | Làm salad, guacamole |
| Organic Cilantro | Limes | 16.146 | 25,1% | 5,75 | Nấu món Mexico, món Á |
| Organic Garlic | Limes | 14.981 | 14,5% | 3,32 | Gia vị nấu ăn |
| Organic Simply Naked Pita Chips | Roasted Pine Nut Hummus | 1.389 | 16,6% | 47,61 | Đồ ăn nhẹ, bánh và sốt chấm |
| Authentic Red Curry Paste | Organic Coconut Milk | 971 | 26,5% | 31,17 | Combo nấu cà ri |

Cột "gợi ý dùng" là suy luận của nhóm về mục đích mua, không phải thông tin có trong dữ liệu.

Ba loại luật nhóm không đưa vào bảng, dù chúng xếp hạng cao:

- **Cùng món khác vị.** Các cặp sữa chua "Oh My Yog!" có lift 724,71 và 527,89, và cặp nước ép có ga vị mâm xôi đen với vị quýt có lift 105,25. Chúng lọt qua bộ lọc khác nhóm hàng vì được xếp ở hai nhóm khác nhau. Loại này hợp với khuyến mãi "mua nhiều vị giảm giá" hơn.
- **Luật dẫn tới chuối.** Organic Baby Spinach → Bag of Organic Bananas có nhiều đơn nhất (46.843) nhưng lift chỉ 1,75. Khách vốn đã hay mua chuối, nên giảm giá thêm có thể ít tác dụng.
- **Luật khó giải thích hoặc giống nhau về công dụng**, ví dụ hai loại snack trộn Pub Mix → Trail Mix.

![Support và lift của các combo khác nhóm hàng](images/10_combo_landscape.png)

*Hình 7. Support và lift của các combo khác nhóm hàng. Combo có lift rất cao thường có rất ít đơn.*

## 7. Kiểm chứng trên đơn hàng mới

Để biết luật có còn đúng với đơn mới không, nhóm cho xem nửa đầu mỗi giỏ và dùng luật để đoán nửa còn lại. Cách làm này được so với việc luôn gợi ý những món bán chạy nhất chưa có trong giỏ.

- **Hit@K:** tỷ lệ đơn đoán đúng ít nhất một món trong K món gợi ý.
- **Precision@K:** số món đoán đúng chia cho K.
- **Recall@K:** số món đoán đúng chia cho số món bị giấu.
- **F1@K:** trung bình điều hoà của precision và recall, tính theo từng đơn rồi lấy trung bình.

Cấu hình được chọn trên 50.000 đơn của `valid`: ngưỡng support 0,01%, điểm của mỗi món là tổng của confidence × √lift trên các luật khớp. Phần này dùng mọi luật có lift lớn hơn 1, không chỉ các luật đã lọc ở mục 5. Tập `test` không tham gia vào việc chọn cấu hình.

**Bảng 6. Kết quả trên 124.355 đơn của tập `test`**

| K | Cách gợi ý | Hit | Precision | Recall | F1 | Số sản phẩm được gợi ý |
|---|---|---|---|---|---|---|
| 5 | Món bán chạy | 15,35% | 3,38% | 3,61% | 3,09% | 13 |
| 5 | Chỉ luật kết hợp | 18,93% | 4,34% | 4,93% | 4,06% | 1.141 |
| 5 | Luật kết hợp + bổ sung bán chạy | 19,15% | 4,39% | 5,06% | 4,13% | 1.141 |
| 10 | Món bán chạy | 22,93% | 2,76% | 5,64% | 3,34% | 18 |
| 10 | Chỉ luật kết hợp | 27,12% | 3,42% | 7,47% | 4,21% | 1.259 |
| 10 | Luật kết hợp + bổ sung bán chạy | 27,59% | 3,47% | 7,72% | 4,29% | 1.259 |

- Ở K = 5, Recall tăng 1,45 ± 0,07 điểm phần trăm và F1 tăng 1,04 ± 0,04 điểm phần trăm so với món bán chạy (khoảng tin cậy 95%).
- Ở K = 10, Recall tăng 2,07 ± 0,08 điểm phần trăm và F1 tăng 0,95 ± 0,03 điểm phần trăm.
- 94,99% số đơn có ít nhất một luật dùng được.
- Luật gợi ý được 1.259 sản phẩm khác nhau, còn cách bán chạy chỉ xoay quanh 18 sản phẩm.

So theo tỷ lệ, Recall@10 tăng khoảng 37% và F1@10 tăng khoảng 28%. Vậy luật có mang thông tin thật về hành vi mua. Tuy nhiên giá trị tuyệt đối còn thấp, vì phải chọn 10 trong gần 50.000 sản phẩm và chỉ dựa vào giỏ hiện tại, không dùng lịch sử mua của khách. Kết quả này đủ để xác nhận luật có ích, chưa đủ để dùng làm một hệ thống gợi ý hoàn chỉnh.

## 8. Hạn chế

- **Dữ liệu từ ứng dụng, không phải siêu thị thật.** `aisle` là danh mục trên ứng dụng. Khi xếp kệ thật còn phải xét tủ mát, tủ đông và diện tích.
- **Mua cùng nhau không có nghĩa là combo sẽ tăng doanh thu.** Giảm giá cho những cặp khách vốn đã mua chung có thể chỉ làm giảm lợi nhuận. Cần thử nghiệm A/B hoặc thử ở vài cửa hàng trước.
- **Không có giá và lợi nhuận,** nên chưa biết combo nào có lãi nhất.
- **Khách mua nhiều có ảnh hưởng lớn hơn.** Mỗi đơn được tính như nhau, nên khách đặt nhiều đơn góp nhiều hơn vào luật.
- **Ngưỡng support được chọn ở phần gợi ý là mức thấp nhất đã thử** (0,01%), nên có thể chưa phải mức tốt nhất.
- **Kết quả tốc độ gắn với bản cài đặt và dữ liệu này,** như đã nêu ở mục 4.4.

## 9. Kết luận

1. FP-Growth phù hợp với bài toán. Nó nhanh nhất ở mức nhóm hàng khi ngưỡng thấp, gần ngang Apriori ở mức sản phẩm, và đổi lại tốn bộ nhớ hơn.
2. Các luật tìm được đủ rõ để đề xuất 6 khu vực kệ hàng và một danh sách combo cụ thể. Luật có lift cao nhất vẫn phải xem lại bằng tay, vì nhiều luật chỉ là cùng món khác vị.
3. Luật vẫn đúng trên đơn hàng mới: gợi ý theo luật tốt hơn gợi ý món bán chạy ở mọi độ đo.

Hướng phát triển: thêm lịch sử mua của khách vào phần gợi ý, dùng giá và lợi nhuận để chọn combo (High-Utility Itemset Mining), và thử nghiệm combo trong thực tế.

## Tài liệu tham khảo

1. R. Agrawal, R. Srikant. [*Fast Algorithms for Mining Association Rules in Large Databases*](https://vldb.org/conf/1994/P487.PDF). VLDB 1994. (Apriori)
2. J. Han, J. Pei, Y. Yin. [*Mining Frequent Patterns without Candidate Generation*](https://doi.org/10.1145/335191.335372). SIGMOD 2000. (FP-Growth)
3. M. J. Zaki. [*Scalable Algorithms for Association Mining*](https://doi.org/10.1109/69.846291). IEEE TKDE, 2000. (Eclat)
4. M. J. Zaki, K. Gouda. [*Fast Vertical Mining Using Diffsets*](https://doi.org/10.1145/956750.956788). KDD 2003. (dEclat)
5. P.-N. Tan, V. Kumar, J. Srivastava. [*Selecting the Right Interestingness Measure for Association Patterns*](https://doi.org/10.1145/775047.775053). KDD 2002.
