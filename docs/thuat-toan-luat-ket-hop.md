# Khai phá luật kết hợp: các thuật toán và hạn chế về dữ liệu

Tài liệu gồm ba phần:

1. [Tổng quan về khai phá luật kết hợp](#phần-1-tổng-quan)
2. [Các thuật toán](#phần-2-các-thuật-toán): Apriori, Eclat, dEclat, FP-Growth và nhóm tìm tập đóng, tập tối đại
3. [Hạn chế về mặt dữ liệu](#phần-3-hạn-chế-về-mặt-dữ-liệu), gồm các vấn đề gặp phải trên bộ Instacart

---

## Phần 1. Tổng quan

### 1.1. Khái niệm

Khai phá luật kết hợp (Association Rule Mining) tìm các nhóm mục thường xuất hiện cùng nhau trong dữ liệu giao dịch. Với dữ liệu siêu thị, mỗi giao dịch là một đơn hàng và mỗi mục là một sản phẩm.

- **Tập mục (itemset):** một tập sản phẩm bất kỳ. Tập có $k$ sản phẩm gọi là tập $k$-mục.
- **Tập phổ biến (frequent itemset):** tập mục có support không nhỏ hơn ngưỡng `min_support`.
- **Luật kết hợp** $X \rightarrow Y$, với $X \cap Y = \emptyset$: đơn hàng có $X$ thì thường có $Y$.

Luật kết hợp chỉ cho biết các mục *xuất hiện cùng nhau*. Nó không cho biết thứ tự mua, và không chứng minh rằng mua $X$ là nguyên nhân dẫn đến mua $Y$.

### 1.2. Các độ đo

Gọi $N$ là tổng số giao dịch.

| Độ đo | Công thức | Ý nghĩa |
|---|---|---|
| Support | $s(X \cup Y) = \dfrac{\text{số giao dịch chứa cả } X \text{ và } Y}{N}$ | Luật xuất hiện nhiều hay ít |
| Confidence | $\dfrac{s(X \cup Y)}{s(X)}$ | Trong các đơn có $X$, bao nhiêu phần có $Y$ |
| Lift | $\dfrac{\text{confidence}(X \rightarrow Y)}{s(Y)}$ | Lớn hơn 1: đi cùng nhau nhiều hơn mức kỳ vọng nếu độc lập. Bằng 1: độc lập. Nhỏ hơn 1: ít hơn |
| Leverage | $s(X \cup Y) - s(X)\,s(Y)$ | Chênh lệch so với trường hợp độc lập |
| Conviction | $\dfrac{1 - s(Y)}{1 - \text{confidence}(X \rightarrow Y)}$ | Lớn hơn 1: luật sai ít hơn so với trường hợp độc lập |
| Zhang's metric | $\dfrac{s(X \cup Y) - s(X)s(Y)}{\max\{\,s(X \cup Y)(1 - s(X)),\; s(X)(s(Y) - s(X \cup Y))\,\}}$ | Từ −1 đến 1. Dương: liên kết, âm: loại trừ |

Lift và leverage đối xứng: đổi chỗ $X$ và $Y$ thì giá trị không đổi. Confidence, conviction và Zhang's metric không đối xứng.

### 1.3. Bài toán hai bước

1. **Tìm tất cả tập phổ biến.** Đây là bước tốn tài nguyên nhất. Với $n$ sản phẩm có $2^n - 1$ tập mục khác rỗng, nên không thể duyệt hết.
2. **Sinh luật** từ các tập phổ biến, rồi lọc theo confidence, lift và các độ đo khác.

Các thuật toán ở Phần 2 khác nhau ở bước 1. Apriori, Eclat và FP-Growth đều là thuật toán chính xác: cùng dữ liệu và cùng `min_support` thì cho cùng một tập kết quả. Chúng chỉ khác nhau về thời gian chạy và bộ nhớ.

### 1.4. Tính chất nền tảng

> **Tính chất đóng xuống (downward closure):** mọi tập con khác rỗng của một tập phổ biến đều phổ biến.

Suy ra: nếu một tập mục không phổ biến thì mọi tập chứa nó cũng không phổ biến, nên có thể loại ngay. Mọi thuật toán trong tài liệu này đều dùng tính chất đó để cắt tỉa.

### 1.5. Ứng dụng

- **Bán lẻ:** gợi ý vị trí kệ hàng, thiết kế combo, bán chéo.
- **Gợi ý sản phẩm:** đề xuất sản phẩm dựa trên những gì đã có trong giỏ.
- **Y tế:** tìm các triệu chứng, bệnh và thuốc thường xuất hiện cùng nhau.

### 1.6. Ví dụ dùng xuyên suốt

Năm đơn hàng, `min_support` = 40%, tức là ít nhất 2 đơn:

| TID | Sản phẩm |
|---|---|
| 1 | A, B, C |
| 2 | A, B |
| 3 | A, C, D |
| 4 | B, C, D |
| 5 | A, B, C, E |

Kết quả gồm 9 tập phổ biến:

| Tập | A | B | C | D | AB | AC | BC | CD | ABC |
|---|---|---|---|---|---|---|---|---|---|
| Số đơn | 4 | 4 | 4 | 2 | 3 | 3 | 3 | 2 | 2 |

**Vì sao không thể chỉ dùng confidence:**

| Luật | Support | Confidence | Lift | Zhang | Nhận xét |
|---|---|---|---|---|---|
| A → C | 60% | 75% | 0,94 | −0,25 | Confidence cao, nhưng A và C đi cùng nhau *ít hơn* mức kỳ vọng |
| D → C | 40% | 100% | 1,25 | 0,33 | Có liên kết dương |

Luật A → C có confidence 75% chỉ vì C vốn đã có mặt trong 80% số đơn. Lift phát hiện được điều này.

---

## Phần 2. Các thuật toán

### 2.0. Các hướng tiếp cận

| Năm | Thuật toán | Đóng góp chính |
|---|---|---|
| 1994 | Apriori | Cắt tỉa bằng tính chất đóng xuống |
| 1997 | Eclat (bản tạp chí năm 2000) | Lưu dữ liệu theo chiều dọc |
| 1998 | MaxMiner | Chỉ tìm tập tối đại |
| 2000 | FP-Growth | Nén dữ liệu vào cây, không sinh ứng viên |
| 2000 | CLOSET | Tìm tập đóng dựa trên FP-tree |
| 2001 | MAFIA | Tìm tập tối đại bằng bitmap dọc |
| 2002 | CHARM | Tìm tập đóng dựa trên dữ liệu dọc |
| 2003 | dEclat | Thay TID-list bằng diffset |

Đây không phải một chuỗi mà thuật toán sau thay thế thuật toán trước:

- Apriori đặt nền móng, nhưng phải quét dữ liệu nhiều lần và có thể sinh rất nhiều ứng viên.
- **Eclat** và **FP-Growth** là hai hướng song song để khắc phục hai điểm đó.
- Cả ba đều có thể sinh ra quá nhiều tập phổ biến. Vấn đề này dẫn đến nhóm thuật toán tìm **tập đóng** và **tập tối đại**.

---

### 2.1. Apriori

**Đặt vấn đề.** Không thể đếm support cho mọi tổ hợp sản phẩm. Cần loại sớm những tổ hợp chắc chắn không phổ biến.

**Ý tưởng.** Tìm theo từng mức: từ các tập phổ biến có $k-1$ mục, tạo ra ứng viên có $k$ mục. Ứng viên nào chứa một tập con không phổ biến thì loại ngay, không cần đếm.

**Cách hoạt động.**

1. Quét dữ liệu, đếm từng sản phẩm, giữ lại các tập 1-mục phổ biến $L_1$.
2. **Nối (join):** ghép các tập trong $L_{k-1}$ có chung $k-2$ mục đầu để tạo tập ứng viên $C_k$.
3. **Cắt tỉa (prune):** loại ứng viên có tập con $k-1$ mục không nằm trong $L_{k-1}$.
4. Quét lại dữ liệu để đếm support của $C_k$, giữ lại $L_k$.
5. Lặp lại bước 2 đến 4 cho đến khi không còn ứng viên hoặc không còn tập phổ biến mới.

**Chạy trên ví dụ.**

| Mức | Ứng viên | Tập phổ biến |
|---|---|---|
| $k=1$ | A:4, B:4, C:4, D:2, E:1 | A, B, C, D (loại E) |
| $k=2$ | AB:3, AC:3, AD:1, BC:3, BD:1, CD:2 | AB, AC, BC, CD (loại AD, BD) |
| $k=3$ | ABC:2 | ABC |

**Ưu điểm.**

- Dễ hiểu, dễ cài đặt.
- Cắt tỉa tốt khi `min_support` cao và số sản phẩm phổ biến ít.

**Nhược điểm.**

- **Nhiều ứng viên.** Số cặp ứng viên là $\frac{|L_1|(|L_1|-1)}{2}$. Với $10^4$ sản phẩm phổ biến, con số này khoảng $5 \times 10^7$. Yếu tố quyết định là số sản phẩm *phổ biến*, không phải tổng số sản phẩm.
- **Quét dữ liệu nhiều lần.** Mỗi mức cần một lần quét.

**Cách khắc phục.** Giảm số lần quét, hoặc tránh sinh ứng viên.

**Thuật toán khắc phục.** Eclat (mục 2.2) và FP-Growth (mục 2.4).

---

### 2.2. Eclat

**Đặt vấn đề.** Apriori phải quét lại toàn bộ đơn hàng để đếm support ở mỗi mức. Cần một cách tính support không phải quét lại.

**Ý tưởng.** Đổi dữ liệu từ dạng ngang (đơn hàng → sản phẩm) sang dạng dọc (sản phẩm → danh sách mã đơn, gọi là **TID-list**). Khi đó, đếm support chỉ còn là tính phần giao của các TID-list.

**Cách hoạt động.**

1. Quét dữ liệu để tạo TID-list cho từng sản phẩm, bỏ các sản phẩm không phổ biến.
2. Tính tập lớn hơn bằng phép giao: $t(XY) = t(X) \cap t(Y)$.
3. Support là $\dfrac{|t(XY)|}{N}$.
4. Duyệt theo chiều sâu (DFS). Các tập có chung tiền tố tạo thành một *lớp tương đương* và được xử lý độc lập với các lớp khác.

**Chạy trên ví dụ.**

```text
t(A) = {1, 2, 3, 5}     t(B) = {1, 2, 4, 5}
t(C) = {1, 3, 4, 5}     t(D) = {3, 4}

t(AB)  = t(A) ∩ t(B)   = {1, 2, 5}   số đơn = 3
t(AC)  = t(A) ∩ t(C)   = {1, 3, 5}   số đơn = 3
t(ABC) = t(AB) ∩ t(AC) = {1, 5}      số đơn = 2
t(AD)  = t(A) ∩ t(D)   = {3}         số đơn = 1, loại
```

**Ưu điểm.**

- Không cần quét lại dữ liệu gốc sau khi có TID-list.
- Phép giao đơn giản, có thể tăng tốc bằng bit-vector.
- Các lớp tương đương độc lập nên dễ chia để chạy song song.

**Nhược điểm.**

- **TID-list trung gian tốn bộ nhớ và thời gian giao**, nặng nhất khi sản phẩm có support cao (dữ liệu dày).
- Vẫn sinh ứng viên, và do duyệt theo chiều sâu nên không cắt tỉa được đầy đủ như Apriori.

Tổng độ dài các TID-list ban đầu bằng đúng tổng số lượt xuất hiện của sản phẩm. Vì vậy, bản thân việc đổi sang dạng dọc không làm dữ liệu phình ra. Chi phí nằm ở các danh sách trung gian.

**Cách khắc phục.** Lưu phần *khác nhau* thay vì lưu toàn bộ danh sách.

**Thuật toán khắc phục.** dEclat (mục 2.3).

---

### 2.3. dEclat

**Đặt vấn đề.** Với dữ liệu dày, TID-list của một tập và của tập cha gần giống nhau, nên lưu cả hai là lãng phí.

**Ý tưởng.** Chỉ lưu **diffset**: những đơn hàng có ở tiền tố nhưng mất đi khi thêm một mục.

**Cách hoạt động.** Với tiền tố $P$ và hai mục $X$, $Y$:

- $d(PX) = t(P) \setminus t(X)$
- $d(PXY) = d(PY) \setminus d(PX)$
- $\text{count}(PXY) = \text{count}(PX) - |d(PXY)|$

**Chạy trên ví dụ,** với tiền tố A:

```text
d(AB)  = t(A) \ t(B)   = {3}    số đơn AB  = 4 − 1 = 3
d(AC)  = t(A) \ t(C)   = {2}    số đơn AC  = 4 − 1 = 3
d(ABC) = d(AC) \ d(AB) = {2}    số đơn ABC = 3 − 1 = 2
```

Kết quả trùng với Eclat, nhưng mỗi danh sách chỉ có 1 phần tử thay vì 2 hoặc 3.

**Ưu điểm.** Giảm mạnh bộ nhớ và thời gian giao trên dữ liệu dày.

**Nhược điểm.** Với dữ liệu thưa, diffset có thể *dài hơn* TID-list, vì phần lớn đơn hàng bị mất khi thêm một mục. Khi đó nên dùng TID-list ở các mức đầu rồi mới chuyển sang diffset.

---

### 2.4. FP-Growth

**Đặt vấn đề.** Khắc phục cùng lúc hai điểm yếu của Apriori: quét dữ liệu nhiều lần và sinh nhiều ứng viên.

**Ý tưởng.** Nén dữ liệu vào một cây tiền tố gọi là **FP-tree**, rồi khai phá trực tiếp trên cây theo kiểu chia để trị.

**Cách hoạt động.**

1. **Quét lần 1:** đếm từng sản phẩm, bỏ sản phẩm không phổ biến, sắp các sản phẩm còn lại theo support giảm dần.
2. **Quét lần 2:** với mỗi đơn, giữ lại sản phẩm phổ biến theo thứ tự trên rồi chèn vào cây. Các đơn có phần đầu giống nhau dùng chung nhánh, mỗi nút lưu một số đếm. **Header table** nối các nút của cùng một sản phẩm.
3. **Khai phá:** xét từng sản phẩm, bắt đầu từ sản phẩm ít phổ biến nhất:
   - lấy các đường đi từ gốc đến sản phẩm đó, gọi là **conditional pattern base**;
   - dựng **conditional FP-tree** từ các đường đi này;
   - đệ quy trên cây mới cho đến khi cây rỗng hoặc chỉ còn một nhánh.

**Chạy trên ví dụ.** Thứ tự sản phẩm là A, B, C, D (A, B, C bằng nhau nên xếp theo bảng chữ cái). E bị loại.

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

Cây có 8 nút, trong khi dữ liệu có 14 lượt xuất hiện của sản phẩm phổ biến. Tỷ lệ nén là 8/14 ≈ 57%.

| Xét | Conditional pattern base | Mục phổ biến trong đó | Tập tìm được |
|---|---|---|---|
| D | {A, C}:1, {B, C}:1 | C:2 | CD:2 |
| C | {A, B}:2, {A}:1, {B}:1 | A:3, B:3 | AC:3, BC:3, ABC:2 |
| B | {A}:3 | A:3 | AB:3 |

**Ưu điểm.**

- Chỉ quét dữ liệu 2 lần.
- Không sinh ứng viên như Apriori.
- Nén tốt khi nhiều đơn hàng có phần chung.

**Nhược điểm.**

- **Nén kém khi các đơn ít phần chung** (dữ liệu thưa). Số nút không bao giờ vượt tổng số lượt xuất hiện của sản phẩm phổ biến, nhưng mỗi nút phải lưu thêm con trỏ. Vì vậy, dung lượng RAM vẫn có thể lớn hơn dữ liệu gốc.
- **Phải dựng nhiều conditional FP-tree** trong quá trình đệ quy.
- Cây chính phải nằm vừa trong bộ nhớ.

Sản phẩm không phổ biến bị loại trước khi dựng cây, nên hàng chục nghìn sản phẩm hiếm không làm cây phình ra.

**Cách khắc phục.** Tăng `min_support`, hoặc chia dữ liệu để xử lý song song.

**Thuật toán khắc phục.** PFP (2008) chia công việc thành các phần độc lập. Spark MLlib dùng thuật toán này.

---

### 2.5. Tập đóng và tập tối đại

**Đặt vấn đề.** Nếu một tập có 30 mục phổ biến, thì cả $2^{30} - 1$ tập con khác rỗng của nó (hơn 1 tỷ) cũng phổ biến. Thuật toán nào liệt kê đầy đủ cũng gặp khó, dù nhanh đến đâu. Đây là vấn đề về *kích thước kết quả*, không phải của riêng thuật toán nào.

**Ý tưởng.** Chỉ giữ các tập đại diện.

| Loại | Định nghĩa | Thông tin giữ lại |
|---|---|---|
| **Tập đóng (closed)** | Không có tập cha nào có cùng support | Khôi phục được mọi tập phổ biến và support của chúng |
| **Tập tối đại (maximal)** | Không có tập cha nào phổ biến | Khôi phục được mọi tập phổ biến, nhưng mất support của các tập con |

**Trên ví dụ:**

- 9 tập phổ biến.
- 8 tập đóng: chỉ loại D, vì CD có cùng số đơn là 2.
- 2 tập tối đại: ABC và CD.

#### CLOSET (dựa trên FP-Growth)

- **Cách hoạt động:** khai phá trên conditional FP-tree. Mục nào xuất hiện trong *mọi* đơn của phần dữ liệu đang xét thì được ghép thẳng vào tiền tố. Tập nào là con của một tập đóng đã tìm được và có cùng support thì bị bỏ qua.
- **Hạn chế:** kế thừa nhược điểm nén kém trên dữ liệu thưa của FP-tree.

#### CHARM (dựa trên dữ liệu dọc)

- **Cách hoạt động:** duyệt đồng thời tập mục và TID-list. Khi hai tập có TID-list bằng nhau hoặc chứa nhau, thuật toán gộp hoặc bỏ nhánh. Bảng băm được dùng để kiểm tra nhanh một tập có đóng hay không. CHARM dùng diffset để giảm bộ nhớ.
- **Hạn chế:** vẫn sinh ứng viên, dù cắt tỉa mạnh, và phải kiểm tra tính đóng.

#### MaxMiner

- **Cách hoạt động:** duyệt theo chiều rộng và *nhìn trước*: ghép nhóm hiện tại với tất cả mục còn có thể thêm. Nếu tập lớn này phổ biến thì bỏ qua mọi tập con của nó.
- **Hạn chế:** vẫn phải quét dữ liệu nhiều lần.

#### MAFIA

- **Cách hoạt động:** duyệt theo chiều sâu trên bitmap dọc, kết hợp nhiều cách cắt tỉa để tìm nhanh các tập tối đại dài.
- **Hạn chế:** chủ yếu có lợi khi tập phổ biến rất dài.

**Ưu điểm chung.** Kết quả gọn hơn, đặc biệt trên dữ liệu dày.

**Nhược điểm chung.**

- Với dữ liệu thưa, số tập đóng có thể gần bằng tổng số tập phổ biến, nên lợi ích nhỏ.
- Tập tối đại không đủ để tính confidence hay lift. Muốn sinh luật phải đếm lại support.

---

### 2.6. Bảng so sánh

| Tiêu chí | Apriori | Eclat / dEclat | FP-Growth | CLOSET / CHARM | MaxMiner / MAFIA |
|---|---|---|---|---|---|
| Lưu dữ liệu | Ngang | Dọc (TID-list / diffset) | Cây FP-tree | Cây / Dọc | Ngang / Bitmap dọc |
| Cách duyệt | Chiều rộng | Chiều sâu | Chia để trị, chiều sâu | Chiều sâu | Chiều rộng / Chiều sâu |
| Quét dữ liệu gốc | Mỗi mức một lần | Chỉ khi tạo TID-list | 2 lần | Chỉ khi dựng cây hoặc TID-list | Nhiều lần / Chỉ khi tạo bitmap |
| Sinh ứng viên | Có | Có, đếm bằng phép giao | Không | Không / Có | Có |
| Kết quả | Mọi tập phổ biến | Mọi tập phổ biến | Mọi tập phổ biến | Tập đóng | Tập tối đại |
| Chi phí chính | Số ứng viên, số lần quét | Danh sách trung gian | Dựng cây khi nén kém | Kiểm tra tính đóng | Kiểm tra tính tối đại |

Bảng này mô tả cơ chế, không phải kết quả đo. Thuật toán nào nhanh hơn trên Instacart phải do benchmark trả lời, vì tốc độ còn phụ thuộc vào mật độ dữ liệu, `min_support` và chất lượng cài đặt.

---

## Phần 3. Hạn chế về mặt dữ liệu

### 3.1. Yêu cầu của thuật toán đối với dữ liệu

1. **Dữ liệu có hoặc không:** thuật toán chỉ xét một mục có mặt trong đơn hay không. Số lượng mua, giá và lợi nhuận bị bỏ qua.
2. **Mỗi đơn là một tập hợp:** một mục chỉ được tính một lần trong mỗi đơn.
3. **Mã sản phẩm nhất quán:** một sản phẩm chỉ có một mã.
4. **Đúng cấu trúc:** dạng ngang cho Apriori và FP-Growth, dạng dọc cho Eclat và CHARM. Thư viện như `pyfim` nhận dạng ngang và tự chuyển đổi.

### 3.2. Đặc điểm dữ liệu ảnh hưởng đến từng thuật toán

| Đặc điểm dữ liệu | Apriori | Eclat | FP-Growth |
|---|---|---|---|
| Nhiều sản phẩm *phổ biến* | **Nặng:** số cặp ứng viên tăng theo bình phương | Nhiều phép giao hơn | Nhiều conditional FP-tree hơn |
| Dữ liệu thưa, ít phần chung | Thường ít tập dài, nên dừng sớm | TID-list ngắn, giao nhanh | **Bất lợi:** cây nén kém |
| Dữ liệu dày, support cao | **Nặng:** nhiều mức, nhiều ứng viên | **Nặng:** danh sách trung gian dài, nên dùng diffset | Cây nén tốt, nhưng kết quả vẫn có thể rất nhiều |
| Rất nhiều đơn hàng | Mỗi lần quét lâu hơn | TID-list dài hơn | Cây lớn hơn nếu ít phần chung |
| Đơn hàng rất dài | Mỗi đơn chứa nhiều ứng viên | Nhiều danh sách phải giao | Nhánh cây dài |

Đây là các giả thuyết rút ra từ cơ chế của thuật toán. Chúng cần được kiểm tra bằng thí nghiệm.

### 3.3. Hạn chế gặp phải trên bộ Instacart

#### a. Đã xử lý trong bước tiền xử lý

| Hạn chế | Hậu quả nếu bỏ qua | Cách xử lý trong dự án |
|---|---|---|
| Nhiều sản phẩm trong một đơn thuộc cùng một aisle | Support mức aisle bị đếm trùng, có thể vượt 100% | Mỗi aisle chỉ tính một lần trong mỗi đơn (hình 02, 03) |
| Aisle `missing` và `other` không có ý nghĩa | Sinh ra gợi ý kệ hàng vô nghĩa | Loại ở mức aisle, giữ ở mức sản phẩm vì sản phẩm vẫn có tên thật |
| Khoảng 50.000 sản phẩm, rất thưa | Ít cặp sản phẩm đạt `min_support` | Khai phá ở cả hai mức: sản phẩm (combo) và aisle (kệ hàng) |
| Bảng one-hot quá lớn | 100.000 đơn × 50.000 sản phẩm tốn khoảng 5 GB, dù mỗi ô chỉ 1 byte | Lưu mỗi đơn thành danh sách mã số nguyên |
| Đơn chỉ có 1 sản phẩm | Không tạo được luật và không chia được để đánh giá | Giữ khi học luật để support không bị lệch. Loại ở tập `valid` và `test` |
| Nguy cơ rò rỉ dữ liệu khi chọn ngưỡng | Kết quả đánh giá tốt giả tạo | Tách `mine`, `valid`, `test` theo thời gian của từng khách |

Hai lưu ý:

- **Không nên xóa đơn 1 sản phẩm khi học luật.** Xóa đi thì $N$ giảm, làm support của mọi tập nhiều mục tăng lên và làm lệch lift.
- **Gộp sản phẩm lên aisle không phải là sửa thuật toán.** Nó đổi câu hỏi: từ luật giữa các sản phẩm sang luật giữa các aisle.

#### b. Phải xử lý khi khai phá và lọc luật

| Hạn chế | Hậu quả | Hướng xử lý |
|---|---|---|
| Sản phẩm rất phổ biến như chuối | Nhiều luật `X → chuối` có confidence cao dù không có liên kết thật | Giữ sản phẩm, lọc luật bằng lift và Zhang's metric |
| Phân phối đuôi dài (hình 05) | `min_support` cao thì mất hàng hiếm, thấp thì quá nhiều kết quả | Thử nhiều ngưỡng. Có thể mở rộng sang nhiều ngưỡng support (Liu và cộng sự, 1999) |
| Đơn lớn chứa nhiều thứ hơn | Phi và lift có thể dương hoặc lớn hơn 1 dù hai mục không liên quan riêng | So các cặp với nhau, không chỉ so với mốc độc lập |
| Rất nhiều đơn hàng | Gần như mọi luật đều có ý nghĩa thống kê | Ưu tiên độ mạnh của luật. Nếu kiểm định thì phải hiệu chỉnh đa giả thuyết |
| Sản phẩm gần giống nhau có mã khác nhau | Support bị chia nhỏ | Ghi nhận là hạn chế, vì gộp thủ công dễ gây sai lệch |

#### c. Không xử lý được, phải nêu trong báo cáo

- **Không có giá, số lượng và lợi nhuận.** Không thể kết luận combo nào có lãi nhất. Hướng mở rộng là High-Utility Itemset Mining, nhưng cần bộ dữ liệu khác.
- **Instacart là dịch vụ mua hàng trực tuyến.** Aisle ở đây là danh mục hàng, không phải vị trí khách đã đi qua. Gợi ý sắp xếp kệ là suy rộng và cần kiểm chứng tại cửa hàng thật.
- **Các đơn hàng không độc lập.** Một khách có nhiều đơn, nên khách mua thường xuyên ảnh hưởng nhiều hơn đến luật.
- **Tập `test` gồm khách đã có trong tập học.** Kết quả chỉ cho biết luật có đúng với đơn *tương lai của khách cũ*, chưa phải với khách mới.
- **Dữ liệu cũ, công bố năm 2017.** Thói quen mua hàng có thể đã thay đổi.
- **Luật không phải quan hệ nhân quả.** Muốn biết combo hay cách xếp kệ có tăng doanh số không thì phải thử nghiệm thực tế, ví dụ A/B test.

### 3.4. Những điểm thường bị nhầm là nhược điểm của thuật toán

| Hiện tượng | Nguyên nhân thật |
|---|---|
| Support vượt 100% | Dữ liệu trùng và cách đếm. Nhiều thư viện, như `pyfim`, tự bỏ mục trùng trong một đơn |
| Tràn RAM khi tạo bảng one-hot | Cách lưu dữ liệu, xảy ra trước khi thuật toán chạy |
| Luật bị "ô nhiễm" bởi mặt hàng phổ biến | Hạn chế của confidence. Cả ba thuật toán đều cho cùng luật |
| Không dùng được giá hoặc số lượng | Giới hạn của bài toán luật kết hợp cổ điển |
| Quá nhiều tập phổ biến | Bản chất của dữ liệu và ngưỡng đã chọn |

---

## Tài liệu tham khảo

1. R. Agrawal, T. Imieliński, A. Swami. [*Mining Association Rules between Sets of Items in Large Databases*](https://doi.org/10.1145/170035.170072). SIGMOD 1993, tr. 207–216.
2. R. Agrawal, R. Srikant. [*Fast Algorithms for Mining Association Rules in Large Databases*](https://vldb.org/conf/1994/P487.PDF). VLDB 1994, tr. 487–499. (Apriori)
3. M. J. Zaki, S. Parthasarathy, M. Ogihara, W. Li. [*New Algorithms for Fast Discovery of Association Rules*](https://aaai.org/papers/kdd97-060-new-algorithms-for-fast-discovery-of-association-rules/). KDD 1997, tr. 283–286. (Eclat)
4. M. J. Zaki. [*Scalable Algorithms for Association Mining*](https://doi.org/10.1109/69.846291). IEEE TKDE, 2000, tr. 372–390. (Eclat, bản tạp chí)
5. J. Han, J. Pei, Y. Yin. [*Mining Frequent Patterns without Candidate Generation*](https://doi.org/10.1145/335191.335372). SIGMOD 2000, tr. 1–12. (FP-Growth)
6. M. J. Zaki, K. Gouda. [*Fast Vertical Mining Using Diffsets*](https://doi.org/10.1145/956750.956788). KDD 2003, tr. 326–335. (dEclat)
7. R. J. Bayardo Jr. [*Efficiently Mining Long Patterns from Databases*](https://doi.org/10.1145/276304.276313). SIGMOD 1998, tr. 85–93. (MaxMiner)
8. N. Pasquier, Y. Bastide, R. Taouil, L. Lakhal. [*Discovering Frequent Closed Itemsets for Association Rules*](https://doi.org/10.1007/3-540-49257-7_25). ICDT 1999, tr. 398–416. (Khái niệm tập đóng)
9. J. Pei, J. Han, R. Mao. [*CLOSET: An Efficient Algorithm for Mining Frequent Closed Itemsets*](https://www.cs.rhodes.edu/welshc/COMP465_S15/Papers/closet-pei.pdf). ACM SIGMOD Workshop on Research Issues in Data Mining and Knowledge Discovery, 2000, tr. 21–30.
10. D. Burdick, M. Calimlim, J. Gehrke. [*MAFIA: A Maximal Frequent Itemset Algorithm for Transactional Databases*](https://doi.org/10.1109/icde.2001.914857). ICDE 2001, tr. 443–452.
11. M. J. Zaki, C.-J. Hsiao. [*CHARM: An Efficient Algorithm for Closed Itemset Mining*](https://doi.org/10.1137/1.9781611972726.27). SDM 2002, tr. 457–473.
12. H. Li, Y. Wang, D. Zhang, M. Zhang, E. Y. Chang. [*PFP: Parallel FP-Growth for Query Recommendation*](https://doi.org/10.1145/1454008.1454027). RecSys 2008, tr. 107–114.
13. S. Brin, R. Motwani, J. D. Ullman, S. Tsur. [*Dynamic Itemset Counting and Implication Rules for Market Basket Data*](https://doi.org/10.1145/253260.253325). SIGMOD 1997, tr. 255–264. (Conviction)
14. P.-N. Tan, V. Kumar, J. Srivastava. [*Selecting the Right Interestingness Measure for Association Patterns*](https://doi.org/10.1145/775047.775053). KDD 2002, tr. 32–41.
15. B. Liu, W. Hsu, Y. Ma. [*Mining Association Rules with Multiple Minimum Supports*](https://doi.org/10.1145/312129.312274). KDD 1999, tr. 337–341.
16. Z. Zheng, R. Kohavi, L. Mason. [*Real World Performance of Association Rule Algorithms*](https://doi.org/10.1145/502512.502572). KDD 2001, tr. 401–406.
