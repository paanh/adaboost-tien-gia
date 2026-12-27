# Thử nghiệm AdaBoost: phân loại tiền thật và tiền giả

## 1. Bài toán và công việc đã làm

Cho 4 số đo lấy từ ảnh chụp một tờ tiền, hãy đoán tờ đó là thật hay giả.

Công việc đã làm:

- Cài decision stump và hai bản AdaBoost bằng numpy: bản đơn giản trong bài giảng [1] và bản đầy đủ của Freund & Schapire [3].
- Kiểm tra code bằng ví dụ 8 điểm ở slide 25 và bằng scikit-learn.
- Chạy ba thí nghiệm: so sánh mô hình, thay đổi số vòng T, và cố ý làm sai một phần nhãn huấn luyện.

Trang minh hoạ tương tác: https://paanh.github.io/adaboost-tien-gia/. Dữ liệu chỉ có số, không kèm ảnh, nên hình tờ tiền trên trang là hình vẽ để giải thích. Hình vẽ không dùng để huấn luyện hay đánh giá.

Trong báo cáo này, "slide 24" là trang 24 của file `99MultiplicativeWeights.pdf` [1].

## 2. Dữ liệu

**Lớp nào là tiền giả?** UCI không ghi rõ. Bài này theo cách hiểu phổ biến trong các bài báo dùng lại bộ dữ liệu: lớp 0 là thật, lớp 1 là giả [5, 6]. Khi đảo hai nhãn, số lỗi gần như không đổi: bản slide từ 4,0 thành 5,4 và bản đầy đủ giữ nguyên 4,4 trên 1348 mẫu (`results/label_swap.csv`).

| Mục | Nội dung |
|---|---|
| Tên | Banknote Authentication, Volker Lohweg, 2012 [4] |
| Nguồn | UCI Machine Learning Repository, giấy phép CC BY 4.0 |
| File | `data/banknote_authentication.csv` |
| Ban đầu | 1372 mẫu: 762 thật, 610 giả |
| Sau khi bỏ 24 dòng trùng | 1348 mẫu: 738 thật, 610 giả |

Bốn đặc trưng được rút từ ảnh bằng phép biến đổi wavelet, có sẵn trong bộ dữ liệu:

| Đặc trưng | Thấp nhất | Cao nhất | Trung bình, thật | Trung bình, giả |
|---|---|---|---|---|
| variance | −7,04 | 6,82 | 2,36 | −1,87 |
| skewness | −13,77 | 12,95 | 4,31 | −0,99 |
| curtosis | −5,29 | 17,93 | 0,81 | 2,15 |
| entropy | −8,55 | 2,45 | −1,10 | −1,25 |

## 3. Các bước, file liên quan và lý do chọn công cụ

Tên các bước trùng với tên các tab trên [trang minh hoạ](https://paanh.github.io/adaboost-tien-gia/).

| Bước | Chức năng | File | Công cụ |
|---|---|---|---|
| 1. Data | Đọc dữ liệu, bỏ dòng trùng | `data/banknote_authentication.csv`, `src/data.py` | pandas |
| 2. Split | Tách mẫu chấm khỏi mẫu học | `src/experiments.py` (`folds`) | Stratified 10-fold, lặp 5 lần |
| 3. Stump | Tạo một luật đơn giản: một đặc trưng, một ngưỡng | `src/adaboost.py` (`Stump`, `train_stump`) | numpy |
| 4. Boost | Kết hợp nhiều stump thành một bộ phân loại | `src/adaboost.py` (`AdaBoost`) | numpy |
| 5. Check | Kiểm tra code đúng | `tests/test_adaboost.py` | pytest, scikit-learn |
| 6. Results | Đếm số mẫu sai và so sánh | `src/experiments.py`, `results/` | scikit-learn, matplotlib |

Lý do chọn:

1. **Data:** pandas tìm dòng trùng dễ dàng. Nếu một dòng nằm ở cả train và test thì bài kiểm tra quá dễ.
2. **Split:** với 10-fold, mỗi mẫu được chấm đúng một lần trong mỗi lần lặp. Chia stratified giữ tỉ lệ hai lớp gần như nhau ở mọi phần.
3. **Stump:** là bộ phân loại yếu dùng trong bài giảng (slide 23), đủ đơn giản để thử mọi ngưỡng.
4. **Boost:** viết bằng numpy để đối chiếu được từng bước với slide 24. Chỉ gọi scikit-learn thì không thấy trọng số thay đổi ra sao.
5. **Check:** slide 25 có đáp án tính tay được, scikit-learn là một bản cài độc lập để so.
6. **Results:** một stump cho thấy kết quả khi chưa có AdaBoost, các mô hình khác làm mốc so sánh, nhãn sai cho thấy khác biệt giữa hai bản.

## 4. So sánh cài đặt với bài giảng

| Bước | Slide 24 | Bản slide | Bản đầy đủ |
|---|---|---|---|
| Khởi tạo | Mọi trọng số bằng 1/n | Giống | Giống |
| Học stump | Tối đa accuracy trên dữ liệu có trọng số (slide 23) | Tối thiểu lỗi có trọng số ε, tức cùng một quy tắc | Như bản slide |
| Đổi trọng số | Nhân đôi trọng số điểm sai | Giống | α = ½ ln((1−ε)/ε); điểm sai nhân e^α, điểm đúng nhân e^(−α) |
| Chuẩn hóa | Chia cho tổng trọng số | Giống | Giống |
| Dự đoán | Lấy đa số | Giống; hòa phiếu thì chọn 0 như slide 12 | Lấy đa số có trọng số α |
| Dừng | Sau T vòng | T = 100, dừng sớm nếu ε ≥ 0,5 | Như bản slide |

**Bản đầy đủ.** Ghi chú ở slide 24 nói bản đầy đủ nhân với một hệ số phụ thuộc lỗi và ưu tiên stump tốt hơn, nhưng không nêu công thức. Công thức ở đây lấy từ [3].

**Khi nào hai bản đổi trọng số giống nhau?** Ở bản đầy đủ, trọng số điểm sai tăng gấp (1−ε)/ε lần so với điểm đúng. Tỉ số này bằng 2 đúng khi ε = 1/3. Khi ε < 1/3 bản đầy đủ phạt mạnh hơn, khi ε > 1/3 thì phạt nhẹ hơn.

**Liên hệ với multiplicative weights.** Slide 24 coi mỗi điểm dữ liệu là một chuyên gia. Ở bài toán chuyên gia, trọng số của người đoán sai bị chia đôi (slide 12, và [2]). Ở AdaBoost, trọng số của điểm bị phân loại sai được nhân đôi. Sau khi chuẩn hóa, nhân đôi điểm sai cho kết quả giống hệt chia đôi điểm đúng.

**Kiểm tra với slide 25.** Hai vòng đầu ra đúng stump x = 1,5 và x = 4,5, trọng số khớp với slide. Ở vòng 3 có nhiều stump cùng lỗi nhỏ nhất, stump y = 3,5 của slide là một trong số đó. Ba stump của slide bỏ phiếu đúng 7/8 điểm, còn một stump tốt nhất đúng 6/8.

**Kiểm tra với scikit-learn.** Khi `AdaBoostClassifier` dùng cùng loại stump, mọi dự đoán sau 50 vòng khớp với bản đầy đủ. α của scikit-learn gấp đúng 2 lần, nhưng mọi phiếu cùng gấp đôi nên kết quả không đổi.

## 5. Kết quả thí nghiệm

### 5.1. So sánh mô hình

T = 100, chọn trước khi chạy. Mỗi số là trung bình của 5 lần 10-fold trên 1348 mẫu.

| Mô hình | Số mẫu sai | Accuracy | Tiền giả tìm được | Tiền thật bị báo giả |
|---|---|---|---|---|
| Một stump | 194,4 | 85,58% | 86,85% | 15,47% |
| AdaBoost bản slide | 4,0 | 99,70% | 99,80% | 0,38% |
| AdaBoost bản đầy đủ | 4,4 | 99,67% | 99,84% | 0,46% |
| AdaBoost của scikit-learn | 3,4 | 99,75% | 99,80% | 0,30% |
| Random forest | 6,8 | 99,50% | 99,87% | 0,81% |
| Logistic regression | 10,4 | 99,23% | 99,84% | 1,27% |

AdaBoost giảm số mẫu sai từ 194,4 xuống khoảng 4. Ba bản AdaBoost chỉ lệch nhau khoảng 1 mẫu, quá ít để kết luận bản nào tốt hơn khi nhãn sạch.

### 5.2. Số vòng T

![Lỗi train và test theo số vòng](../results/rounds.png)

| T | Bản slide, lỗi test | Bản đầy đủ, lỗi test |
|---|---|---|
| 1 | 14,42% | 14,42% |
| 10 | 6,86% | 3,89% |
| 50 | 0,46% | 0,52% |
| 100 | 0,30% | 0,33% |
| 200 | 0,34% | 0,31% |

Lỗi giảm nhanh trong 50 vòng đầu rồi gần như đứng yên. Bản đầy đủ giảm nhanh hơn ở những vòng đầu. Sau 100 vòng lỗi train bằng 0 mà lỗi test không tăng rõ rệt.

### 5.3. Nhãn huấn luyện bị sai

Một phần nhãn train được đảo ngẫu nhiên, nhãn test giữ nguyên.

![Số mẫu sai khi đảo nhãn](../results/label_noise.png)

| Nhãn bị đảo | Bản slide, số mẫu sai | Bản đầy đủ, số mẫu sai |
|---|---|---|
| 0% | 4,0 ± 0,7 | 4,4 ± 0,5 |
| 10% | 77,0 ± 11,4 | 19,8 ± 3,5 |
| 20% | 168,2 ± 14,4 | 31,0 ± 3,7 |

Đây là khác biệt lớn nhất giữa hai bản. Một cách giải thích, chưa được kiểm chứng riêng: khi ε > 1/3, bản slide vẫn nhân đôi nên dồn quá nhiều trọng số vào các mẫu có nhãn sai. Bản slide cũng cho stump yếu và stump mạnh cùng một phiếu.

### 5.4. Đặc trưng được dùng nhiều

![Tỉ trọng α theo đặc trưng](../results/feature_share.png)

variance chiếm 35% tổng α, skewness 33%, curtosis 29%, entropy chỉ 3%.

## 6. Hạn chế

- Bộ dữ liệu nhỏ và dễ: logistic regression cũng đạt 99,23%.
- UCI gọi các mẫu là "banknote-like specimens" và không nêu loại tiền, nên kết quả không chứng minh phương pháp dùng được cho tiền đang lưu hành.
- 45% mẫu là giả, trong khi ngoài thực tế tiền giả hiếm hơn nhiều. Ví dụ, một mô hình bắt được 99% tiền giả và báo nhầm 1% tiền thật: nếu cứ 1000 tờ mới có 1 tờ giả thì chỉ khoảng 9% số tờ bị báo giả là giả thật.

## 7. Kết luận

Bản AdaBoost đơn giản trong bài giảng đủ để biến các stump sai khoảng 14% thành bộ phân loại sai khoảng 0,3% trên bộ dữ liệu này. Khi nhãn sạch, nó ngang bản đầy đủ. Khi nhãn có lỗi, bản đầy đủ tốt hơn rõ rệt.

## 8. Tài liệu tham khảo và nguồn gốc

1. Pedro Paredes, *Multiplicative Weights*, slide bài giảng, 2026. File `99MultiplicativeWeights.pdf`, dùng slide 12, 23, 24, 25.
2. *Lecture #18: Prediction from Expert Advice*, 15-451/651 Design & Analysis of Algorithms, 10/11/2022. File `lec18-experts.pdf`.
3. Y. Freund, R. E. Schapire, *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*, Journal of Computer and System Sciences 55(1), 1997.
4. **Dữ liệu:** V. Lohweg, *Banknote Authentication*, UCI Machine Learning Repository, 2012, https://doi.org/10.24432/C55P57 (CC BY 4.0). File CSV lấy từ bản sao tại https://github.com/jbrownlee/Datasets.
5. *Hyperparameter-Free Neurochaos Learning Algorithm for Classification*, bảng 9, arXiv:2508.01478 (ý nghĩa nhãn 0 và 1).
6. *Disentangling Quantum and Classical Contributions in Hybrid Quantum Machine Learning Architectures*, mục 5.1.1, arXiv:2311.05559 (số mẫu thật và giả).
7. **Nguồn gốc code:** viết với sự hỗ trợ của Claude Code, dựa trên thuật toán trong slide [1] và bài báo [3]. Kiểm tra bằng ví dụ ở slide 25 và đối chiếu với scikit-learn.
8. **Thư viện:** numpy, pandas, scikit-learn, matplotlib, pytest.
