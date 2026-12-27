# Phân loại tiền thật và tiền giả bằng AdaBoost

Cài AdaBoost với decision stump bằng numpy, gồm hai bản:

- `slide`: bản đơn giản trong bài giảng (nhân đôi trọng số điểm sai, mỗi stump một phiếu)
- `full`: AdaBoost đầy đủ (Freund & Schapire, 1997)

scikit-learn dùng để đối chiếu, chia dữ liệu và chạy các mô hình so sánh.

- Báo cáo: [report/bao_cao.md](report/bao_cao.md)
- Trang minh hoạ tương tác: https://paanh.github.io/adaboost-tien-gia/

## Cách chạy

Cần Python 3.10 trở lên. Dữ liệu có sẵn trong `data/`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                 # 5 test, gồm ví dụ 8 điểm ở slide 25
python src/experiments.py        # chạy lại mọi thí nghiệm, khoảng 1 phút
```

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `src/adaboost.py` | Decision stump và AdaBoost |
| `src/data.py` | Đọc dữ liệu, bỏ dòng trùng |
| `src/experiments.py` | Các thí nghiệm, bảng và hình |
| `tests/test_adaboost.py` | Đối chiếu với slide và scikit-learn |
| `results/` | Kết quả đã chạy |
| `report/bao_cao.md` | Báo cáo |
| `docs/index.html` | Trang minh hoạ tương tác |

## Kết quả

Stratified 10-fold, lặp 5 lần, 1348 mẫu. Mỗi lần lặp, mỗi mẫu được chấm đúng một lần.

| Mô hình | Số mẫu sai | Accuracy |
|---|---|---|
| Một stump | 194,4 | 85,58% |
| AdaBoost bản slide | 4,0 | 99,70% |
| AdaBoost bản đầy đủ | 4,4 | 99,67% |
| AdaBoost của scikit-learn | 3,4 | 99,75% |
| Random forest | 6,8 | 99,50% |
| Logistic regression | 10,4 | 99,23% |

## Nguồn

- **Dữ liệu:** V. Lohweg, *Banknote Authentication*, UCI Machine Learning Repository, 2012, https://doi.org/10.24432/C55P57, giấy phép CC BY 4.0. File CSV lấy từ bản sao tại https://github.com/jbrownlee/Datasets. UCI không ghi rõ lớp nào là giả; ở đây lấy lớp 1 là giả, theo arXiv:2508.01478 (bảng 9) và arXiv:2311.05559.
- **Thuật toán:** slide bài giảng *Multiplicative Weights* (trang 23–25); Y. Freund, R. E. Schapire, *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*, 1997.
- **Nguồn gốc code:** viết với sự hỗ trợ của Claude Code, dựa trên thuật toán trong slide và bài báo ở trên. Kiểm tra bằng ví dụ ở slide 25 và đối chiếu với scikit-learn.
- **Thư viện:** numpy, pandas, scikit-learn, matplotlib, pytest.
