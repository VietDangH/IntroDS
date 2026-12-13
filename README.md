# draft2cite

Pipeline F4 tìm bài để gợi ý trích dẫn từ tiêu đề và tóm tắt của bản nháp, sau đó xuất đặc trưng cho mô hình xếp hạng.

- Mã pipeline và mã làm sạch văn bản nằm trong `f4/` và `s2_data/clean_for_embedding.py`.
- `tests/` chứa bộ kiểm thử, còn `examples/` có bản nháp mẫu.
- `citation_predict_EXPERIMENT.ipynb` là notebook thử nghiệm xếp hạng.
- Báo cáo nằm tại [Untitled project (1).pdf](<output/pdf/Untitled project (1).pdf>).

## Chạy trên PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-f4.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Để thử gợi ý cho bản nháp mẫu bằng corpus và chỉ mục ở project gốc:

```powershell
.\.venv\Scripts\python.exe -m f4 candidates --draft examples/draft.json `
  --prepared ../DS/draft2cite/artifacts/f4/prepared --index ../DS/draft2cite/artifacts/f4/index
```

## Dataset F4

Tải [dataset F4 trên Google Drive](https://drive.google.com/drive/folders/16f-FRGc8Qe_lhtGhLJnLC6O16pmBZ2Ty) (11 file, khoảng 13,1 GB). Giải nén nếu tải dạng ZIP, rồi đặt các file trực tiếp trong `artifacts/f4/dataset_dense/` tính từ thư mục gốc của repo. Git bỏ qua thư mục này theo `.gitignore`.

- `train_pairs.csv`, `val_pairs.csv` và `test_pairs.csv` chứa đặc trưng và nhãn của từng cặp.
- Ba file `*_groups.json` lưu thứ tự query và số dòng tương ứng trong mỗi CSV.
- `stage1_candidates.csv` lưu các ứng viên do Stage 1 truy xuất. `queries.jsonl` chứa ground truth đầy đủ để tính Recall, kể cả các trích dẫn bị bỏ sót.
- `feature_schema.json` mô tả các cột đặc trưng. `report.json` ghi cấu hình và số liệu tổng hợp. `negative_sampling.jsonl` lưu nhật ký lấy mẫu âm của Train.

Mở Jupyter từ thư mục gốc để chạy notebook. Notebook đọc ba CSV cặp và tự gom nhóm theo `query_id` sau khi lọc. Đặt biến môi trường `F4_DATASET_DIR` để đọc từ thư mục khác.

Xem [hướng dẫn F4](README_F4.md) để chạy lại pipeline từ dữ liệu nguồn.
