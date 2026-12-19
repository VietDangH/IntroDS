# F3 – Explainable Foundational Paper Ranking

Hệ thống xếp hạng **bài báo nền tảng (foundational papers)** dựa trên đồ thị trích dẫn và tín hiệu kế thừa tri thức có giải thích được (không dự đoán tương lai).

## 1. Đề bài bài toán

- **Đầu vào**:
  - `papers_final.jsonl` / `.csv` / `.json`: tập bài báo **trong corpus** (130,855 bài ở snapshot chính thức) — là đối tượng duy nhất được xếp hạng.
  - `references_final.jsonl`: danh sách trích dẫn đi từ các bài trong corpus.
  - `outside_papers.jsonl`: tập bài báo **ngoài corpus** (277,741 bài) — giữ trong đồ thị làm ngữ cảnh (người trích dẫn / được trích dẫn / cấu trúc coupling) nhưng **không xếp hạng**.
- **Đồ thị**:
  - `G_cite`: đồ thị có hướng `citing -> cited` sau hợp nhất `merged_ids`, khử trùng lặp và self-loop.
  - `G_flow`: đồ thị DAG theo thời gian (`yr[cited] <= yr[citing]`), loại bỏ chu trình cùng năm bằng Tarjan SCC.
- **Tam giác hóa 3 tín hiệu kế thừa tri thức** trên mỗi cạnh của `G_flow`:
  1. `s1 semantic`: xếp hạng tương đối (percentile) độ tương đồng cosine embedding của bài được trích dẫn trong danh sách reference của bài trích dẫn (yêu cầu ≥ 3 reference có embedding).
  2. `s2 structure`: Jaccard reference chung (bibliographic coupling), chuẩn hóa percentile trên các cạnh có out-degree > 0.
  3. `s3 lexical`: bài trích dẫn có sử dụng thuật ngữ mới do bài gốc đặt ra trong title hay không (hợp lệ khi có ≥ `min_adopt` bài trích dẫn sử dụng).
  - Cạnh **`strong`** khi có ít nhất 2 tín hiệu khả dụng (`avail >= 2`) và ít nhất 2 tín hiệu dương tính (`npos >= 2`, ngưỡng `q_pos = 0.75`).
- **7 chỉ số chia 2 nhóm** (`S = 0.5 * A + 0.5 * F`):
  - **Authority (`A`)**: `in-degree`, `PageRank`, `HITS authority`, `k-core` trên `G_cite`.
  - **Foundation (`F`)**:
    - `breadth` (`breadth_disp`): độ phân tán ngữ nghĩa các bài trích dẫn (có shrinkage `m = 5`).
    - `longevity`: số năm khác nhau **sau năm xuất bản** (`yr[citing] > yr[cited]`) mà bài báo nhận được ít nhất 1 trích dẫn.
    - `descendants` (`desc_core`): số hậu duệ duy nhất trong tối đa `core_hops = 3` bước trên đồ thị cạnh `strong`.
- **3 thang điểm đầu ra** (chỉ tính trên bài **trong corpus** đủ điều kiện):
  - `S_seminal`: percentile toàn corpus (`eligible`: có năm, tuổi ≥ 2, `indeg >= 5`).
  - `S_seminal_cohort`: percentile trong cohort `(năm × cụm KMeans)` (nếu `< 30` bài eligible thì gộp theo `năm`).
  - `S_window`: percentile chung trên cửa sổ `W = 5` năm đầu đời (`yr + 5 <= obs_year` và `indeg_W >= 5`).

## 2. Cấu trúc thư mục

```text
├── f3_foundational_ranking.py      # Entrypoint chính + CONFIG ở đầu file
├── f3/
│   ├── config.py                   # CONFIG mặc định, parser, kiểm tra khóa CONFIG nghiêm ngặt, logging
│   ├── data.py                     # Đọc dữ liệu, thống kê tách riêng corpus/outside, dựng G_cite & G_flow
│   ├── clustering.py               # Embedding (tương thích cache auto/st), fit KMeans chỉ trên corpus, lưu/nạp state
│   ├── metrics.py                  # Authority, edge evidence (s1/s2/s3), Foundation (longevity >), Window
│   ├── scoring.py                  # Tính S_seminal/cohort/window, rho(year), top lists, smoke gold, xuất audit
│   └── pipeline.py                 # Điều phối toàn bộ 11 bước
├── scripts/
│   ├── analyze_clusters.py         # ARI nhiều seed, centroid gần nhau, naming packet, validation sheet, độ nhạy k
│   ├── eval_gold.py                # Đánh giá Ground Truth 3 tầng (phễu, bootstrap CI, baselines, kiểm tra khớp)
│   ├── eval_edge_audit.py          # Chấm kết quả audit 210 cạnh (Wilson CI, Fisher exact, Cohen's kappa)
│   └── export_report_tables.py     # Xuất bảng số liệu (CSV/Markdown) và hình vẽ tùy chọn
├── data/ground_truth/
│   ├── f3_tot_awards.csv           # Tầng 1: Test-of-Time (47/49 khớp)
│   ├── f3_best_papers.csv          # Tầng 2: Best/Outstanding Paper (123/127 khớp)
│   └── f3_oral_vs_poster.csv       # Tầng 3: Oral/Spotlight vs Poster (12,979/13,052 khớp)
└── tests/
    └── test_f3_smoke.py            # Kiểm thử tự động toàn pipeline và các script phụ trợ
```

## 3. Quy trình chạy cho bản Final

### Bước 1: Chạy lại sau khi sửa code + phân cụm lại chỉ trên corpus
- Nếu đã có `emb_cache.npz` (SPECTER): truyền `--emb_cache <path/to/emb_cache.npz>` (hoặc copy vào `f3_final/emb_cache.npz`). Cache SPECTER cũ vẫn tương thích khi `embed_backend="st"`.
- Nếu đã có `cluster_state.npz` cũ (chứa embedding PCA 128 chiều `E` cho đúng 408,596 node) và muốn phân cụm lại ngay mà không cần `emb_cache.npz`:
  ```powershell
  python f3_foundational_ranking.py `
    --papers path\to\papers_final.jsonl `
    --refs path\to\references_final.jsonl `
    --outside path\to\outside_papers.jsonl `
    --out_dir f3_final `
    --recluster_from C:\Users\admin\Downloads\cluster_state.npz
  ```
- Kiểm tra trong `f3_final/f3_run.log`:
  - Dòng đầu in `k=20`, `obs_year=2025`, `embed_backend=st`.
  - `fit KMeans tren ... node TRONG CORPUS co abstract >= 50 ky tu`.
  - `longevity max (toan bo) = 16` (đã bỏ trích dẫn cùng năm).
  - Tỷ lệ `year_x_cluster` đạt kỳ vọng (~95%+), có đầy đủ số liệu `s1/s2/s3`, `strong/mid/weak`, `n_corpus` từng cụm, `rho(year)` của `breadth`.

### Bước 2: Kiểm tra cụm, đặt tên cụm và chạy lại với `final_name`
```powershell
python scripts/analyze_clusters.py --scores f3_final/f3_scores.csv --cluster_state f3_final/cluster_state.npz --papers path\to\papers_final.jsonl --out_dir f3_final/cluster_analysis --gold_dir data/ground_truth
```
Sau khi điền cột `final_name` trong `f3_final/f3_clusters.csv` (và chấm validation 20 bài/cụm qua `--score_validation`), chạy lại 1 lần để cập nhật tên cụm vào `f3_scores.csv` mà không ghi đè file audit:
```powershell
python f3_foundational_ranking.py --papers ... --refs ... --outside ... --out_dir f3_final --cluster_state f3_final/cluster_state.npz --cluster_names f3_final/f3_clusters.csv --keep_existing_audit
```

### Bước 3: Đánh giá Ground Truth 3 tầng & xuất bảng báo cáo
```powershell
python scripts/eval_gold.py --scores f3_final/f3_scores.csv --gold_dir data/ground_truth --out_dir f3_final/gold_eval
python scripts/export_report_tables.py --scores f3_final/f3_scores.csv --clusters f3_final/f3_clusters.csv --out_dir f3_final/report_tables --plots
```

### Bước 4: Đóng băng audit & chấm tay (sau khi nộp nếu chưa kịp)
- Sao chép `f3_final/edge_audit_sample.csv` và `f3_final/edge_audit_key.csv` ra thư mục riêng trước khi gán nhãn.
- Sau khi gán nhãn xong, tính kết quả bằng:
  ```powershell
  python scripts/eval_edge_audit.py --sample path\to\edge_audit_sample_filled.csv --key path\to\edge_audit_key.csv --out_json audit_results.json
  ```

## 4. Kiểm thử tự động

```powershell
python -m unittest tests/test_f3_smoke.py -v
```
