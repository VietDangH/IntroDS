# F4 Phần 1 trong draft2cite

Mã nguồn nằm trong thư mục `f4/`. Phần này chuẩn bị dữ liệu, tìm ứng viên
và tính đặc trưng cho bài toán gợi ý trích dẫn từ title/abstract của bản nháp mới.
Đầu ra là dataset để huấn luyện bộ xếp hạng ở bước sau.

## Chạy từ PowerShell

Chạy các lệnh từ thư mục gốc của repo. Xem [README](README.md) để dùng dataset đã xuất hoặc tìm dữ liệu nguồn.

Tạo môi trường Python trước khi chạy.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-f4.txt
```

Ba bước dưới đây tạo một dataset mới. Tùy chọn `--data-dir` trỏ đến thư mục chứa ba JSONL nguồn.

```powershell
# 1. Chuẩn hóa dữ liệu và các cạnh trích dẫn
.\.venv\Scripts\python.exe -m f4 prepare --data-dir ..\DS\draft2cite\s2_data

# 2. Fit chỉ mục BM25+, TF-IDF và SVD trên giai đoạn Train
.\.venv\Scripts\python.exe -m f4 index

# 3. Xuất đặc trưng và nhãn; trước tiên thử 20 query mỗi split
.\.venv\Scripts\python.exe -m f4 dataset --max-queries 20
```

Các đường dẫn mặc định khi chạy pipeline trong thư mục hiện tại. Bộ dataset hoàn chỉnh nằm trong `artifacts/f4/dataset_dense/` của repo này. Dữ liệu nguồn, corpus chuẩn hóa và chỉ mục của lần chạy đầy đủ nằm ở project gốc `../DS/draft2cite/`.

```text
s2_data/papers_final.jsonl       dữ liệu bài chính
s2_data/references_final.jsonl   danh sách trích dẫn theo paperId
s2_data/outside_papers.jsonl     bài bên ngoài được trích dẫn

artifacts/f4/prepared/           dữ liệu chuẩn hóa
artifacts/f4/index/              chỉ mục đã fit và lưu để tái sử dụng
artifacts/f4/dataset/            đầu ra mặc định khi tạo dataset mới
artifacts/f4/dataset_dense/      bộ dataset hiện tại, đã bổ sung c4/c5/c6
artifacts/f4/embeddings_bge_small/ vector BGE dùng tính c4/c5/c6
artifacts/f4/models/             cache model tạo khi encoder tải model
```

Dataset đầy đủ đã hoàn tất lúc 02:54 ngày 31/10/2026 (giờ Việt Nam):

| Split | Query | Dòng cặp |
|---|---:|---:|
| Train | 45.804 | 13.255.490 |
| Validation | 21.660 | 4.305.402 |
| Test | 48.329 | 9.627.784 |

Ngày 09/11/2026 đã bổ sung c4/c5/c6 bằng BGE-small-en-v1.5 cho toàn bộ 27.188.676
cặp, hoàn tất lúc 20:17 (giờ Việt Nam). **Bộ dùng để học/đánh giá hiện tại nằm ở
`artifacts/f4/dataset_dense/`**, có 16/17 feature có giá trị; chỉ c13 còn thiếu.

Bộ `dataset/` cũ chưa có c4/c5/c6 và các bản sao ground truth/group/audit đã được
chuyển vào Recycle Bin để tránh trùng lặp. Log/checkpoint của lần dense và tác vụ
Scheduler hoàn tất cũng đã được dọn. Thư mục `prepared/`, `index/`, model và các
vector full/problem/method vẫn được giữ cho xử lý bản nháp mới. Báo cáo cuối là
`dataset_dense/report.json`.

`prepare` và `index` chỉ cần chạy một lần cho cùng corpus/cấu hình. Có thể chạy
`dataset` nhiều lần với `--out` khác nhau. Thư mục đầu ra phải trống để không trộn
kết quả của các lần chạy.

Nếu lần xuất dataset bị ngắt, giữ nguyên corpus, index và tham số rồi chạy tiếp:

```powershell
.\.venv\Scripts\python.exe -m f4 dataset --resume
```

`--resume` kiểm tra các query đã ghi trong `queries.jsonl`, đối chiếu file cặp,
Stage 1 và nhật ký lấy mẫu; chỉ tính tiếp các query chưa hoàn thành. Các dòng
hoàn chỉnh được giữ nguyên. Phần ghi dở chưa có query hoàn chỉnh trong manifest
được sao lưu vào `dataset/resume_tails/` trước khi cắt bỏ. Khi có
`dataset_identity.json`, thay đổi cấu hình hoặc tập query sẽ bị từ chối.
`dataset/progress.json` ghi số query hoàn thành theo từng split trong khi chạy;
các báo cáo tổng và group files được tạo khi toàn bộ query đã chạy xong. File
progress, identity và các tail tạm của lần chạy hoàn tất hiện đã được dọn; mã
`f4/resume.py` vẫn được giữ vì là module của lệnh `dataset`.

Để chỉ hoàn tất Train rồi dừng, dùng `dataset --resume --stop-after-split train`.
Report ghi `completed_splits` và `all_splits_complete` để phân biệt xong Train với
xong cả ba split. Chạy lại `dataset --resume` sẽ tiếp tục sang Validation/Test.

Có thể thêm `--workers 4` để tính đồng thời 4 query, dùng chung corpus và index
trong bộ nhớ. Các cặp vẫn được ghi theo thứ tự query; mẫu âm, nhãn và công thức
feature không thay đổi. Giảm số worker nếu bộ nhớ còn trống ít. Để tránh các thư
viện số học tạo quá nhiều luồng, đặt `OPENBLAS_NUM_THREADS=1` và `OMP_NUM_THREADS=1`
trước khi chạy nhiều worker.

Nếu đã tạo dữ liệu bằng hàm làm sạch riêng của bản F4 trước đây, cần chạy lại
`prepare` rồi `index` và `dataset` vào thư mục đầu ra mới để áp dụng
`s2_data/clean_for_embedding.py`. Chỉ mục và CSV đã tạo không tự cập nhật theo mã.

Để xử lý tất cả query sau khi kiểm tra:

```powershell
.\.venv\Scripts\python.exe -m f4 dataset --out artifacts/f4/dataset_all
```

Với hơn 100 nghìn query, bước này có thể tốn nhiều thời gian vì tính đồ thị sau
khi che từng query. Có thể chia danh sách query ra nhiều tệp và chạy theo lô:

```powershell
.\.venv\Scripts\python.exe -m f4 dataset --query-ids batch_01.txt --out artifacts/f4/batch_01
```

Mỗi dòng `batch_01.txt` là một ID chuẩn sau gộp trùng. Không chia các cặp cùng query
sang nhiều split. `--max-queries` chọn tối đa số query **mỗi split**, bằng hash có
seed cố định; không phải lấy các query đầu tiên theo năm.

## Kiểm tra nhanh trên dữ liệu thật

Các artifact thử nhỏ cũ đã được dọn. Có thể tái lập kiểm tra đủ ba split vào một
thư mục đích mới:

```powershell
.\.venv\Scripts\python.exe -m f4 prepare --data-dir ..\DS\draft2cite\s2_data --out artifacts/f4_trial/prepared `
  --limit-main 1500 --limit-outside 3500 --svd-dim 64 --max-features 12000

.\.venv\Scripts\python.exe -m f4 index `
  --prepared artifacts/f4_trial/prepared --out artifacts/f4_trial/index

.\.venv\Scripts\python.exe -m f4 dataset `
  --prepared artifacts/f4_trial/prepared --index artifacts/f4_trial/index `
  --out artifacts/f4_trial/dataset --max-queries 10
```

Giới hạn corpus chỉ để kiểm tra chương trình. Nó làm mất nhiều tài liệu tham khảo
và thay đổi cấu trúc đồ thị; không dùng kết quả này làm benchmark nghiên cứu.
`--limit-main` chia ngân sách gần đều cho Train/Val/Test và lấy mẫu bằng hash
cố định, vì file nguồn có thể được sắp theo hội nghị/năm. Nếu một split không đủ
bài thì tổng số lấy được có thể nhỏ hơn giới hạn. `--limit-outside` lấy theo thứ tự
nguồn trong các bài ngoài có được tham chiếu bởi nhóm bài chính đã chọn.

## Cấu trúc dữ liệu được đọc

Bài chính dùng trực tiếp định dạng đang có:

```json
{"paperId":"Q","title":"Graph learning","abstract":"We study ...","year":2021,"conference":"ACL"}
```

Danh sách tham khảo:

```json
{"paperId":"Q","references":["A","B","C"]}
```

Bài bên ngoài:

```json
{"paperId":"A","title":"A foundation method","abstract":"...","year":2018,"venue":"Conference X","merged_ids":["alias_A"]}
```

Các trường `paper_id` và `venue` cũng được hỗ trợ. Keywords nếu có có thể nằm
trong `raw_keywords` hoặc `keywords`, dạng mảng hoặc chuỗi phân cách `;`/`|`.
Chương trình không suy ra lĩnh vực từ tên hội nghị bằng danh sách quy tắc ngầm.

Các bài không có năm hợp lệ hoặc không có cả title và abstract bị bỏ qua và được
đếm trong báo cáo. Bài ngoài chỉ được thêm nếu có tham chiếu từ bài chính được nạp.
`merged_ids` được ánh xạ trước khi tạo cạnh. Bài ngoài không được làm query.

`citationCount` và `cited_by_in_set` là thống kê tích lũy của dữ liệu thu thập nên
không được đưa vào đặc trưng. Mọi độ bậc, co-citation, CiteRank, tốc độ trích dẫn
được tính lại từ các cạnh hợp lệ theo thời gian.

Ngoài corpus hiện chỉ có các cạnh đi vào từ `references_final.jsonl`; không tự
tạo reference của những bài ngoài nếu nguồn không cung cấp. Điều này ảnh hưởng
PPR và âm 2-hop, được ghi trong `prepare_report.json`.

## Các bước tạo dataset

1. **Chuẩn hóa và gộp bài trùng.** Gọi trực tiếp `clean_rows`, `clean_text` và
   `clean_abstract` từ `s2_data/clean_for_embedding.py`. Corpus dùng quy tắc sẵn có:
   abstract dưới 15 từ được coi là thiếu, trên 500 từ cắt còn 500 từ; bản nháp mới
   giữ abstract ngắn theo quy tắc `embedding_text` của cùng module. Title được làm
   sạch và bỏ dấu chấm/khoảng trắng ở cuối trước khi ghép với abstract.
   Mặc định `--dedup exact` gộp các bài có title và abstract giống nhau sau
   chuẩn hóa, lệch năm không quá 1; phù hợp để khởi đầu với dữ liệu đã được làm sạch.
   Dùng `--dedup near` để bật MinHash LSH 128 permutations, Jaccard title >=0,85,
   cosine TF-IDF abstract >=0,90, lệch năm <=1. Cosine xác minh dùng IDF riêng của
   cặp, không phải IDF toàn corpus; đây là lựa chọn triển khai cần ghi trong báo cáo.
   Có `--dedup none` nếu đã bảo đảm dữ liệu không trùng.
2. **Giữ thời gian sau gộp.** Dùng toàn bộ bản ghi sớm nhất làm metadata chuẩn;
   không gắn abstract/venue tương lai về năm preprint. Cạnh giữ năm bài nguồn gốc,
   nên cạnh chỉ xuất hiện ở bản conference không bị đưa về năm preprint.
3. **Chia query theo năm.** Mặc định Train <=2021; Val 2022–2023; Test >=2024.
   Điều chỉnh qua `prepare --train-end ... --val-end ...` rồi fit index lại.
4. **Fit bộ biến đổi.** BM25 IDF, độ dài trung bình, TF-IDF vocabulary/IDF và SVD
   chỉ fit trên bài có năm <=train_end. Val/Test giữ cố định các bộ biến đổi này.
5. **Lưu ground truth.** Lấy các reference trong corpus, có năm hợp lệ và đã quan
   sát được tại năm query. Mặc định query Train cần >=1 reference; Val/Test >=5.
6. **Cô lập query.** Loại query và mọi cạnh vào/ra khỏi snapshot trước khi truy xuất
   hoặc tính bất kỳ đặc trưng đồ thị nào. Snapshot chỉ chứa bài/cạnh có năm <=query.
7. **Stage 1.** BM25+ và dense cosine (hoặc SVD nếu chưa có dense), gộp bằng RRF
   với k=60, lấy tối đa 100 bài. Dùng Top-15 làm seeds; thêm tối đa 100 bài mới có
   >=2 seed cùng trích dẫn hoặc PPR dương. Ưu tiên nhóm >=2 seed, sau đó PPR, số seed,
   ID để xếp thứ tự. Hai kênh được khử trùng nên có tối đa 200 bài, có thể ít hơn.
8. **Lấy âm Train.** Với mỗi dương lấy 3 âm lexical Top-100 BM25; 4 âm từ reference
   của bài dương hoặc cùng venue/keyword; 2 âm ngẫu nhiên. Loại tất cả reference
   thật của query khỏi mọi pool. Trong một lần lấy 9 mẫu không trùng; giữa các bài
   dương được trùng. Chỉ lưu một dòng cho mỗi `(query_id,candidate_id)`.
9. **Tính đặc trưng.** Top-10 bài từ kênh tìm kiếm làm anchors. Tính feature trên
   đồ thị đã che query; không dùng danh sách dương làm anchors.
10. **Xuất dataset.** Train có tất cả dương cùng âm lấy mẫu. Val/Test chỉ có ứng viên
    Stage 1 tự tìm; không thêm dương bị bỏ sót. Ground truth đầy đủ vẫn được lưu
    riêng, kể cả khi Stage 1 không tìm được ứng viên nào.

Nếu pool thiếu mẫu âm, lấy số có thể lấy và ghi `shortfall`. Không đổi âm random
thành hard negative để lấp số lượng. `dataset --strict-negatives` chuyển trường
hợp thiếu thành lỗi. Nhóm Train không có âm được liệt kê trong báo cáo để phần
huấn luyện có thể bỏ qua nhóm không tạo được so sánh.

Thời gian có độ phân giải năm: bài cùng năm được coi là khả dụng. C14 dùng hai năm
hoàn tất trước năm query. Muốn đánh giá theo ngày cần bổ sung timestamp của cạnh;
trường `publicationDate` hiện chưa được dùng.

## Các đặc trưng và những đầu vào còn thiếu

Danh sách cột số chính thức ở `f4/config.py:FEATURES` và tệp `feature_schema.json`.
Đặc tả gọi 16 mã nhưng c15 có thêm bình phương tuổi, nên xuất **17 cột số**.

| Cột | Ý nghĩa |
|---|---|
| c1 | 0,6 BM25+(title,title) + 0,4 BM25+(abstract,abstract) |
| c2 | Cosine TF-IDF title+abstract |
| c3 | Cosine SVD, tối đa 256 chiều |
| c4 | Cosine dense embedding toàn văn title+abstract |
| c5 | Cosine 40% đầu abstract query với 60% cuối abstract ứng viên |
| c6 | Cosine 60% cuối hai abstract |
| c7 | Giao Top-15 từ TF-IDF của hai bài / 15 |
| c8 | Tổng max(0, cosine(query,anchor)) cho anchors trích dẫn ứng viên |
| c9 | Tổng 1/log(1+out_degree(anchor)) cho anchors trích dẫn ứng viên |
| c10 | PPR từ Top-10 anchors |
| c11 | Trung bình Co-citation Jaccard ứng viên–anchor |
| c12 | log(1e-8+CiteRank), decay theo tuổi tau=3 |
| c13 | Xác suất seminal từ bảng annotation tùy chọn |
| c14 | Trung bình số cạnh trích dẫn mới trong hai năm trước query |
| c15 | log(1+query_year-candidate_year) |
| c16 | Jaccard domain +0,5 nếu venue có nội dung và khớp |
| c15_age_gap_squared | Bình phương khoảng cách năm |

**Khi chưa có dense embeddings, c4/c5/c6 để trống; Stage 1 vẫn chạy bằng SVD.**
Không thay tên feature dense bằng số SVD. `c13` cũng để trống nếu không có annotation.
Ô trống có nghĩa là thiếu, không phải điểm 0. Schema và report đếm số dòng thiếu
ở từng cột. Phần huấn luyện cần chọn tập feature khả dụng hoặc impute có chủ đích.

Domain query được suy từ keywords của anchors, không lấy keywords thật của query
đã cô lập. Dữ liệu hiện có không có keywords trên phần lớn bài nên phần Jaccard có
thể là 0; venue vẫn được tính. Có thể bổ sung domain đã dự đoán qua annotation.

### Tạo dense embedding để có c4/c5/c6

Để bổ sung c4/c5/c6 vào các CSV đã tạo, giữ nguyên Stage 1, các cặp, nhãn và
feature còn lại, chạy:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dense.txt
# Cần bản torch có CUDA khi dùng GPU NVIDIA.
.\.venv\Scripts\python.exe -m f4 dense-features
```

Lệnh dùng `BAAI/bge-small-en-v1.5` (384 chiều, revision cố định) và tạo:

- `artifacts/f4/embeddings_bge_small/`: vector full/problem/method đã chuẩn hóa L2.
- `artifacts/f4/dataset_dense/`: ba CSV cùng các group, ground truth và báo cáo.

Trong khi bổ sung feature, dữ liệu nguồn không bị sửa. Sau khi kiểm tra kết quả,
bản nguồn `dataset/` đã được dọn; dùng `dataset_dense/` để học/đánh giá.
`full` dùng title + abstract;
`problem`/`method` lấy 40% đầu/60% cuối abstract theo số từ, là phép chia heuristic.
Mỗi đầu vào giới hạn 512 token của model; phần vượt giới hạn bị cắt. Abstract
trống tạo vector role bằng 0, nên c5/c6 tương ứng bằng 0. C13 vẫn cần annotation riêng.

Cách bổ sung này chỉ tính feature dense; các ứng viên/anchors, feature đồ thị và
Recall Stage 1 vẫn là kết quả SVD đã có. Nó khác việc chạy lại retrieval bằng dense.
Thông tin này được ghi trong `report.json[dense_enrichment]`. Không coi kết quả
truy xuất cũ là kết quả của model dense.

Khi chạy, lệnh lưu tiến độ từng chunk trong `encoding_progress.json` và
`enrichment_progress.json`, ghi CSV ra `.partial`, đối chiếu toàn bộ các cột khác
rồi mới công bố file cuối. Các checkpoint của lần hoàn tất đã được xóa; giữ
`manifest.json` và `report.json` làm thông tin model và nguồn gốc dữ liệu.
Muốn tạo một bộ mới, chỉ định các thư mục source/output/embedding thích hợp;
lệnh tạo dataset mặc định sẽ tạo lại `dataset/` nếu cần.

Để chạy qua Windows Task Scheduler, action có thể gọi `.venv/Scripts/pythonw.exe`
với arguments `-m f4.dense_runner`, working directory là thư mục dự án. Log được
tạo ở `artifacts/f4/dense_features.log` trong lần chạy mới. Tác vụ và log của lần
đã hoàn tất đã được dọn. Không chạy hai tác vụ ghi cùng một thư mục.

Nếu muốn tạo lại cả Stage 1 bằng dense thay cho SVD, dùng luồng dưới đây:

Chỉ cài/tải model khi chủ động chạy các lệnh sau:

```powershell
.\.venv\Scripts\python.exe -m pip install sentence-transformers
.\.venv\Scripts\python.exe -m f4 embed --model BAAI/bge-m3 --batch-size 16
.\.venv\Scripts\python.exe -m f4 dataset --max-queries 20 `
  --embeddings artifacts/f4/embeddings --require-dense --out artifacts/f4/dataset_dense_retrieval
```

Có thể dùng tên model tương thích SentenceTransformers hoặc đường dẫn local.
Encoder được dùng nguyên trạng; không fine-tune trên nhãn F4. SPECTER2 có adapter
riêng thì tính vector ở ngoài rồi đưa vào định dạng bên dưới.

Thư mục embeddings gồm:

```text
paper_ids.npy  chuỗi ID đúng thứ tự của prepared/papers.jsonl
full.npy       float32 (N,D), title + abstract
problem.npy    float32 (N,D), 40% từ đầu abstract
method.npy     float32 (N,D), 60% từ cuối abstract
manifest.json  tên model và cấu hình (khuyến nghị)
```

Các vector phải chuẩn hóa L2; văn bản rỗng dùng vector 0. Chương trình kiểm tra ID,
shape, NaN/Inf và độ dài vector. Dense index được đọc memory-map. Không trộn các
không gian embedding khác nhau giữa full/problem/method.

### Annotation tùy chọn

Phần F4 này không huấn luyện F1/F3. Nếu đã có domain/seminal dự đoán, nhận dưới dạng
JSONL theo query để tránh đưa thống kê từ đồ thị chưa che query vào đặc trưng:

```json
{"query_id":"Q","paper_id":"A","as_of_year":2021,"snapshot_fingerprint":"hash của snapshot Q","fit_until_year":2020,"labels_until_year":2020,"prediction_kind":"oof","fold_id":0,"domain_tags":["graph"],"seminal_probability":0.8}
```

Dùng `dataset --annotations annotations.jsonl`. Hash snapshot có trong
`queries.jsonl` của lần chạy sơ bộ hoặc `QueryContext.graph.fingerprint`.
Model tạo annotation thực sự phải được tính trên cùng snapshot; việc chép hash
vào score toàn cục không làm score đó hợp lệ. Đầu vào phải khai báo:

- `as_of_year` đúng năm query và fingerprint đúng đồ thị đã che query.
- `fit_until_year`, `labels_until_year` <= min(query_year,train_end).
- Train dùng `prediction_kind=oof`, `fold_id` 0..4; Val/Test dùng `heldout`.
- `seminal_probability` nằm trong [0,1], không phải raw ranking score.

Annotation domain của query dùng dòng `paper_id == query_id`. Code kiểm tra
provenance khai báo; bên tạo annotation chịu trách nhiệm cách huấn luyện thật.

## Các tệp đầu ra

| Tệp | Nội dung |
|---|---|
| train_pairs.csv | Cặp dương và âm lấy mẫu, 17 feature, nhãn |
| val_pairs.csv / test_pairs.csv | Ứng viên truy xuất thực tế, feature và nhãn |
| *_groups.json | Query IDs và group sizes tương ứng thứ tự dòng CSV |
| queries.jsonl | Ground truth đầy đủ, dương bị bỏ sót, anchors, hash và thời gian |
| negative_sampling.jsonl | Mỗi dương đã lấy những âm nào, loại nào, thiếu bao nhiêu |
| stage1_candidates.csv | Các ứng viên Stage 1 trước lấy mẫu Train |
| feature_schema.json | Tên cột feature, cột cấm dùng làm X và thống kê thiếu |
| report.json | Cấu hình, số dòng, Recall ứng viên, thời gian và nhóm không có âm |

`label_cite` = 1 nếu là trích dẫn thật, 0 nếu không. `label_rank` mặc định =2 cho
trích dẫn thật, =0 cho phần còn lại. Đặc tả không định nghĩa chính xác mức “đồng
trích dẫn mạnh”; để bật nhãn yếu mức 1 dùng `--rank-label-threshold 3`, nghĩa là
>=3 trong Top-15 seeds trích dẫn ứng viên. Luôn ưu tiên nhãn 2 nếu là trích dẫn thật.
Đánh giá khôi phục trích dẫn vẫn dùng `label_cite` và ground truth đầy đủ.

**Chỉ dùng cột trong `feature_schema.json["features"]` làm X.** `sample_source`
có thể lộ đáp án; ID, retrieval rank, nhãn và các cột metadata không tự động đưa vào
ma trận feature. Khi đánh giá, không lấy mẫu số reference còn lại trong candidate
pool làm mẫu số Recall; dùng toàn bộ ground truth.

## Chạy với một bản nháp mới

Đã có `examples/draft.json` để chạy thử; có thể tạo bản riêng theo cấu trúc:

```json
{"paperId":"draft_new","title":"Graph attention for document classification","abstract":"We study document classification with graph networks. We propose attention based message passing to learn document representations.","year":2024,"venue":"ACL"}
```

```powershell
.\.venv\Scripts\python.exe -m f4 candidates --draft examples/draft.json `
  --prepared ../DS/draft2cite/artifacts/f4/prepared --index ../DS/draft2cite/artifacts/f4/index
```

Đầu ra `candidate_features.csv` không có nhãn. Nếu dùng dense corpus embeddings,
cung cấp thêm `--draft-embeddings draft_vectors.npy` với shape `(3,D)` theo thứ tự
full, problem, method và cùng encoder của corpus.

## Kiểm thử và giới hạn hiệu năng

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_f4.py -q
```

Test kiểm tra che cả cạnh vào và ra, dữ liệu tương lai, fit Train, PPR/dangling,
sample 3:4:2, dương không bị lấy làm âm, no positive injection ở Val/Test, dedup
giữ thời điểm cạnh, adapter dữ liệu S2, dense vectors, annotation và CSV/group IDs.

Đây là triển khai chính xác trên sparse graph; SVD/dense retrieval hiện dùng cosine
trên các vector ứng viên, chưa có ANN hoặc cache PPR. Mục tiêu Stage 1 <30 ms cần
đo lại với dữ liệu đầy đủ. Report ghi p50/p95 của Stage 1, riêng thời gian dựng
snapshot; chưa bao gồm thời gian fit chỉ mục và tính những feature còn lại.

CSV được ghi từng query, không giữ toàn bộ các cặp trong RAM. Corpus và chỉ mục
vẫn nằm trong RAM; dùng thử tập nhỏ để đo bộ nhớ trước khi chạy toàn bộ.

## Đọc mã theo thứ tự

```text
f4/prepare.py    đọc s2_data, chuẩn hóa, dedup, tạo cạnh và mapping
f4/corpus.py     corpus, snapshot theo query, PPR/CiteRank
f4/index.py      BM25+, TF-IDF, SVD, RRF, optional dense embeddings
f4/sampling.py   lấy âm 3:4:2
f4/features.py   Stage 1 và công thức c1…c16
f4/dataset.py    ghép các bước, xuất CSV/ground truth/audit
f4/cli.py        lệnh chạy
```
