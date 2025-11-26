# Hướng dẫn sử dụng các module mới

Tài liệu này giới thiệu nhanh 2 module mới được thêm vào repo:
- `main_pcaClustering.py`: sinh dữ liệu, chạy PCA/KMeans, vẽ biểu đồ và tổ chức output có cấu trúc; hỗ trợ tự tìm input difference khi không truyền `--difference`.
- `main_findingDiffereces.py`: công cụ độc lập chỉ để tìm input differences bằng optimizer; hỗ trợ quét delta-key (1-bit).

Các lệnh mẫu bên dưới dành cho Windows `cmd.exe`.

---

## Yêu cầu môi trường
- Python 3.8+ (khuyến nghị 3.10/3.11)
- Thư viện Python: `numpy`, `scikit-learn`, `matplotlib`

Cài đặt nhanh (từ thư mục repo):

```bat
python -m pip install --upgrade pip
python -m pip install numpy scikit-learn matplotlib
```

---

## 1) Module: main_pcaClustering.py

Mục đích:
- Tạo dataset (cipher vs random), chạy PCA/KMeans, lưu kết quả và hình theo quy tắc tên thư mục chuẩn.
- Tự động tìm `input difference` khi không truyền `--difference`.

Chạy nhanh (ví dụ single-key, difference cố định):

```bat
python main_pcaClustering.py --cipher speck3264 --scenario single-key --rounds 5 --difference 0x1 --samples 50000 --plot --out analysis_results
```

Các tham số chính:
- `--cipher`: tên module trong `ciphers/` (vd: `speck3264`, `simon3264`, `present80`, ...)
- `--scenario`: `single-key` hoặc `related-key`
- `--rounds`: số round mã hóa dùng để tạo dữ liệu
- `--difference`: chênh lệch đầu vào. Hỗ trợ cả `hex/int` (vd: `0x1`, `1024`).
  - single-key: difference áp dụng cho state.
  - related-key: difference là số nguyên biểu diễn cả `(state || key)` với `plain_bits + key_bits` bit. Script sẽ tự tách thành `delta_plain` và `delta_key`.
- `--method`: thuật toán optimizer khi phải tự tìm difference (`evo`, `pso`, `ga`, `de`, `aco`, `sa`, `gwo`)
- `--epsilon`: ngưỡng bias cho optimizer khi tự tìm difference
- `--samples`: số mẫu dữ liệu sinh ra
- `--pca-components`: số thành phần PCA giữ lại (để vẽ 3D, đặt ≥ 3)
- `--kmeans-k`: số cụm cho KMeans (mặc định: 2)
- `--plot`: lưu biểu đồ (EVR, scatter 2D, so sánh 3D nếu đủ)
- `--out`: thư mục gốc xuất kết quả (mặc định: `analysis_results`)
- `--elbow-kmax`: nếu > 0, tính thêm đường cong elbow cho `k=2..kmax`
 - `--key-bit` (chỉ `related-key`): ghi đè `delta_key` bằng 1-bit tại chỉ số bit này (0..key_bits-1). `delta_state` lấy từ `--difference`/optimizer như thường lệ.
  (chế độ find-only đã tách sang `main_findingDiffereces.py`)

Tự động tìm difference (không truyền `--difference`):

```bat
python main_pcaClustering.py --cipher speck3264 --scenario single-key --rounds 6 --samples 60000 --plot --method evo --epsilon 0.1 --out analysis_results
```

### Cấu trúc output
- Thư mục run: `"<cipher>_r<rounds>_<difference>_<scenario>"` dưới `--out` (mặc định `analysis_results`), ví dụ: `analysis_results\speck3264_r5_0x1_single-key\`.
- Lưu: `projected_data.npy`, `eigenvalue_ratios.npy`, `dataset_labels.npy`, `kmeans_labels.npy`.
- Hình: `pca_evr.png`, `pca_scatter_labels.png`, `pca_scatter_kmeans.png`, và `pca_compare_3d.png` nếu `--pca-components >= 3`.

### Logging
- `--verbose` bật DEBUG; `--log-file` ghi log ra file.

---

## 2) Module: main_findingDiffereces.py

Mục đích:
- Chạy optimizer để tìm `input differences` tốt nhất; tùy chọn quét `delta-key` (1-bit) và ghi CSV.

Chạy mẫu tìm difference:

```bat
python main_findingDiffereces.py --cipher speck3264 --scenario single-key --rounds 7 --method evo --epsilon 0.1 --out results
```

Tham số CLI:
- `--cipher`, `--scenario`, `--rounds`, `--method`, `--epsilon`, `--out`, `--log-file`, `--verbose`
- Sweep delta-key:
  - `--difference`: dùng cho sweep; nếu bỏ trống sẽ dùng top difference từ optimizer
  - `--sweep-dk`, `--dk-start`, `--dk-end`, `--sweep-samples`, `--kmeans-k`

Output:
- In: Top differences, Highest round; log dưới `results\<cipher>_<scenario>*` (hoặc `--out`).
- Sweep CSV: `analysis_results\sweep_dk\<cipher>_r<rounds>_<difference>_<scenario>\delta_key_sweep.csv`.

---

## Quan hệ & Quy trình (ngắn gọn)

- Quan hệ:
  - Find differences (optimizer) tối ưu theo bias/epsilon. Với related-key, difference có thể bao gồm cả phần khóa (delta_key).
  - Delta-key sweep tối ưu theo silhouette trên PCA (khác mục tiêu). Dùng để đánh giá/tinh chỉnh khi đã cố định delta_state hoặc để kiểm chứng kết quả optimizer.

- Quy trình khuyến nghị:
  1) Dùng `main_findingDiffereces.py` để tìm difference tốt (theo scenario).
  2) (Tùy chọn) Chạy `--sweep-dk` để chọn bit delta_key tốt theo PCA/silhouette.
  3) Dùng difference (và delta_key nếu có) với `main_pcaClustering.py` để phân tích PCA/KMeans và vẽ hình.

---

## Ví dụ nhanh tổng hợp
1) Single-key, difference cố định:
```bat
python main_pcaClustering.py --cipher speck3264 --scenario single-key --rounds 5 --difference 0x1 --samples 50000 --plot --out analysis_results
```
2) Tự tìm difference rồi phân tích PCA/KMeans:
```bat
python main_pcaClustering.py --cipher speck3264 --scenario single-key --rounds 6 --samples 60000 --method evo --epsilon 0.1 --plot --out analysis_results
```
3) Chỉ tìm difference:
```bat
python main_findingDiffereces.py --cipher speck3264 --scenario single-key --rounds 7 --method pso --epsilon 0.05 --out results
```
4) Related-key, quét delta-key:
```bat
python main_findingDiffereces.py --cipher present80 --scenario related-key --rounds 5 --difference 0x400 --sweep-dk --dk-start 0 --dk-end 79 --sweep-samples 50000
```