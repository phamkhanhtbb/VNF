# Điều phối tài nguyên NFV bằng Double DQN

Ba chuỗi dịch vụ dùng chung bốn chức năng mạng ảo (VNF) trên ba máy chủ. Mỗi bước, bộ điều phối chọn giữ nguyên cấu hình, điều chỉnh tài nguyên, đổi số bản sao hoặc di chuyển một VNF. Mỗi lượt mô phỏng kéo dài 100 bước.

**Trên 100 tải kiểm định**, Double DQN giảm P99 của SFC-3 từ 16,37 xuống 14,38 ms so với bộ điều phối chủ động C2. Đổi lại, số lần điều chỉnh tăng từ 1,62 lên 15,97 mỗi lượt. Không ghi nhận vi phạm SLA ở tải này. Ở thử nghiệm [xung tải gấp ba](report/5-11.md), cả 100 lượt chuyển tạm sang C2 vẫn có vi phạm.

![Độ trễ trung bình theo chính sách, đơn vị ms](report/latency.svg)

| Chỉ tiêu trung bình mỗi lượt | C1 tiêu chuẩn | C2 chủ động | Double DQN |
|---|---:|---:|---:|
| P99 SFC-3 (ms) | 17,90 | 16,37 | 14,38 |
| P95 chung (ms) | 25,79 | 25,17 | 20,91 |
| Chi phí tài nguyên | 238,13 | 255,46 | 253,08 |
| Chi phí tái cấu hình | 0,659 | 0,648 | 4,440 |

[Mỗi bước](run_confirmatory_proactive_and_loss.py#L95-L144) dùng P95 của 500 mẫu độ trễ cho mỗi chuỗi. P99 SFC-3 tính trên 100 giá trị theo bước của chuỗi có SLA chặt nhất (30 ms). P95 chung tính trên 300 giá trị của ba chuỗi. Bảng lấy trung bình các phân vị từng lượt. C1 và C2 chạy một lần trên mỗi tải, RL chạy năm seed 42, 123, 456, 789, 999 trên cùng 100 tải.

## Đóng góp và giới hạn

Dự án kế thừa Double DQN và mô hình hàng đợi M/M/1/K. Phần triển khai gồm cách biểu diễn quan hệ giữa VNF và chuỗi, mặt nạ thu hồi theo lịch sử, hai quy tắc bảo vệ bổ sung và phép thử tách từng thành phần. [Bản đồ mã nguồn và bằng chứng](report/architecture.md) chỉ rõ nơi cài đặt và kết quả tương ứng.

```mermaid
flowchart LR
    A["Tải và tuyến dịch vụ"] --> B["Mô phỏng NFV"]
    B --> C["51 quan sát cơ sở + 20 đặc trưng quan hệ"]
    C --> D["Double DQN"]
    B --> E["Mặt nạ hành động"]
    E --> F["Chọn hành động hợp lệ"]
    D --> F
    F --> B
```

- **Đợt gốc** dùng tải 9000–9049 để [chọn mốc huấn luyện](report/4-4.md), rồi kiểm định trên 30000–30099. C1 và C2 dùng mặt nạ cơ sở và thời gian chờ. Chỉ RL bật giới hạn theo lịch sử SLA. Cả ba chưa dùng hai quy tắc bổ sung.
- **Đợt hai** so sánh Full và Zero cùng khởi tạo trên tải 32000–32049. [Cùng trần CPU](report/5-5.md) vẫn có thể dẫn đến lượng CPU sử dụng khác nhau.
- **Đợt ba** huấn luyện 25 mạng với cả hai quy tắc, chặn đảo chiều số bản sao ngay bước kế và giữ Proxy từ 1,5 lõi. [Share, Flow, Risk, Full và Zero](report/5-8.md) dùng tải 34000–34099 và [tải 2×, 3×](report/5-9.md) trên 35000–35019. [Bốn mặt nạ lúc suy luận](report/fig-5-1.md) dùng trọng số đợt hai. [Các thay đổi tuyến và tải](report/5-10.md) dùng 36000–36019.

Mức giảm 12,2% của P99 SFC-3 thuộc về toàn bộ chính sách gốc. Chưa tách được lợi ích ổn định của 20 đặc trưng. Hàm thưởng dùng trọng số cố định và phạt vi phạm. Mô phỏng gộp các bản sao thành một máy phục vụ và chưa đo gián đoạn thực khi di chuyển.

## Kiểm tra nhanh

Từ thư mục gốc, dùng Python 3.12.10. Lệnh đầu chỉ đọc tệp và kiểm tra SHA-256 của 80 bộ trọng số (5 gốc ở 500 nghìn, 5 ở một triệu, 20 đợt hai, 50 đợt ba). Hai mốc gốc 50 nghìn và 200 nghìn chỉ có số liệu tổng hợp.

```powershell
python check_weights.py
py -3.12 -m venv .cpu
.\.cpu\Scripts\python.exe -m pip install -r requirements.txt
.\.cpu\Scripts\python.exe demo.py --load 30000 --seed 42
.\.cpu\Scripts\python.exe check_latency.py
```

Ví dụ CPU cho P99 SFC-3 khoảng 14,675 ms với RL và 15,003 ms với C2. Một lượt chỉ kiểm tra luồng chạy.

## Đối chiếu báo cáo

[Xem từng tập tải và kết quả theo seed](report/4-3.md). Chạy [check_latency.py](check_latency.py) với NumPy để tính lại hai khoảng tin cậy của RL so với C2 trong Bảng 5.2 mà không cần huấn luyện.

| Nội dung | Tệp |
|---|---|
| Môi trường, quan sát và đối chứng | [NFVEnv](frozen_experiment_bundle/nfv_env.py), [C1 và C2](frozen_experiment_bundle/dynamic_heuristic_controller.py) |
| Hình 3.1, Bảng 5.3b | [Truy vết và khóa hành động](research_revision_20261025/) |
| Chọn mốc | [Tập phát triển](report/4-4.md) |
| Bảng 5.1–5.3a và 5.6 | [Kết quả gốc](confirmatory_proactive_and_loss_30k.json), [P95 trên 100 tải cho từng seed](sign_p95.json), [250 cặp có và không có giới hạn lịch sử](replay.json) |
| Bảng 5.4–5.5 | [Kết quả ghép cặp](validation_20261219/all_pairs.csv), [Ngân sách và truy vết](validation_20261219/exp3/) |
| Bảng 5.7a–b | [Cửa sổ](validation_20261219/window_all.csv), [Ngưỡng](validation_20261219/threshold_summary.csv). Cột window dùng −1 cho C2 và 0 khi tắt quy tắc. |
| Bảng 5.8–5.9 | [10.350 lượt](validation_20261219/groups_20261220/trials.csv), [Đối chiếu](validation_20261219/groups_20261220/contrasts.csv) |
| Bảng 5.10–5.11 | [1.280 lượt](validation_20261219/groups_20261220/route_trials.csv). Lọc case=pulse, tính trung bình loss từng policy rồi nhân 100. C2 có 20 lượt độc lập mỗi kịch bản. |

[Chi tiết P99 theo seed và tải](primary_p99.csv) có 500 cặp. Mỗi giá trị C2 được dùng chung cho năm seed. [Mã phân tích](run_confirmatory_proactive_and_loss.py#L178-L231) lấy mẫu lại hai trục seed và tải 10.000 lần. Khoảng tin cậy 95% của chênh lệch P99 SFC-3 giữa RL và C2 là [−3,087 đến −0,773] ms. Giá trị p bootstrap sau hiệu chỉnh Holm chỉ có tính tham khảo. Với năm seed độc lập, kiểm định dấu hai phía nhỏ nhất là 0,0625.

## Chạy lại trên bản sao

Các lệnh sau ghi lại kết quả. Chạy trong PowerShell từ gốc kho sau khi tạo môi trường CPU ở trên. Chọn thư mục mới cho mỗi lần chạy.

```powershell
$cpu = (Resolve-Path .\.cpu\Scripts\python.exe).Path
git worktree add --detach ../VNF-lab HEAD
Push-Location ../VNF-lab
& $cpu verify_report.py
& $cpu check_primary.py
& $cpu replay.py
& $cpu run_confirmatory_proactive_and_loss.py
git diff --stat
Pop-Location
```

[verify_report.py](verify_report.py) đối chiếu dữ liệu đã lưu. [check_primary.py](check_primary.py) tính lại P99 SFC-3 và kiểm định dấu. [replay.py](replay.py) kiểm tra tác động của lịch sử. Chương trình cuối chạy cả chẩn đoán một triệu bước. Thời gian chạy, sai số số thực và kết quả huấn luyện có thể khác giữa các môi trường.

### Phân tích các nhóm và kịch bản tuyến

Dùng môi trường phân tích riêng để giữ nguyên phiên bản NumPy của môi trường mô phỏng.

```powershell
py -3.12 -m venv .analysis
$ana = (Resolve-Path .\.analysis\Scripts\python.exe).Path
& $ana -m pip install -r requirements-analysis.txt
Push-Location ../VNF-lab/validation_20261219/groups_20261220
& $ana diagnostic.py
& $ana sensitivity.py
& $ana route_analysis.py
Pop-Location
```

### Huấn luyện lại hai đợt bổ sung

Cần Windows, GPU NVIDIA tương thích CUDA 12.4 và môi trường CPU ở trên. Tách mã khỏi kết quả đã lưu vì chương trình bỏ qua giai đoạn đã hoàn thành. Chạy tuần tự và kiểm tra từng lệnh trước khi tiếp tục. Tệp yêu cầu CPU và CUDA ghi lại phiên bản trên máy thực nghiệm.

```powershell
py -3.12 -m venv .gpu
$gpu = (Resolve-Path .\.gpu\Scripts\python.exe).Path
$cpu = (Resolve-Path .\.cpu\Scripts\python.exe).Path
& $gpu -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
& $gpu -m pip install -r requirements-cuda.txt
& $gpu -c "import torch; assert torch.cuda.is_available()"
git archive -o ../VNF-training.zip HEAD -- "*.py" frozen_experiment_bundle/manifest.json
Expand-Archive ../VNF-training.zip ../VNF-training
Push-Location ../VNF-training/validation_20261219
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
& $gpu paired_train.py full
& $gpu paired_train.py zero
& $cpu verify_pairs.py
& $gpu groupstudy.py 0
& $gpu groupstudy.py 1
& $gpu groupcontrols.py
& $cpu groupverify.py
& $cpu routecheck.py
Pop-Location
```

Hai trình kiểm tra lần lượt yêu cầu 1.000 và 10.350 dòng. Thử nghiệm tuyến tạo thêm 11 tệp với 1.280 lượt. C2 độc lập chỉ đóng góp 20 lượt mỗi kịch bản. Chạy verify_report.py trên bản sao dữ liệu công bố để đối chiếu định dạng. Trọng số không lưu đầy đủ trạng thái bộ đệm để nối lại chính xác giữa một giai đoạn.
