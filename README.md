# VNF | Điều phối tài nguyên mạng NFV bằng Double DQN

Mô phỏng 3 máy chủ, 4 VNF và 3 chuỗi dịch vụ dùng chung. Mỗi lượt có 100 bước. Mỗi thao tác có thể thay đổi tài nguyên, số bản sao hoặc vị trí VNF. Phạt SLA và mặt nạ hành động không bảo đảm SLA trong mọi kịch bản.

## Kiểm tra nhanh

Chạy `python verify_report.py` từ thư mục gốc bằng Python 3.10 trở lên, chỉ cần thư viện chuẩn. Chương trình tạo lại CSV tuyến từ 11 JSON, kiểm tra số lượt, đối chiếu Bảng 5.6, in P95 theo seed, kiểm định dấu, chi phí ở tải cao và tỷ lệ mất gói đỉnh. Thực hiện trên bản sao nếu muốn giữ nguyên các tệp đầu ra.

## Đối chiếu báo cáo

| Nội dung | Tệp |
|---|---|
| Môi trường, quan sát và đối chứng | [NFVEnv](frozen_experiment_bundle/nfv_env.py), [C1 và C2](frozen_experiment_bundle/dynamic_heuristic_controller.py) |
| Hình 3.1, Bảng 5.3b | [Truy vết và khóa hành động](research_revision_20261025/) |
| Chọn mốc | [Tập phát triển](milestones_5seeds_dev_summary.json) |
| Bảng 5.1–5.3a và 5.6 | [Kết quả gốc](confirmatory_proactive_and_loss_30k.json), [P95 trên 100 tải cho từng seed](sign_p95.json), [250 cặp có và không có giới hạn lịch sử](replay.json) |
| Bảng 5.4–5.5 | [Kết quả ghép cặp](validation_20261219/all_pairs.csv), [Ngân sách và truy vết](validation_20261219/exp3/) |
| Bảng 5.7a–b | [Cửa sổ](validation_20261219/window_all.csv), [Ngưỡng](validation_20261219/threshold_summary.csv). Cột window dùng −1 cho C2 và 0 khi tắt quy tắc. |
| Bảng 5.8–5.9 | [10.350 lượt](validation_20261219/groups_20261220/trials.csv), [Đối chiếu](validation_20261219/groups_20261220/contrasts.csv) |
| Bảng 5.10–5.11 | [1.280 lượt](validation_20261219/groups_20261220/route_trials.csv). Lọc case=pulse, tính trung bình loss từng policy rồi nhân 100. C2 có 20 lượt độc lập mỗi kịch bản. |

## Tái lập

- Tập kiểm định chính gồm 30000–30099. Không gộp với các tải bổ sung. Đợt ba gồm 5 cấu hình × 5 seed. Tên có tiền tố plain, reverse, floor và both chỉ các mô hình đợt hai được thay mặt nạ lúc suy luận.
- Trong validation_20261219/groups_20261220, cài NumPy và pandas rồi chạy lần lượt `python diagnostic.py`, `python sensitivity.py` và `python route_analysis.py`. Bootstrap lấy mẫu ghép cặp trên hai trục seed và tải, 10.000 lần. Năm seed giới hạn khả năng suy rộng.
- Chạy lại suy luận trong môi trường riêng với các phụ thuộc trong requirements.txt. Lệnh `python replay.py` sử dụng CPU và 5 bộ trọng số 500k của đợt đầu trong frozen_experiment_bundle. Kiểm tra mã băm trong manifest.json. Hai đầu ra là replay.json và sign_p95.json. Mã gốc run_confirmatory_proactive_and_loss.py còn cần thêm trọng số 1M cho chẩn đoán.
- Mã huấn luyện bổ sung nằm trong validation_20261219. Các worker có khóa riêng trên Windows. Không chạy lại trong thư mục kết quả đã công bố. Muốn huấn luyện lại, dùng thư mục làm việc mới chỉ chứa mã và phụ thuộc, chạy paired_train.py cho full và zero trước, rồi groupstudy.py với chỉ số 0 và 1, groupcontrols.py và routecheck.py. Các script kiểm tra checkpoint cần trọng số huấn luyện tương ứng. Kho chỉ kèm năm trọng số gốc ở 500k, các đợt sau lưu dữ liệu theo lượt cùng mã băm. Kết quả mô phỏng không thay thế thử nghiệm trên hạ tầng thực.
