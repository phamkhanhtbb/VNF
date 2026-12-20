# Kiến trúc và phạm vi đóng góp

| Thành phần | Cài đặt | Đối chiếu |
|---|---|---|
| Mô hình M/M/1/K và thuật toán Double DQN kế thừa | [Hàng đợi](../frozen_experiment_bundle/nfv_env.py#L207-L302), [DQNPolicy](../validation_20261219/groupstudy.py#L61-L72) | [Chọn mốc](4-4.md) |
| 51 quan sát cơ sở và 20 đặc trưng quan hệ | [Cách tính](../frozen_experiment_bundle/nfv_env.py#L304-L388) | [Cùng trần CPU](5-5.md), [tải gốc](5-8.md), [tải cao](5-9.md) |
| 21 hành động và giới hạn thu hồi theo lịch sử | [Mặt nạ và thực thi](../frozen_experiment_bundle/nfv_env.py#L389-L536) | [Cửa sổ](../validation_20261219/window_all.csv), [khóa từng thao tác](../research_revision_20261025/vnf0_ablation_dev_500k_results.json#L20-L96) |
| Chặn đảo chiều và giữ Proxy từ 1,5 lõi | [Quy tắc](../validation_20261219/groupstudy.py#L21-L39) | [Tách tác động](fig-5-1.md) |
| Chuyển tạm giữa Full và C2 | [Logic chuyển](../validation_20261219/routecheck.py#L24-L59) | [Kịch bản](5-10.md), [xung tải](5-11.md) |

Bốn giá trị Share lần lượt là 1, 1/3, 2/3 và 1/3 khi ma trận tuyến cố định. Thử nghiệm đổi tuyến lúc suy luận chưa xác định được lợi ích riêng của Share khi học trên nhiều cấu hình mạng.
