# Hình 5.1 · Độ trễ, tài nguyên và dao động

Năm tên đơn là các mạng huấn luyện lại. Bốn dòng có hậu tố _full dùng cùng trọng số cũ, với mặt nạ ban đầu (plain), chặn đảo chiều (reverse), sàn CPU (floor) hoặc cả hai (both).

| Mạng | P95 (ms) | Tài nguyên | Dao động |
|---|---|---|---|
| both_full | 20.5155 | 256.9485 | 1.54 |
| floor_full | 21.417848 | 258.24275 | 13.604 |
| flow | 20.187014 | 254.63875 | 0.18 |
| full | 21.480162 | 253.038 | 1.892 |
| plain_full | 22.599004 | 258.124 | 17.098 |
| reverse_full | 21.696656 | 256.82975 | 5.034 |
| risk | 20.296092 | 252.4865 | 0.613 |
| share | 21.41078 | 258.68175 | 0.503 |
| zero | 20.612277 | 257.24125 | 2.05 |

## Dữ liệu và mã đối chiếu

- [Dữ liệu theo lượt](../validation_20261219/groups_20261220/trials.csv)
- [Kết quả theo seed](../validation_20261219/groups_20261220/summary.csv)
- [Đối chiếu ghép cặp](../validation_20261219/groups_20261220/contrasts.csv)
- [Mã kiểm chứng](../validation_20261219/groupverify.py)

[Về trang dự án](../README.md)
