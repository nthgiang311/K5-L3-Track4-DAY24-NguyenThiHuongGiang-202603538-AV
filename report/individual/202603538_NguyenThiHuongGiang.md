# Báo cáo Day 24 · AV

- **Họ tên:** Nguyen Thi Huong Giang · **MSSV:** 202603538 · nhánh chính AV
- **Môi trường:** Python 3.15.2, NumPy 2.5.5 (venv trong `src/av/.venv`, không commit)
- **Commit gốc khi chạy thí nghiệm:** `4a4051f` (lời giải `solution_sha = 979aa8209efb`, không đổi từ A đến reveal)
- **Commit chẩn đoán trước reveal:** `970a224` ("docs: record diagnosis before reveal")
- **Verifier** (`python verify.py --mssv 202603538 --rerun`): 54/55 PASS trước khi có báo cáo; mục còn thiếu duy nhất là tệp báo cáo này. Mọi ngưỡng eval đều PASS (bảng cuối báo cáo).
- **Kết quả:** `src/av/results.json`, `src/av/results/A.csv`, `B.csv`, `C.csv`, `runs.csv`

Mọi số dưới đây là kết quả **mô phỏng 2D FusionNight**. "Tuning" là trung bình 4 seed tuning; "eval" là 4 seed eval của MSSV. Đơn vị: m, m/s, s. `nis_mean` là NIS/dof.

---

## A · Lag và độ tươi

**Dự đoán** (ghi lúc 11:34:20, `sha 47be8915a19d`, trước lần chạy A đầu tiên lúc 11:35:56): với time stamp, lag < 0,10 s làm số đo LiDAR/camera tới sau khi radar (trễ 0,05 s) đã kéo tracker qua stamp của chúng, nên bị bỏ (`n_late` lớn) và RMSE tăng. Điểm gãy dự kiến ở lag = 0,10 s. Lag 0,25–0,40 s làm RMSE tăng nhẹ. Dùng giờ đến làm lệch vị trí cỡ v·Δt ≈ 1,1 m nên xấu hơn stamp.

**Kết quả** (tuning: trung bình 4 seed sạch; eval: cấu hình đã chốt, 4 seed có lỗi ẩn):

| split | nguồn thời gian | lag (s) | RMSE vị trí (m) | MOTA | HOTA | NIS/dof | NIS trong dải | NEES trong dải | n_late |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | stamp | 0,00 | 0,599 | 0,938 | 0,751 | 1,057 | 0,963 | 0,729 | 0 |
| tuning | stamp | **0,05** | **0,569** | 0,925 | 0,754 | 1,055 | 0,964 | 0,729 | 0 |
| tuning | stamp | 0,10 | 0,615 | 0,879 | 0,738 | 0,996 | 0,962 | 0,715 | 0 |
| tuning | stamp | 0,15 | 0,624 | 0,881 | 0,733 | 0,996 | 0,962 | 0,700 | 0 |
| tuning | stamp | 0,25 | 0,642 | 0,872 | 0,719 | 0,996 | 0,962 | 0,675 | 0 |
| tuning | stamp | 0,40 | 0,671 | 0,859 | 0,698 | 0,996 | 0,962 | 0,673 | 0 |
| tuning | arrival | 0,15 | 0,652 | 0,869 | 0,680 | 1,070 | 0,964 | 0,575 | 0 |
| eval | stamp | 0,05 | 0,715 | 0,770 | 0,648 | 1,066 | 0,963 | 0,621 | 0 |

Runner chọn `stamp, lag = 0,05 s` theo RMSE vị trí trung bình nhỏ nhất trên tuning. B và C dùng lag này.

**Vì sao không có điểm gãy và `n_late = 0` ở mọi lag.** Runner (`avsim/runner.py`) gom số đo đã đến ở mỗi bước 20 Hz, nhả các lần quét có stamp ≤ t − lag, rồi xử lý theo thứ tự stamp. Mọi stamp nằm trên lưới 0,05 s. LiDAR stamp t (trễ 0,10 s) và radar stamp t + 0,05 (trễ 0,05 s) cùng đến lúc t + 0,10, nên được nhả cùng lượt và LiDAR được xử lý trước. Camera stamp t (trễ 0,08 s) được nhả ở bước t + 0,10, cùng lượt với radar stamp t + 0,05. Muốn một số đo bị bỏ thì chênh lệch trễ phải lớn hơn khoảng cách stamp giữa hai cảm biến. Ở đây chênh lệch lớn nhất (0,10 − 0,05 = 0,05 s) chưa bao giờ vượt khoảng cách đó, nên ngay cả lag 0 cũng không có số đo nào bị bỏ. Đây là câu trả lời cho câu hỏi "khi lag bằng 0, radar và LiDAR đến theo thứ tự nào": LiDAR stamp t đến cùng lúc với radar stamp t + 0,05 và được xử lý trước.

**Vì sao RMSE vẫn tăng theo lag.** `Tracker.tracks(t)` trả trạng thái đã ngoại suy CV thêm `lag` giây từ lần cập nhật cuối. Từ lag 0,05 đến 0,40 s, RMSE tăng 0,569 → 0,671 m (+0,10 m), NEES trong dải giảm 0,729 → 0,673 và HOTA giảm 0,754 → 0,698. Cỡ của mức tăng khớp với sai số vận tốc nhân thời gian ngoại suy: rmse_vel ≈ 0,42 m/s × 0,35 s ≈ 0,15 m. Lag 0 có RMSE cao hơn lag 0,05 một chút (0,599 so với 0,569) nhưng MOTA cao hơn (0,938 so với 0,925). Giả thuyết của tôi: RMSE chỉ tính trên các cặp đã ghép, và lag 0 ghép thêm các track khó hơn. Tôi chưa kiểm chứng giả thuyết này.

**Phép tính v·Δt (giờ đến thay cho stamp).** Giờ đến = stamp + trễ danh định. Số đo là vị trí tương đối với ego tại stamp, nhưng tracker dùng tư thế ego tại giờ đến. Vì vậy vị trí thế giới bị lệch v_ego·Δt so với vị trí mục tiêu lúc stamp, và lệch (v_ego − v_mục tiêu)·Δt so với vị trí thật lúc giờ đến:
- vật đứng yên (vận tốc tương đối 11 m/s): LiDAR 11 × 0,10 = **1,10 m**, camera 11 × 0,08 = 0,88 m, radar 11 × 0,05 = 0,55 m;
- xe cùng chiều chạy 9 m/s (vận tốc tương đối 2 m/s): LiDAR chỉ 2 × 0,10 = 0,20 m.

Cảnh cao tốc chủ yếu có xe cùng chiều, nên RMSE chỉ tăng 0,652 − 0,624 = **0,028 m** so với stamp cùng lag 0,15. Hai chỉ số nhất quán thì xấu đi rõ: NEES trong dải giảm 0,700 → 0,575 và HOTA giảm 0,733 → 0,680. Nguyên nhân là sai số này có hệ thống (cùng dấu theo vận tốc tương đối), không phải nhiễu trắng, nên P không phủ được nó. Số đo bị bỏ không liên quan ở đây vì `n_late = 0` ở cả hai chế độ.

**Đối chiếu dự đoán.** Đúng: arrival xấu hơn stamp ở cùng lag 0,15 (RMSE, NEES, HOTA), và lag lớn làm RMSE tăng. Sai: tôi dự đoán `n_late` lớn khi lag < 0,10 và điểm gãy ở 0,10 s, nhưng `n_late = 0` ở mọi lag vì cơ chế lưới 20 Hz nói trên. Ước lượng 1,1 m chỉ đúng với vật đứng yên. Với xe cùng chiều, độ lệch tính theo vận tốc tương đối và nhỏ hơn một bậc. Lag được chọn là 0,05 s chứ không phải 0,10–0,15 s như tôi dự đoán.

---

## B · Quỹ đạo và quyết định phanh

**Dự đoán** (11:36:25, `sha 287d4b255245`, trước lần chạy B đầu tiên lúc 11:36:53): xếp hạng FDE@6 s là đa mode < CV < CTRV, vì CTRV khuếch đại nhiễu hướng còn mode giữ làn khử được lệch hướng. Ba mô hình gần nhau ở FDE@1 s (< 0,5 m). Ngưỡng p* thấp (0,1–0,2) sẽ thắng vì bỏ sót tốn gấp 4 lần báo giả.

**Sai số quỹ đạo** (trung bình 4 seed, lag 0,05; ADE là trung bình trên 12 mốc 0,5–6 s; mode xác suất cao nhất; miss khi FDE@6 s > 2 m):

| split | mô hình | ADE (m) | FDE@1 s | FDE@3 s | FDE@6 s | miss rate | minFDE@6 s | brier-minFDE@6 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning | CV | 1,260 | 0,595 | 1,155 | 2,134 | 0,321 | 2,134 | 2,134 |
| tuning | CTRV | 2,371 | 0,673 | 1,968 | 4,887 | 0,608 | 4,887 | 4,887 |
| tuning | **đa mode** | **0,713** | 0,364 | 0,659 | **1,175** | 0,183 | 0,789 | 0,932 |
| eval | CV | 1,523 | 0,726 | 1,405 | 2,565 | 0,352 | 2,565 | 2,565 |
| eval | CTRV | 2,536 | 0,783 | 2,116 | 5,143 | 0,591 | 5,143 | 5,143 |
| eval | **đa mode** | **0,876** | 0,487 | 0,830 | **1,365** | 0,239 | 0,851 | 1,043 |

(CV và CTRV chỉ có một mode, nên minFDE = FDE và brier-minFDE = FDE.) Runner chọn `model = multi` vì FDE@6 s nhỏ nhất trên tuning.

**Chi phí cảnh báo của đa mode trên tuning** (chi phí = 4 × bỏ sót + số báo giả, trung bình 4 seed):

| p* | số seed bỏ sót | báo giả TB | chi phí TB |
|---:|---:|---:|---:|
| 0,05 | 0/4 | 6,75 | 6,75 |
| 0,1 | 0/4 | 1,50 | 1,50 |
| **0,2** | 0/4 | 0,50 | **0,50** |
| 0,3 | 1/4 | 1,00 | 2,00 |
| 0,5 | 2/4 | 1,00 | 3,00 |

Ngưỡng p* chọn trên tuning trùng với mốc tham chiếu 0,2. Trên eval tại p* = 0,2: 2/4 seed cảnh báo đúng (thời gian báo trước 0,45 s và 0,40 s), 2/4 seed bỏ sót, tổng 13 báo giả (0, 7, 4, 2). Chi phí trung bình 5,25, so với 0,50 trên tuning.

**Phân tích.**
- *ADE/FDE và quyết định phanh đo hai thứ khác nhau.* Đa mode thắng rõ về sai số. Trên eval, FDE@6 s của đa mode bằng 0,53 lần CV (1,365 so với 2,565 m) và miss rate 0,239 so với 0,352. Lý do: mode giữ làn chiếu trạng thái lên toạ độ Frenet và kéo d về tâm làn, nên sai lệch hướng nhỏ của track không tích luỹ thành vài mét ở 6 s. CTRV kém nhất (FDE@6 s 5,14 m) vì ω lấy từ hiệu hai vector vận tốc nhiễu cách nhau 1 s, rồi được giữ suốt 6 s. Tuy vậy, ADE trung bình trên mọi track và mọi lần phát, mà đa số là xe đi thẳng. Cảnh báo phanh chỉ phụ thuộc vào vài lần phát quanh khoảng giây 10–12 trên đúng xe cắt làn. ADE tốt vì vậy không bảo đảm cảnh báo tốt: trên eval vẫn bỏ sót 2/4 lần cắt làn, và các cảnh báo đúng chỉ sớm 0,40–0,45 s, còn xa mới dùng hết cửa sổ 3,5 s.
- *Độ hiệu chỉnh của xác suất viết tay.* Hiệu brier-minFDE − minFDE = E[(1 − p_best)²] bằng 0,143 trên tuning và 0,192 trên eval. Tức là xác suất trung bình gán cho mode đúng nhất chỉ khoảng 1 − √0,143 ≈ 0,62 (tuning) và 0,56 (eval). Nguyên nhân: prior (0,8; 0,1; 0,1) với độ rộng σ_vd = 0,4 m/s chỉ chuyển xác suất sang mode đổi làn khi vận tốc ngang đã lớn, tức là khi xe đã bắt đầu cắt. Điều này khớp với thời gian báo trước ngắn và các lần bỏ sót. Mặt khác, vì xác suất nhảy theo vd nhiễu, các xe làn bên đang chạy thẳng thỉnh thoảng có p(đổi làn) ≥ 0,2 và sinh báo giả (13 lần trên eval).
- *Điều kiện để cảnh báo đúng* đòi hỏi đồng thời: (i) mode có p ≥ p*, (ii) tâm xe qua vạch làn ego trong 3 s, (iii) TTC < 3 s, (iv) phát trong [t_xâm nhập − 3,5 s, t_xâm nhập], và (v) track đang ghép với xe cắt làn. Điều kiện (v) phụ thuộc vào tracking. Trên eval, MOTA trước sửa lỗi chỉ 0,67–0,81 vì lỗi cảm biến xuất hiện ở giây 8–11, đúng lúc xe cắt làn, nên một phần bỏ sót có thể do track bị đứt chứ không do dự đoán. Tôi chưa tách riêng hai nguyên nhân này.
- *Chọn p\* trên tuning so với mốc 0,2.* Hai ngưỡng trùng nhau. Tuning cho thấy p* = 0,1 cũng không bỏ sót, nhưng gấp 3 lần báo giả (1,5 so với 0,5). Từ p* = 0,3 trở lên bắt đầu bỏ sót, và mỗi lần bỏ sót tốn 4 điểm. Tuy vậy, trên eval chi phí tăng từ 0,5 lên 5,25: 4 seed tuning sạch không đại diện cho các seed eval có lỗi cảm biến.

**Đối chiếu dự đoán.** Đúng: xếp hạng FDE@6 s là đa mode < CV < CTRV trên cả tuning và eval. Runner chọn multi và p* = 0,2. Đúng một phần: FDE@1 s chênh nhau 0,36–0,78 m chứ không phải "< 0,5 m". Cụ thể, CTRV và CV vượt 0,5 m ở cả hai split, còn đa mode dưới 0,5 m. Dự đoán "xác suất hiệu chỉnh kém, mode đúng nhận p thấp lúc đầu" được số liệu xác nhận: E[(1 − p_best)²] = 0,14–0,19 và thời gian báo trước ≤ 0,45 s.

---

## C · Chẩn đoán

**Dự đoán** (11:37:07, `sha a6530b380a73`, trước lần chạy C đầu tiên lúc 11:40:37):
1. Radar bias làm innovation radar (bỏ một cảm biến) lệch đều ngay sau onset.
2. Camera latency làm innovation tỉ lệ với g, ước lượng τ ≈ 0,4–0,5 s, và sửa xong thì NIS về ≈ 1.
3. LiDAR dropout có dấu hiệu sớm nhất là khoảng trống time stamp, và không sửa được vì coast 1,5 s ngắn hơn cửa sổ dropout.
4. Camera bias làm nhiều hàng bị cổng NIS 60 loại nên onset ra muộn. Sau khi sửa, RMSE về gần mức tuning sạch.

**Trình tự.** C lần 2 lúc 11:46:26.29, `diagnose` lúc 11:46:26.38, commit `970a224` (chứa `solution.py`, `results.json` và `results/`), rồi `reveal` lúc 11:47:34. `runs.csv` ghi reveal ở đúng commit `970a224`, và verifier xác nhận "Commit chẩn đoán trước reveal".

**Đối chiếu trên eval** (lọc `split = eval` trong `results/C.csv`, cấu hình `refine_tau = False`):

| seed | chẩn đoán (trước reveal) | ground truth | đúng | sai số onset | ước lượng | NIS/dof trước → sau | MOTA trước → sau | RMSE trước → sau (m) |
|---|---|---|---|---:|---|---|---|---|
| 526877… | radar latency @ 8,50 s | radar latency @ 8,49 s, 0,40 s | ✓ | 0,01 s | τ̂ = 0,384 s | 1,168 → 1,087 | 0,800 → 0,802 | 0,659 → 0,581 |
| 357697… | radar dropout @ 10,60 s | radar dropout @ 10,56 s | ✓ | 0,04 s | — | 1,006 → 1,006 | 0,801 → 0,801 | 0,797 → 0,797 |
| 413700… | radar dropout @ 10,25 s | radar dropout @ 10,24 s | ✓ | 0,01 s | — | 1,005 → 1,005 | 0,807 → 0,807 | 0,764 → 0,764 |
| 181762… | lidar latency @ 8,30 s | lidar latency @ 8,27 s, 0,45 s | ✓ | 0,03 s | τ̂ = 0,397 s | 1,086 → 0,986 | 0,673 → 0,672 | 0,640 → 0,809 |

Độ đúng chẩn đoán 4/4 = 1,00, sai số onset ≤ 0,04 s. Trên tuning cũng đúng 4/4. Sai số onset ở đó là 0,00 s (radar bias), 0,35 s (camera latency, báo sớm hơn onset), 0,00 s (LiDAR dropout) và 0,65 s (camera bias, báo muộn).

**Phương pháp** (`diagnose` trong `src/av/av_lab/solution.py`, khối TODO 8):
- *Dropout:* tìm khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến trong `meas`. Trên seed sạch, khoảng trống lớn nhất ≤ 0,4 s, còn cửa sổ dropout dài 2,2–3 s. Chỉ dropout tạo được khoảng trống, nên giả thuyết này luôn được xếp đầu.
- *Tín hiệu bỏ một cảm biến:* `scaffold.loo_innovations` chạy tracker dựng từ hai cảm biến còn lại và chỉ giám sát cảm biến c, nên cảm biến lỗi không kéo track về phía nó.
- *GLR bias hai mẫu* (đoạn sau onset so với đoạn trước), ước lượng bằng bình phương tối thiểu có trọng số 1/sd² theo **mô hình lỗi vật lý của từng cảm biến**: LiDAR lệch hằng (x, y) trong hệ ego; radar lệch hằng (r, bearing, range rate); camera sai tỉ lệ range (ν_r ≈ (scale − 1)·r̂) cộng lệch hằng bearing. Dùng hai mẫu để offset có sẵn từ đầu (range camera thấp ≈ 7% ngay từ t = 0) không bị coi là lỗi.
- *GLR latency một mẫu:* (Σ g·ν/sd²)² / Σ g²/sd², chỉ tính khi τ ∈ (0,1; 1) s. Lý do không dùng hai mẫu: đoạn trước onset chứa rất ít thông tin về τ (Σg²/sd² ≈ 1 100, so với ≈ 3 900 ở đoạn sau), nên phép so hai mẫu làm GLR của camera latency tụt từ khoảng 620 xuống 147.
- *Ngưỡng báo động giả:* 150 cho bias và 100 cho latency. Tôi đặt ngưỡng trên seed tuning cộng seed dev tự sinh từ `FusionNight` (không dùng seed eval). Trên 15 seed sạch, GLR lớn nhất là 69 (bias) và 34 (latency). Trên 29 seed có lỗi, GLR nhỏ nhất là 557 và 508.
- *Quy lỗi cho cảm biến* (phần khó nhất). Một cảm biến lỗi cũng làm bẩn innovation của cảm biến khác, vì track trong lượt bỏ một cảm biến của chúng có chứa nó. Ví dụ, khi LiDAR bị bias, GLR của radar (10 047) **lớn hơn** GLR của LiDAR (5 753), vì radar có tần số 20 Hz nên nhiều mẫu hơn. Vì vậy tôi chọn cảm biến theo `rank = (GLR / n) / max(misfit, 1)²`, trong đó misfit là trung vị NIS còn lại sau khi trừ mô hình lỗi, chia cho trung vị χ²(m). Cảm biến lỗi thật có innovation được chính mô hình lỗi của nó giải thích (misfit ≈ 0,8–1,1). Cảm biến bị lây thì không: misfit của LiDAR khi radar bị bias là 3,9–9,3. Trong một cảm biến, loại lỗi được chọn bằng GLR phạt theo kiểu BIC (G − k·ln n, k = m cho bias và 1 cho latency), vì cả hai GLR đều là 2·log tỉ số hợp lý.
- *Kiểm tra trên dữ liệu dev* (không phải eval): 44/44 seed có lỗi được chẩn đoán đúng, gồm đủ 9 tổ hợp cảm biến × loại lỗi, và 0 báo giả trên 15 seed sạch.

**So trước và sau khi sửa** (`pre_nis_mean` so với `nis_mean`, `pre_mota` so với `mota`):
- *Latency:* sửa xong thì NIS về gần 1 (radar 1,168 → 1,087; LiDAR 1,086 → 0,986), NEES trong dải tăng (0,453 → 0,736 và 0,562 → 0,607), còn MOTA gần như không đổi. RMSE thì ngược chiều nhau: radar giảm 0,659 → 0,581, nhưng LiDAR tăng 0,640 → 0,809. Nguyên nhân là `run_fixed` bù trễ bằng cách tăng bộ đệm cho **mọi** cảm biến lên lag + τ ≈ 0,05 + 0,40 s, nên mọi track xuất ra bị ngoại suy thêm khoảng 0,4 s. Đây chính là cơ chế làm RMSE tăng theo lag trong TN A (lag 0,40: 0,671 so với lag 0,05: 0,569). Khi LiDAR (cảm biến chính xác nhất) là cảm biến bị trễ, lợi ích của việc dùng lại số đo LiDAR đúng thời điểm không bù được chi phí ngoại suy.
- *Lựa chọn `refine_tau`* (TODO 5 quét NIS). Trên seed tuning camera latency (τ thật 0,50 s), τ̂ của TODO 5 là 0,511 s, sát hơn ước lượng 0,396 s của `diagnose`. NIS cũng tốt hơn (1,018 so với 1,031), nhưng RMSE xấu hơn (0,810 so với 0,784) vì τ lớn hơn nghĩa là lag lớn hơn. Runner chọn `refine_tau = False` theo RMSE trung bình trên tuning. Đây là ví dụ về chuyện metric quyết định lựa chọn: τ chính xác hơn vẫn không thắng khi bị chấm bằng RMSE.
- *Bias (tuning):* sửa radar bias đưa RMSE từ 1,251 → 0,509 và MOTA từ 0,270 → 0,937. Sửa camera bias chỉ được một phần (RMSE 0,683 → 0,671, MOTA 0,903 → 0,877, NIS 1,082 → 1,133), vì ước lượng bị hụt: bearing 0,051 rad so với thật 0,08, scale 1,046 so với thật 1,12. Lý do: lỗi bearing 0,08 rad ≈ 9σ của camera, nên các hàng có NIS ≥ 60 bị `loo_innovations` và cổng giám sát 60 loại bỏ, khiến mẫu còn lại bị cắt cụt. Cũng vì vậy mà onset camera bias ra muộn 0,65 s.
- *Dropout:* không có gì để sửa (`fix_from` trả về `{}`), nên trước và sau giống hệt nhau (MOTA 0,801 / 0,807). **Giới hạn của coast và gating:** track đã xác nhận chỉ được coast 1,5 s, còn mỗi cửa sổ dropout dài 2,2–3 s. Trong khi radar mất, track vẫn sống nhờ LiDAR và camera. Nhưng với xe chỉ radar thấy được (xe bị che, id 3: LiDAR và camera không thấy, radar phát hiện với xác suất 0,5), track sẽ bị xoá sau 1,5 s, và khi radar có lại thì sinh track mới với ID mới (đổi ID, giảm IDF1: 0,691 và 0,732 trên hai seed dropout eval, thấp nhất trong 4 seed). Ngoài ra, P tăng theo Q trong lúc coast làm cổng χ² rộng ra, nên lần đầu radar có lại dễ ghép nhầm với clutter. Dropout chỉ phát hiện được, không sửa được ở tầng lọc; phải xử lý ở tầng quyết định (ví dụ giảm độ tin của track coast).

**Tín hiệu và vị trí code liên quan.**
- *NIS bỏ một cảm biến:* `scaffold.loo_innovations`, với tracker `passive=(code,)` và cổng giám sát `monitor_gate = 60`.
- *Thống kê GLR:* hàm `split`, `G_bias` và `G_lat` trong khối TODO 8.
- *Độ trắng của innovation:* `innovation_whiteness` (TODO 3) chưa được dùng trực tiếp trong `diagnose`. Bias và latency đều làm innovation có trung bình khác 0 hoặc tương quan với g, nên tự tương quan bậc thấp vượt biên ±1,96/√N. Tôi chọn GLR vì nó cho luôn cả onset và độ lớn lỗi.

**Đối chiếu dự đoán.**
1. Đúng: radar bias cho GLR vượt ngưỡng ngay ở onset (sai số 0,00 s), và LiDAR bị lây (GLR 1 923) nhưng misfit cao (3,85).
2. Đúng một phần: τ̂ của camera latency = 0,396 s và τ̂ của TODO 5 = 0,511 s (dự đoán 0,4–0,5 s); NIS giảm về gần 1 (1,076 → 1,031). Nhưng RMSE tăng và MOTA giảm (0,861 → 0,787), ngược với dự đoán "sửa xong tốt hơn", vì cơ chế lag nói trên.
3. Đúng: dropout được phát hiện qua khoảng trống time stamp (sai số onset 0,00–0,04 s), NIS không đổi và không sửa được.
4. Đúng: onset camera bias ra muộn (0,65 s trên tuning; trên 6 seed dev camera bias có lần muộn tới 8–18 s), và ước lượng bị hụt vì hàng bị cắt.
5. Sai: "sau khi sửa, RMSE về gần mức tuning sạch" chỉ đúng với radar bias (0,509 so với 0,569 khi sạch, lag 0,05), không đúng với latency và camera bias.

---

## Giới hạn và tái lập

**Giới hạn (kết luận chỉ áp dụng cho mô phỏng 2D FusionNight, cao tốc thẳng ba làn, mưa đêm, tư thế ego biết chính xác):**
1. **Nhiễu radar mô phỏng so với thực tế.** Radar ở đây có nhiễu Gauss độc lập theo range, bearing và range rate, độ lệch chuẩn cố định tăng tuyến tính theo r, clutter Poisson đồng đều, và không có multipath, ghost target, nhập nhằng Doppler, phát hiện phụ thuộc RCS hay tách/gộp mục tiêu. Radar thật có sai số đuôi dày và phụ thuộc góc. Hai cảm biến lành trong thực tế cũng không độc lập như giả định, vì cùng chịu ảnh hưởng của mưa và rung. Vì vậy dải NIS ≈ 1 và các ngưỡng GLR (150/100) không chuyển được sang xe thật. Muốn dùng phải hiệu chỉnh lại trên dữ liệu thật và đối chiếu với datasheet (ví dụ ARS408) trong đúng điều kiện đo.
2. **Chẩn đoán dựa vào cấu trúc lỗi của chính kịch bản này:** đúng một lỗi mỗi seed, độ lớn lỗi cố định (bias LiDAR 1,6 m, radar 0,8 m / 0,07 rad, camera ×1,12 / 0,08 rad, latency 0,40–0,50 s), và dropout là mất trọn cửa sổ. Các ngưỡng được đặt trên 44 seed cùng kịch bản. Lỗi nhỏ hơn (ví dụ bias 0,2 m), dropout từng phần (giảm xác suất phát hiện) hay hai lỗi cùng lúc chưa được kiểm tra, và cách quy lỗi bằng `rank` có thể sai trong những trường hợp đó.
3. **Cách sửa latency trong `run_fixed` (tăng bộ đệm chung)** cải thiện nhất quán nhưng có thể làm RMSE xấu đi (+0,17 m trên eval LiDAR latency). Kết luận "sửa lỗi giúp tracking" chỉ đúng cho radar bias. Chi phí cảnh báo (TN B) đo trên seed sạch còn eval có lỗi, nên mức 0,5 trên tuning không đại diện cho eval (5,25).

**Lệnh tái lập** (trong `src/av/`, Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests        # 30 passed, 1 skipped (đối chiếu metric gốc Track 4 cần TRACK4_SIM)
.\.venv\Scripts\python.exe verify.py --mssv 202603538 --rerun
```

**Ngưỡng eval trong verifier** (trung vị 4 seed eval, TN C sau sửa; FDE từ TN B):

| metric | giá trị | ngưỡng | kết quả |
|---|---:|---|---|
| RMSE vị trí | 0,780 m | ≤ 0,894 | PASS |
| MOTA | 0,801 | ≥ 0,677 | PASS |
| HOTA | 0,637 | ≥ 0,560 | PASS |
| IDF1 | 0,766 | ≥ 0,703 | PASS |
| NIS trong dải | 0,964 | ≥ 0,762 | PASS |
| NIS/dof | 1,006 | [0,6; 1,6] | PASS |
| NEES trong dải | 0,716 | ≥ 0,540 | PASS |
| FDE@6 s | 1,335 m | ≤ 1,775 | PASS |
| Độ đúng chẩn đoán | 1,00 | ≥ 0,75 | PASS |

### Bonus (cả ba hàm qua test: `test_bonus_*` PASS)

Số liệu dưới đây lấy bằng script phụ chạy trên seed **tuning** của MSSV (không phải seed eval), lag 0,05. Script không nằm trong repo vì quy tắc nhánh chỉ cho sửa `solution.py` và báo cáo; mỗi phép đo chỉ dùng các hàm có sẵn được nêu tên dưới đây.

- **B1 `ci_fuse`.** Với Pa = diag(1, 4) và Pb = diag(4, 1): ω = 0,50, trace(P_CI) = 3,2 so với trace(P_KF độc lập) = 1,6. CI không bao giờ tự tin hơn KF giả định độc lập (test kiểm P_CI − P_KF ⪰ 0). Đây là lựa chọn đúng khi hai track cùng dùng chung một cảm biến, ví dụ cùng radar, nên có tương quan chéo chưa biết.
- **B2 `oosm_reprocess`** (qua `scaffold.ReprocessTracker`, cửa sổ lịch sử 1 s). Trên seed tuning camera latency, áp `fix` của chẩn đoán (τ = 0,403 s) và so ba cách:

  | cách bù trễ | RMSE (m) | MOTA | HOTA | NIS/dof | n_late | số lần chạy lại |
  |---|---:|---:|---:|---:|---:|---:|
  | không sửa, lag 0,05 | 0,604 | 0,861 | 0,740 | 1,076 | 0 | – |
  | sửa, lag 0,05 + τ (`run_fixed`) | 0,784 | 0,787 | 0,667 | 1,031 | 0 | – |
  | sửa, lag 0,05, bỏ số đo muộn | 0,657 | 0,873 | 0,744 | 1,017 | 563 | – |
  | sửa, lag 0,05, OOSM | 0,663 | **0,446** | 0,649 | 1,044 | 0 | 264 |

  OOSM giữ được số đo camera (n_late = 0) với RMSE gần mức "bỏ số đo muộn", nhưng số báo giả tăng từ 310 lên 1 402 (trung bình 5,3 → 6,9 track mỗi bước, recall không đổi ở 0,994), làm MOTA rơi xuống 0,446. Nguyên nhân tôi nghĩ tới: lịch sử trong `ReprocessTracker` chỉ ghi các lần `update`, không ghi `prune`. Khi chạy lại, các track tạm và track trùng không được gộp hoặc xoá giữa các lần quét. Tôi chưa kiểm chứng điều này. Kết luận: trong kịch bản này, bỏ số đo muộn kèm lag nhỏ là cách bù trễ tốt nhất theo cả RMSE lẫn MOTA. OOSM chỉ đáng dùng khi việc chạy lại cũng tái tạo cả bước quản lý track.
- **B3 `cusum`** (ν = 1,5, h = 4,5, áp lên NIS/dof bỏ một cảm biến, gộp theo lần quét, trên cảm biến lỗi). Độ trễ phát hiện sau onset 10 s là 0,10 s (radar bias), 0,95 s (camera latency), 0,25 s (camera bias) và 3,4 s (LiDAR dropout, vì NIS không nhạy với dropout). Nhưng với tham số mặc định, CUSUM báo giả trên **cả 4 seed tuning sạch**, ở giây 11–14 (lúc xe cắt làn hoặc xe vượt, khi mô hình CV với σ_a = 1 không theo kịp cơ động và NIS tăng vọt), và một lần ở 0,3 s lúc track đang khởi động. Muốn dùng CUSUM để giám sát, cần tăng ν hoặc h, hoặc chỉ giám sát trên track không cơ động. GLR trong `diagnose` tránh được vấn đề này nhờ chuẩn hoá theo số mẫu và ngưỡng hiệu chỉnh.

### Chuẩn bị bảo vệ (con trỏ code)

- **NIS sau gating có thể lệch thấp vì sao?** Cổng χ² 99% loại các cặp có NIS lớn trước khi tính trung bình, nên phân phối còn lại bị cắt đuôi phải. Ngoài ra σ trong `NOISE_TUNED` lớn hơn nhiễu mô phỏng thật khoảng 1,1 lần (ví dụ LiDAR: 1,1 × 1,5 × (0,08 + 0,004 r) so với 1,5 × (0,08 + 0,004 r)), nên R hơi bi quan.
- **Thứ tự LiDAR và radar khi lag = 0:** xem mục A.
- **Đoạn chọn offset τ̂:** `estimate_time_offset` (TODO 5) quét τ ∈ {0; 0,05; …; 0,6}, lấy trung bình NIS/dof, chọn cực tiểu rồi tinh chỉnh bằng đỉnh parabol qua 3 điểm. Hàm được gọi từ `scaffold.run_fixed` khi `refine_tau = True`. Trong `diagnose`, τ là `dtau` (bình phương tối thiểu của ν theo g).
