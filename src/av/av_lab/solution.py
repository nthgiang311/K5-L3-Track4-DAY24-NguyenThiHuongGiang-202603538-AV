"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.eye(4)
    F[0, 2] = F[1, 3] = float(dt)
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    q = float(sigma_a) ** 2
    dt = float(dt)
    blk = q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]])
    Q = np.zeros((4, 4))
    for ax in (0, 1):
        idx = np.ix_([ax, ax + 2], [ax, ax + 2])
        Q[idx] = blk
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x4 = np.asarray(x4, float)
    ex, ey, eyaw, evx, evy = (float(v) for v in ego[:5])
    dx, dy = x4[0] - ex, x4[1] - ey
    r = math.hypot(dx, dy)
    b = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    rr = ((x4[2] - evx) * dx + (x4[3] - evy) * dy) / max(r, 1e-9)
    return np.array([r, b, rr][:m], float)
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x4 = np.asarray(x4, float)
    ex, ey, _, evx, evy = (float(v) for v in ego[:5])
    dx, dy = x4[0] - ex, x4[1] - ey
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    H = np.zeros((m, 4))
    H[0, 0], H[0, 1] = dx / r, dy / r
    H[1, 0], H[1, 1] = -dy / r2, dx / r2
    if m >= 3:
        dvx, dvy = x4[2] - evx, x4[3] - evy
        rr = (dvx * dx + dvy * dy) / r
        H[2, 0] = (dvx - rr * dx / r) / r
        H[2, 1] = (dvy - rr * dy / r) / r
        H[2, 2], H[2, 3] = dx / r, dy / r
    return H
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, float)
    P = np.asarray(P, float)
    H = np.asarray(H, float)
    R = np.asarray(R, float)
    nu = np.asarray(z, float) - np.asarray(z_hat, float)
    if angle_index is not None:
        nu = nu.copy()
        nu[angle_index] = wrap_angle(nu[angle_index])
    S = H @ P @ H.T + R
    S = 0.5 * (S + S.T)
    K = np.linalg.solve(S, H @ P).T  # = P Hᵀ S⁻¹ (S, P đối xứng)
    x_new = x + K @ nu
    A = np.eye(len(x)) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, float).reshape(-1)
    return float(nu @ np.linalg.solve(np.asarray(S, float), nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    v = np.asarray(nis, float).reshape(-1)
    v = v[np.isfinite(v)]
    lo, hi = chi2_ppf(alpha / 2.0, dof), chi2_ppf(1.0 - alpha / 2.0, dof)
    n = int(len(v))
    mean = float(v.mean()) if n else float("nan")
    frac = float(np.mean((v >= lo) & (v <= hi))) if n else float("nan")
    return {"mean": mean, "mean_per_dof": mean / dof if n else float("nan"), "lo": float(lo), "hi": float(hi),
            "frac_inside": frac, "n": n}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, float).reshape(-1)
    e = e[np.isfinite(e)]
    N = len(e)
    rho = np.zeros(max_lag)
    if N > 1:
        e = e - e.mean()
        den = float(e @ e)
        if den > 0:
            for k in range(1, max_lag + 1):
                if k < N:
                    rho[k - 1] = float(e[:-k] @ e[k:]) / den
    bound = 1.96 / math.sqrt(max(N, 1))
    n_out = int(np.sum(np.abs(rho) > bound))
    return {"rho": rho, "bound": float(bound), "n_outside": n_out,
            "white": bool(n_out < math.ceil(0.2 * max_lag))}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    c = np.asarray(cost, float)
    if c.ndim != 2:
        c = c.reshape(0, 0)
    nt, nm = c.shape
    if nt == 0 or nm == 0:
        return [], list(range(nt)), list(range(nm))
    ok = np.isfinite(c) & (c <= gate)
    # Cặp ngoài gate đều mang cùng một chi phí rất lớn, nên không cặp nào "kéo" lời giải về phía nó.
    big = 1e6 * (1.0 + float(np.abs(c[ok]).max()) if ok.any() else 1.0)
    rows, cols = hungarian_numpy(np.where(ok, c, big))
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if ok[i, j]]
    mt = {i for i, _ in pairs}
    mm = {j for _, j in pairs}
    return pairs, [i for i in range(nt) if i not in mt], [j for j in range(nm) if j not in mm]
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus = np.round(np.arange(13) * 0.05, 10) if taus is None else np.asarray(taus, float)
    score = []
    for tau in taus:
        v = np.asarray(run(float(tau)), float).reshape(-1)
        v = v[np.isfinite(v)]
        score.append(float(np.mean(v)) if len(v) else float("inf"))
    score = np.asarray(score, float)
    i = int(np.argmin(score))
    tau_hat = float(taus[i])
    if 0 < i < len(taus) - 1 and np.all(np.isfinite(score[i - 1:i + 2])):
        s0, s1, s2 = score[i - 1], score[i], score[i + 1]
        den = s0 - 2.0 * s1 + s2
        if den > 0:
            step = 0.5 * (taus[i + 1] - taus[i - 1])
            off = 0.5 * (s0 - s2) / den
            tau_hat = float(taus[i] + np.clip(off, -1.0, 1.0) * step)
    return {"tau": tau_hat, "taus": taus, "score": score}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    t = np.asarray(times, float).reshape(-1, 1)
    return x4[None, :2] + t * x4[None, 2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, float).reshape(-1, 2)
    n = int(round(window / dt))
    if n < 1 or len(v) < n + 1:
        return 0.0
    a, b = v[-1 - n], v[-1]
    if math.hypot(*a) < 1.0 or math.hypot(*b) < 1.0:
        return 0.0
    dyaw = float(wrap_angle(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])))
    return dyaw / (n * dt)
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    v = math.hypot(x4[2], x4[3])
    yaw0 = math.atan2(x4[3], x4[2])
    out = np.zeros((len(times), 2))
    for k, T in enumerate(np.asarray(times, float)):
        n = max(1, int(math.ceil(T / 0.05 - 1e-9)))
        h = T / n
        mid = (np.arange(n) + 0.5) * h
        if math.isinf(tau):
            yaw = yaw0 + omega * mid
        else:
            yaw = yaw0 + omega * tau * (1.0 - np.exp(-mid / tau))
        out[k] = x4[:2] + v * h * np.array([np.cos(yaw).sum(), np.sin(yaw).sum()])
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x4 = np.asarray(x4, float)
    t = np.asarray(times, float)
    s0, d0, ryaw = road.project(float(x4[0]), float(x4[1]))
    c, s = math.cos(ryaw), math.sin(ryaw)
    vs = x4[2] * c + x4[3] * s
    vd = -x4[2] * s + x4[3] * c
    lane = int(road.lane_index(d0))

    def path(target, T):
        u = np.minimum(t / T, 1.0)
        d = d0 + (target - d0) * u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
        px, py, _ = road.to_xy(s0 + vs * t, d)
        return np.stack([px, py], axis=1)

    keep = path(float(road.lane_d(lane)), 2.0)
    modes = [keep]
    exists = [True]
    for nb in (lane + 1, lane - 1):
        if 0 <= nb < road.lanes:
            modes.append(path(float(road.lane_d(nb)), t_change))
            exists.append(True)
        else:
            modes.append(keep.copy())
            exists.append(False)
    mu = np.array([0.0, v_lat, -v_lat])
    like = np.exp(-0.5 * ((vd - mu) / sigma_vd) ** 2)
    p = np.asarray(prior, float) * like * np.asarray(exists, float)
    if p.sum() <= 0:  # vd quá xa mọi mode: giữ prior cho các làn có thật
        p = np.asarray(prior, float) * np.asarray(exists, float)
    return np.stack(modes), p / p.sum()
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, float)
    prob = np.asarray(prob, float)
    gt = np.asarray(gt, float)
    fde = np.linalg.norm(modes[:, -1] - gt[None, -1], axis=1)
    best = int(np.argmin(fde))
    return {"min_fde": float(fde[best]), "best": best,
            "brier_min_fde": float(fde[best] + (1.0 - prob[best]) ** 2)}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    # Ngưỡng báo động giả của GLR, chỉnh trên seed tuning + seed dev tự sinh (không dùng eval): trên 15 seed sạch
    # GLR lớn nhất là 69 (bias) và 34 (latency); trên 29 seed có lỗi GLR nhỏ nhất là 557 và 508. Ngưỡng nằm giữa,
    # cách hai phía ≥ 2 lần.
    thr = {"bias": 150.0, "latency": 100.0}
    gap_s = 1.0  # trên seed sạch khoảng trống time stamp lớn nhất ≤ 0,4 s; cửa sổ dropout dài 2,2–3 s
    min_seg, t_min = 20, 2.0          # mỗi đoạn trước/sau onset ≥ 20 mẫu; bỏ 2 s khởi động track
    med_chi2 = {1: 0.455, 2: 1.386, 3: 2.366}  # trung vị χ²(m): misfit "bền" không bị outlier kéo
    cands = []

    # 1. dropout: khoảng trống > 1 s trong luồng time stamp của một cảm biến (lỗi duy nhất tạo được khoảng trống)
    t_all, s_all = np.asarray(meas["t"], float), np.asarray(meas["sensor"])
    for code in range(3):
        ts = np.unique(t_all[s_all == code])
        if len(ts) < 3:
            continue
        d = np.diff(ts)
        big = np.nonzero(d > gap_s)[0]
        if len(big):
            period = float(np.median(d))
            k = int(big[0])
            cands.append({"sensor": names[code], "type": "dropout", "code": code, "onset": float(ts[k] + period),
                          "score": float(d.max() / gap_s), "estimate": None, "rank": float("inf"),
                          "bic": float("inf")})

    # 2. bias (GLR hai mẫu: đoạn sau onset so với đoạn trước) và latency (GLR một mẫu), trên innovation bỏ-một-cảm-biến
    for code, r in (rows or {}).items():
        code = int(code)
        t = np.asarray(r["t"], float)
        nu, sd, g = (np.asarray(r[k], float) for k in ("nu", "sd", "g"))
        zh = np.asarray(r.get("z_hat", np.zeros_like(nu)), float)
        ok = np.isfinite(t) & np.all(np.isfinite(nu), 1) & np.all(np.isfinite(g), 1) & np.all(sd > 0, 1)
        t, nu, sd, g, zh = t[ok], nu[ok], sd[ok], g[ok], zh[ok]
        n, m = nu.shape[0], nu.shape[1] if nu.ndim == 2 else 0
        if n < 2 * min_seg or m == 0:
            continue
        idx = np.arange(n)
        valid = (idx >= min_seg) & (n - idx >= min_seg) & (t >= t_min)
        if not valid.any():
            continue

        def split(a):
            """Tổng tiền tố (trước i) và hậu tố (từ i) cho mọi điểm cắt i."""
            c = np.cumsum(a, axis=0)
            pre = np.concatenate([np.zeros_like(a[:1]), c[:-1]])
            return pre, c[-1] - pre

        # Mô hình bias theo vật lý cảm biến: LiDAR lệch hằng (x, y) hệ ego; radar lệch hằng (r, bearing, rr);
        # camera đơn mắt sai tỉ lệ range (nu_r ≈ (scale−1)·r̂) và lệch hằng bearing.
        X = np.ones_like(nu)
        if code == 2:
            X[:, 0] = zh[:, 0]
        Ap, As = split(nu * X / sd ** 2)
        Bp, Bs = split(X * X / sd ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            shift = As / Bs - Ap / Bp
            G_bias = np.sum(shift ** 2 / (1.0 / Bs + 1.0 / Bp), axis=1)
        G_bias = np.where(valid & np.isfinite(G_bias), G_bias, -1.0)
        # Latency: dữ liệu cũ tau giây ≈ z_hat + tau·g, nên nu ≈ tau·g (một tham số chung cho mọi thành phần).
        # GLR một mẫu (đoạn sau so với tau = 0): cảm biến lành không có trễ thêm theo định nghĩa, còn đoạn trước
        # onset chứa rất ít thông tin về tau (Σg²/sd² nhỏ) nên phép so hai mẫu làm mất phần lớn độ nhạy.
        _, as_ = split(np.sum(nu * g / sd ** 2, axis=1))
        _, bs = split(np.sum(g * g / sd ** 2, axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            dtau = as_ / bs
            G_lat = as_ ** 2 / bs
        G_lat = np.where(valid & np.isfinite(G_lat) & (dtau > 0.1) & (dtau < 1.0), G_lat, -1.0)

        for typ, G in (("bias", G_bias), ("latency", G_lat)):
            i = int(np.argmax(G))
            if G[i] <= 0:
                continue
            score = float(G[i] / thr[typ])
            if score <= 1.0:
                continue
            sl = slice(i, n)
            if typ == "bias":
                fit = As[i] / Bs[i]
                res = (nu[sl] - fit * X[sl]) / sd[sl]
                b3 = np.zeros(3)
                b3[:m] = shift[i]
                scale = 1.0
                if code == 2:
                    scale, b3[0] = float(1.0 + shift[i, 0]), 0.0
                est = {"bias": [float(v) for v in b3], "scale": scale}
            else:
                res = (nu[sl] - dtau[i] * g[sl]) / sd[sl]
                est = float(dtau[i])
            misfit = float(np.median(np.sum(res ** 2, axis=1)) / med_chi2.get(m, m))
            # Quy lỗi: cảm biến lỗi thật có innovation (so với track dựng từ hai cảm biến lành) được mô hình lỗi
            # của chính nó giải thích (misfit ≈ 1) với hiệu ứng lớn trên mỗi mẫu; cảm biến "vạ lây" thì không.
            rank = float(G[i] / (n - i) / max(misfit, 1.0) ** 2)
            k_par = m if typ == "bias" else 1
            cands.append({"sensor": names[code], "type": typ, "code": code, "onset": float(t[i]), "score": score,
                          "estimate": est, "rank": rank, "misfit": misfit, "n": int(n - i),
                          "bic": float(G[i] - k_par * math.log(n - i))})

    if not cands:
        return {"sensor": None, "type": None, "onset": None, "score": 0, "code": None, "estimate": None,
                "candidates": []}
    # Loại lỗi trong MỘT cảm biến: cả hai GLR đều là 2·log tỉ số hợp lý, nên so trực tiếp sau khi phạt số tham
    # số kiểu BIC (bias: m tham số, latency: 1). Cảm biến lỗi: so "rank" của giả thuyết tốt nhất mỗi cảm biến
    # (dropout luôn đứng đầu: chỉ dropout tạo được khoảng trống time stamp).
    best = {}
    for c in cands:
        cur = best.get(c["code"])
        if c["type"] == "dropout" or cur is None or (cur["type"] != "dropout" and c["bic"] > cur["bic"]):
            best[c["code"]] = c
    order = sorted(best, key=lambda k: best[k]["rank"], reverse=True)
    cands = [c for k in order for c in sorted((c for c in cands if c["code"] == k),
                                               key=lambda c: (c is best[k], c["score"]), reverse=True)]
    top = cands[0]
    return {"sensor": top["sensor"], "type": top["type"], "onset": top["onset"], "score": top["score"],
            "code": top["code"], "estimate": top["estimate"], "candidates": cands}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    Ia, Ib = np.linalg.inv(np.asarray(Pa, float)), np.linalg.inv(np.asarray(Pb, float))
    best = None
    for w in np.linspace(0.0, 1.0, n_grid):
        P = np.linalg.inv(w * Ia + (1.0 - w) * Ib)
        tr = float(np.trace(P))
        if best is None or tr < best[0] - 1e-15:
            best = (tr, w, P)
    _, w, P = best
    x = P @ (w * Ia @ xa + (1.0 - w) * Ib @ xb)
    return x, 0.5 * (P + P.T), float(w)
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    t_late, sensor, z, ego = scan
    if not history or t_late >= history[-1][0]:
        raise ValueError("phép đo không đến muộn so với lịch sử: xử lý như bình thường")
    # mục đầu tiên có t > t_late: snapshot của nó là trạng thái tracker ngay trước thời điểm cần chèn
    k = next(i for i, h in enumerate(history) if h[0] > t_late)
    tracker = copy.deepcopy(history[k][4])
    replay = [(t_late, sensor, z, ego)] + [h[:4] for h in history[k:]]
    new_history = list(history[:k])
    for (t, sen, zz, eg) in replay:
        new_history.append((t, sen, zz, eg, copy.deepcopy(tracker)))
        tracker.predict(t)
        tracker.update(sen, t, zz, eg)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    s = np.asarray(s, float).reshape(-1)
    g = np.zeros(len(s))
    prev, alarm = 0.0, None
    for k, v in enumerate(s):
        prev = max(0.0, prev + (v if np.isfinite(v) else 0.0) - nu)
        g[k] = prev
        if alarm is None and prev > h:
            alarm = k
    return g, alarm
    # END BONUS
