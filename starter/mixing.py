"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            acc = float(np.mean(y[m]))
            conf = float(np.mean(p[m]))
            ece += (n_b / n) * abs(acc - conf)
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")

    B = float(len(real_y))
    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)

    n_real, n_syn = len(real_y), len(synth_y)
    w_real = np.full(n_real, (1.0 - alpha) * B / n_real, dtype=float)
    w_syn = np.full(n_syn, alpha * B / n_syn, dtype=float)

    Xm = np.vstack([np.asarray(real_X), np.asarray(synth_X)])
    ym = np.concatenate([np.asarray(real_y), np.asarray(synth_y)])
    wm = np.concatenate([w_real, w_syn])
    return Xm, ym, wm


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = rows[0]

    base_guard = float(base.get("day_clear_f1", base["day_clear_recall"]))
    min_allowed = base_guard - max_day_drop

    eligible, rejected = [], []
    for r in rows:
        guard = float(r.get("day_clear_f1", r["day_clear_recall"]))
        ok_guard = guard + 1e-12 >= min_allowed
        ok_recall = (float(r["day_clear_recall"]) + 1e-12
                     >= float(base["day_clear_recall"]) - max_day_drop)
        (eligible if ok_guard and ok_recall else rejected).append(r)

    best_nr = max(float(r["night_rain_recall"]) for r in eligible)
    tied = [r for r in eligible if abs(float(r["night_rain_recall"]) - best_nr) <= 1e-9]
    chosen = min(tied, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": float(min_allowed),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(chosen.get("day_clear_f1", chosen["day_clear_recall"])),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).ravel().astype(int)

    day = sl == 0
    night = sl == 3

    y_day, p_day = y[day], p[day]
    y_night, p_night = y[night], p[night]

    grid = np.round(np.arange(0.15, 0.85 + 1e-9, 0.05), 10)  # 15 mốc [0.15, 0.85]

    def fpr_at(t: float) -> float:
        pred = (p_day >= t).astype(int)
        fp = int(np.sum((y_day == 0) & (pred == 1)))
        tn = int(np.sum((y_day == 0) & (pred == 0)))
        denom = fp + tn
        return fp / denom if denom > 0 else 0.0

    def night_stats(t: float) -> tuple[float, float]:
        pred = (p_night >= t).astype(int)
        tp = int(np.sum((y_night == 1) & (pred == 1)))
        fp = int(np.sum((y_night == 0) & (pred == 1)))
        fn = int(np.sum((y_night == 1) & (pred == 0)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return f1, recall

    candidates = []
    for t in grid:
        fpr = fpr_at(t)
        f1, rec = night_stats(t)
        candidates.append({"t": float(t), "f1": f1, "rec": rec, "fpr": fpr})

    feasible = [c for c in candidates if c["fpr"] <= max_day_fpr]
    if feasible:
        pool = feasible
    else:
        best_fpr = min(c["fpr"] for c in candidates)
        pool = [c for c in candidates if abs(c["fpr"] - best_fpr) <= 1e-12]

    best_f1 = max(c["f1"] for c in pool)
    tied = [c for c in pool if abs(c["f1"] - best_f1) <= 1e-9]
    chosen = min(tied, key=lambda c: abs(c["t"] - 0.50))

    return {
        "threshold": chosen["t"],
        "night_rain_f1": chosen["f1"],
        "night_rain_recall": chosen["rec"],
        "day_clear_fpr": chosen["fpr"],
    }


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    raise NotImplementedError("TODO CP5: build_v2_recipe")
