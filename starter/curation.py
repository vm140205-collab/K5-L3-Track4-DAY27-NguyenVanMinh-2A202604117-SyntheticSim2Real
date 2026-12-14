"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if B.ndim == 1:
        B = B.reshape(1, -1)

    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)

    return (A / norm_a) @ (B / norm_b).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    val_embs = np.asarray(val_embs, dtype=float)
    if val_embs.ndim == 1 and val_embs.size > 0:
        val_embs = val_embs.reshape(1, -1)

    n = len(embs)
    final_keep_mask = np.zeros(n, dtype=bool)

    candidates = np.flatnonzero(candidate_mask)
    candidates_in = int(candidates.size)

    sim_to_val = (
        np.max(cosine_sim_matrix(embs[candidates], val_embs), axis=1)
        if val_embs.size > 0 and candidates.size > 0
        else np.full(candidates.size, -np.inf)
    )

    dropped_val_leak = 0
    dropped_duplicate = 0
    kept: list = []

    for pos, idx in zip(sim_to_val, candidates):
        if pos >= leak_thresh:
            dropped_val_leak += 1
            continue
        if kept:
            sims = cosine_sim_matrix(embs[kept], embs[idx][None, :])[:, 0]
            if float(np.max(sims)) >= dup_thresh:
                dropped_duplicate += 1
                continue
        final_keep_mask[idx] = True
        kept.append(idx)

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(final_keep_mask.sum()),
    }
    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    weights = np.asarray(weights, dtype=float).ravel()
    total = float(weights.sum())
    if weights.size == 0 or total <= 0:
        return 0.0
    return float(total ** 2 / np.sum(weights ** 2))


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels).ravel()
    v1_probs = np.asarray(v1_probs, dtype=float).ravel()
    keep_mask = np.asarray(keep_mask, dtype=bool)

    n = len(labels)
    selected_mask = np.zeros(n, dtype=bool)

    uncertainty = 1.0 - np.abs(2.0 * v1_probs - 1.0)

    candidates = np.flatnonzero(keep_mask)
    if candidates.size <= budget_k:
        selected_mask[candidates] = True
        return selected_mask

    pos = candidates[labels[candidates] == 1]
    neg = candidates[labels[candidates] == 0]

    pos = pos[np.lexsort((pos, -uncertainty[pos]))]
    neg = neg[np.lexsort((neg, -uncertainty[neg]))]

    q = int(math.floor(budget_k * min_class_ratio))
    chosen: list = []

    chosen.extend(pos[:q].tolist())
    chosen.extend(neg[:q].tolist())
    chosen_set = set(chosen)

    remaining = [int(i) for i in candidates if int(i) not in chosen_set]
    remaining.sort(key=lambda i: (-uncertainty[i], i))
    chosen.extend(remaining[: max(0, budget_k - len(chosen))])

    selected_mask[np.asarray(chosen, dtype=int)] = True
    return selected_mask
