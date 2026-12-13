"""Pure metric helpers for Stage 2 ALPR technical evidence (no I/O, no side effects)."""

from __future__ import annotations

import math
from collections import Counter


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def levenshtein_ops(ref: str, hyp: str) -> tuple[int, int, int, list[tuple[str, str]]]:
    """Return (substitutions, insertions, deletions, sub_pairs) between ref and hyp."""
    m, n = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0)] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = (i, 0, 0, i)
    for j in range(1, n + 1):
        dp[0][j] = (j, 0, j, 0)
    for i in range(1, m + 1):
        rc = ref[i - 1]
        for j in range(1, n + 1):
            hc = hyp[j - 1]
            if rc == hc:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                s_c, s_s, s_i, s_d = dp[i - 1][j - 1]
                i_c, i_s, i_i, i_d = dp[i][j - 1]
                d_c, d_s, d_i, d_d = dp[i - 1][j]
                dp[i][j] = min(
                    (s_c + 1, s_s + 1, s_i, s_d),
                    (i_c + 1, i_s, i_i + 1, i_d),
                    (d_c + 1, d_s, d_i, d_d + 1),
                )
    # Backtrack substitution pairs
    pairs: list[tuple[str, str]] = []
    i, j = m, n
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif dp[i][j][0] == dp[i - 1][j - 1][0] + 1 and dp[i][j][1] == dp[i - 1][j - 1][1] + 1:
            pairs.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif dp[i][j][0] == dp[i][j - 1][0] + 1 and dp[i][j][2] == dp[i][j - 1][2] + 1:
            j -= 1
        else:
            i -= 1
    _, subs, ins, dels = dp[m][n]
    return subs, ins, dels, pairs


def summarize_ocr_char_metrics(pairs: list[tuple[str, str, str, str]]) -> dict:
    """Summarize strict/normalized exact match, CER, S/I/D rates, and top confusions.

    Each item is (gt_raw, pred_raw, gt_norm, pred_norm).
    """
    n = len(pairs)
    strict_ok = norm_ok = 0
    tot_chars = tot_sub = tot_ins = tot_del = 0
    confusions: Counter[tuple[str, str]] = Counter()
    for gt_raw, pred_raw, gt_norm, pred_norm in pairs:
        if gt_raw == pred_raw:
            strict_ok += 1
        if gt_norm == pred_norm:
            norm_ok += 1
        tot_chars += len(gt_norm)
        s, ins, d, sp = levenshtein_ops(gt_norm, pred_norm)
        tot_sub += s
        tot_ins += ins
        tot_del += d
        confusions.update(sp)
    edits = tot_sub + tot_ins + tot_del
    denom = max(tot_chars, 1)
    return {
        "n": n,
        "strict_exact_count": strict_ok,
        "strict_exact_pct": round(strict_ok / max(n, 1) * 100.0, 2),
        "normalized_exact_count": norm_ok,
        "normalized_exact_pct": round(norm_ok / max(n, 1) * 100.0, 2),
        "normalized_wilson_95": wilson_ci_95(norm_ok, n),
        "total_gt_chars": tot_chars,
        "cer_pct": round(edits / denom * 100.0, 3),
        "char_accuracy_pct": round(max(0.0, 1.0 - edits / denom) * 100.0, 3),
        "substitution_rate_pct": round(tot_sub / denom * 100.0, 3),
        "insertion_rate_pct": round(tot_ins / denom * 100.0, 3),
        "deletion_rate_pct": round(tot_del / denom * 100.0, 3),
        "top_confusions": [{"gt": g, "pred": p, "count": c} for (g, p), c in confusions.most_common(10)],
    }


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def match_detections(
    preds: list[tuple[float, tuple[float, float, float, float]]],
    gts: list[tuple[float, float, float, float]],
    iou_thresh: float = 0.50,
) -> tuple[int, int, int, list[float]]:
    """Greedy confidence-sorted IoU matching. Returns (tp, fp, fn, matched_ious)."""
    matched_gt: set[int] = set()
    tp = fp = 0
    ious: list[float] = []
    for _, pbox in sorted(preds, key=lambda x: x[0], reverse=True):
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            if j in matched_gt:
                continue
            v = bbox_iou(pbox, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh and best_j >= 0:
            matched_gt.add(best_j)
            tp += 1
            ious.append(best_iou)
        else:
            fp += 1
    return tp, fp, len(gts) - len(matched_gt), ious


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(pct / 100.0 * len(sorted_vals)))
    return round(sorted_vals[idx], 2)
