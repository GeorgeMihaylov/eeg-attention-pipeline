#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
python "D:\PythonProjects\pythonProject\EEG_Analays\10_3_make_labels_all_fast.py" `
  --root "D:\PythonProjects\pythonProject\EEG_Analays" `
  --pm-glob "**\*pm*.csv" `
  --segments "build/segments.parquet" `
  --out-dir "build" `
  --asof-tolerance 5.0 `
  --n-classes 5 `
  --sample-per-file 20000 `
  --verbose

"""

"""
10_3_make_labels_all_fast.py
Автономная быстрая разметка EEG-сегментов по PM-CSV с бережным использованием памяти.
"""

import argparse
import gc
import re
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd


# --------------------------- Утилиты вывода ---------------------------

def pinfo(msg: str, verbose: bool = True):
    if verbose:
        print(msg, flush=True)


def progress(label: str, i: int, n: int):
    pct = 100.0 * (i / max(1, n))
    print(f"\r[{label}] {i}/{n} ({pct:.0f}%)", end="", flush=True)
    if i == n:
        print("", flush=True)


# --------------------------- Параметры PM-колонок ---------------------------

TARGET_PRIORITY = [
    "PM.Focus.Scaled",
    "PM.Engagement.Scaled",
    "PM.Excitement.Scaled",
    "PM.Stress.Scaled",
    "PM.Relaxation.Scaled",
]
TARGET_FALLBACK_CONTAINS = [
    "Focus.Scaled",
    "Engagement.Scaled",
    "Excitement.Scaled",
    "Stress.Scaled",
    "Relaxation.Scaled",
]
TIME_CANDIDATES = ["Timestamp", "t", "time", "Time", "TimeStamp"]


# --------------------------- Чтение/парсинг ---------------------------

SUBJ_RE = re.compile(r"([0-9a-fA-F]{8})")

def extract_subject_id(p: Path) -> Optional[str]:
    m = SUBJ_RE.search(str(p))
    return m.group(1).lower() if m else None


def guess_pm_columns(path: Path, sample_rows: int = 4000) -> Tuple[Optional[str], Optional[str], str, int, str]:
    seps = [',', ';']
    header_candidates = list(range(0, 16))
    chosen = (None, None, ',', 0, None)

    for sep in seps:
        for hdr in header_candidates:
            try:
                df = pd.read_csv(path, sep=sep, header=hdr, nrows=sample_rows, engine="c", low_memory=True)
            except Exception:
                continue
            cols = list(df.columns.astype(str))
            time_col = next((c for c in TIME_CANDIDATES if c in cols), None)

            target_col = None
            for t in TARGET_PRIORITY:
                if t in cols:
                    target_col = t
                    break
            if target_col is None:
                for tsub in TARGET_FALLBACK_CONTAINS:
                    cand = [c for c in cols if tsub in c]
                    if cand:
                        target_col = cand[0]
                        break

            if (time_col is not None) or (target_col is not None):
                return time_col, target_col, sep, hdr, None

            chosen = (time_col, target_col, sep, hdr, None)

    return chosen


def normalize_time_arr(t: np.ndarray) -> np.ndarray:
    if t.size == 0:
        return t.astype(np.float32)
    t0 = np.nanmin(t)
    if not np.isfinite(t0):
        return np.arange(len(t), dtype=np.float32)
    out = (t - t0).astype(np.float32)
    out[out < 0] = 0.0
    return out


def stream_pm_columns(
    path: Path,
    time_col: Optional[str],
    target_col: Optional[str],
    sep: str,
    header_idx: int,
    encoding: Optional[str],
    chunksize: int = 200_000,
) -> Tuple[np.ndarray, np.ndarray]:
    if target_col is None:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    def _read_with_decimal(decimal: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
        usecols = [target_col] if time_col is None else [time_col, target_col]
        t_parts: List[np.ndarray] = []
        v_parts: List[np.ndarray] = []
        base_index_offset = 0

        reader = pd.read_csv(
            path, sep=sep, header=header_idx, encoding=encoding,
            usecols=usecols, chunksize=chunksize, engine="c", low_memory=True,
            decimal=decimal if decimal else ".",
        )
        for chunk in reader:
            y = pd.to_numeric(chunk[target_col], errors="coerce").to_numpy(dtype=np.float32)
            if time_col is not None:
                t = pd.to_numeric(chunk[time_col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                t = (np.arange(len(chunk), dtype=np.float64) + base_index_offset)

            m = ~np.isnan(y)
            if m.any():
                v_parts.append(y[m].astype(np.float32, copy=False))
                t_parts.append(t[m].astype(np.float64, copy=False))
            base_index_offset += len(chunk)

        if not t_parts:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        t_arr = np.concatenate(t_parts, dtype=np.float64)
        v_arr = np.concatenate(v_parts, dtype=np.float32)
        return normalize_time_arr(t_arr), v_arr

    t_rel, v_arr = _read_with_decimal(decimal=None)
    if v_arr.size == 0:
        t_rel2, v_arr2 = _read_with_decimal(decimal=",")
        if v_arr2.size > v_arr.size:
            t_rel, v_arr = t_rel2, v_arr2

    return t_rel, v_arr


# --------------------------- Матчинг по времени ---------------------------

def nearest_match_values(seg_t: np.ndarray, pm_t: np.ndarray, pm_v: np.ndarray, tol: float) -> np.ndarray:
    if pm_t.size == 0 or seg_t.size == 0:
        return np.full(seg_t.shape, np.nan, dtype=np.float32)

    order = np.argsort(pm_t, kind="mergesort")
    pm_t_sorted = pm_t[order]
    pm_v_sorted = pm_v[order]

    idx = np.searchsorted(pm_t_sorted, seg_t, side="left")
    left_idx = np.clip(idx - 1, 0, pm_t_sorted.size - 1)
    right_idx = np.clip(idx,     0, pm_t_sorted.size - 1)

    left_dt = np.abs(seg_t - pm_t_sorted[left_idx])
    right_dt = np.abs(pm_t_sorted[right_idx] - seg_t)

    choose_right = right_dt < left_dt
    chosen_idx = np.where(choose_right, right_idx, left_idx)
    chosen_dt = np.minimum(left_dt, right_dt)

    out = pm_v_sorted[chosen_idx].astype(np.float32, copy=True)
    out[chosen_dt > tol] = np.nan
    return out


def best_time_shift(seg_t: np.ndarray, pm_t: np.ndarray, pm_v: np.ndarray,
                    tol: float, max_abs_shift: int, step: float) -> float:
    if max_abs_shift <= 0 or pm_t.size == 0 or seg_t.size == 0:
        return 0.0
    shifts = np.arange(-float(max_abs_shift), float(max_abs_shift) + 1e-9, float(step), dtype=np.float32)
    best_shift = 0.0
    best_hits = -1

    order = np.argsort(pm_t, kind="mergesort")
    pm_t_sorted = pm_t[order]

    for s in shifts:
        idx = np.searchsorted(pm_t_sorted, seg_t + s, side="left")
        left_idx = np.clip(idx - 1, 0, pm_t_sorted.size - 1)
        right_idx = np.clip(idx,     0, pm_t_sorted.size - 1)

        left_dt = np.abs((seg_t + s) - pm_t_sorted[left_idx])
        right_dt = np.abs(pm_t_sorted[right_idx] - (seg_t + s))

        chosen_dt = np.minimum(left_dt, right_dt)
        hits = int(np.sum(chosen_dt <= tol))
        if hits > best_hits:
            best_hits = hits
            best_shift = float(s)
    return best_shift


# --------------------------- Главная логика ---------------------------

def main():
    p = argparse.ArgumentParser(description="Быстрая разметка EEG-сегментов по PM-CSV (quantiles, 5 классов)")
    p.add_argument("--root", required=True, help="Корень проекта")
    p.add_argument("--pm-glob", required=True, help="Glob-шаблон для PM-CSV (относительно root или абсолютный)")
    p.add_argument("--segments", default="build/segments.parquet", help="Путь к segments.parquet")
    p.add_argument("--out-dir", default="build", help="Каталог для вывода")
    p.add_argument("--asof-tolerance", type=float, default=1.0, help="Допуск по времени (сек) для nearest-match")
    p.add_argument("--n-classes", type=int, default=5, help="Число классов (квантили)")
    p.add_argument("--sample-per-file", type=int, default=20000, help="Сэмпл-лимит при первичном чтении CSV")
    p.add_argument("--auto-shift-seconds", type=int, default=0, help="Если >0, подбор оптимального сдвига PM во времени в диапазоне ±N сек")
    p.add_argument("--auto-shift-step", type=float, default=2.0, help="Шаг перебора сдвига (сек)")
    p.add_argument("--verbose", action="store_true", help="Подробный вывод")

    args = p.parse_args()
    root = Path(args.root)
    out_dir = (root / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- SEGMENTS ----
    seg_path = (root / args.segments) if not Path(args.segments).is_absolute() else Path(args.segments)
    seg = pd.read_parquet(seg_path)
    if "subject_id" not in seg.columns or "t_center" not in seg.columns:
        raise RuntimeError("В segments.parquet должны быть колонки 'subject_id' и 't_center'.")
    seg = seg[["subject_id", "t_center"]].copy()
    seg["subject_id"] = seg["subject_id"].astype(str).str.lower()
    seg = seg.sort_values(["subject_id", "t_center"]).reset_index(drop=True)
    subjects = seg["subject_id"].unique().tolist()

    pinfo(f"[SEG] shape=({len(seg)}, 2)  t_center range={seg['t_center'].min():.3f}..{seg['t_center'].max():.3f}  subjects={len(subjects)}", True)

    # ---- PM FILES ----
    pm_glob_pat = args.pm_glob
    if Path(pm_glob_pat).is_absolute():
        pm_candidates = list(Path(pm_glob_pat).parent.glob(Path(pm_glob_pat).name))
    else:
        pm_candidates = list(root.glob(pm_glob_pat))

    pm_by_subject: Dict[str, List[Path]] = {}
    for pth in pm_candidates:
        sid = extract_subject_id(pth)
        if sid and sid in subjects:
            pm_by_subject.setdefault(sid, []).append(pth)

    pm_matched_files = sum(len(v) for v in pm_by_subject.values())
    pinfo(f"[PM] files matched (filtered by segments): {pm_matched_files}", True)

    # ---- ФАЗА 1: скан ----
    subj_pm_data: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[str]]] = {}
    all_subjects = list(pm_by_subject.keys())
    n1 = len(all_subjects)
    for i, sid in enumerate(all_subjects, 1):
        progress("PHASE 1 (scan)", i, n1)
        files = sorted(pm_by_subject.get(sid, []))
        pm_t_parts: List[np.ndarray] = []
        pm_v_parts: List[np.ndarray] = []
        chosen_col: Optional[str] = None

        for f in files:
            time_col, target_col, sep, header_idx, enc = guess_pm_columns(f, sample_rows=min(4000, args.sample_per_file))
            if target_col is None:
                try:
                    df_head = pd.read_csv(f, sep=sep, header=header_idx, nrows=2000, engine="c", low_memory=True)
                    cols = df_head.columns.astype(str)
                    for pr in TARGET_PRIORITY:
                        if pr in cols:
                            target_col = pr
                            break
                    if target_col is None:
                        for tsub in TARGET_FALLBACK_CONTAINS:
                            cand = [c for c in cols if tsub in c]
                            if cand:
                                target_col = cand[0]
                                break
                except Exception:
                    target_col = None

            if (time_col is None) and (target_col is None):
                continue

            t_rel, v = stream_pm_columns(
                f, time_col=time_col, target_col=target_col,
                sep=sep, header_idx=header_idx, encoding=enc,
                chunksize=max(100_000, args.sample_per_file)
            )

            if v.size == 0:
                continue

            pm_t_parts.append(t_rel)
            pm_v_parts.append(v)
            if chosen_col is None and target_col is not None:
                chosen_col = target_col

            if sum(arr.size for arr in pm_v_parts) > 2_000_000:
                gc.collect()

        if pm_v_parts:
            pm_t = np.concatenate(pm_t_parts, dtype=np.float32)
            pm_v = np.concatenate(pm_v_parts, dtype=np.float32)
        else:
            pm_t = np.array([], dtype=np.float32)
            pm_v = np.array([], dtype=np.float32)

        subj_pm_data[sid] = (pm_t, pm_v, chosen_col)

    # ---- ФАЗА 2: матчинг + разметка ----
    labeled_rows: List[pd.DataFrame] = []
    skip_details: List[str] = []
    n2 = len(subjects)
    for i, sid in enumerate(subjects, 1):
        progress("PHASE 2 (match+label)", i, n2)
        seg_sub = seg.loc[seg["subject_id"] == sid, ["t_center"]].to_numpy(dtype=np.float32).ravel()
        pm_t, pm_v, colname = subj_pm_data.get(sid, (np.array([], dtype=np.float32), np.array([], dtype=np.float32), None))

        if pm_v.size == 0 or np.isfinite(pm_v).sum() < 10:
            if sid in pm_by_subject:
                skip_details.append(f"  - {sid}: недостаточно числовых значений в PM")
            else:
                skip_details.append(f"  - {sid}: PM отсутствует")
            continue

        if args.auto_shift_seconds > 0:
            shift = best_time_shift(seg_sub, pm_t, pm_v, tol=float(args.asof_tolerance),
                                    max_abs_shift=int(args.auto_shift_seconds), step=float(args.auto_shift_step))
            if shift != 0.0 and args.verbose:
                pinfo(f"[AUTO-SHIFT] subject {sid}: best shift = {shift:+.1f}s")
            if shift != 0.0:
                pm_t = (pm_t + np.float32(shift)).astype(np.float32, copy=False)

        matched = nearest_match_values(seg_sub, pm_t, pm_v, tol=float(args.asof_tolerance))
        df_lab = pd.DataFrame({
            "subject_id": sid,
            "t_center": seg_sub,
            "pm_value": matched
        })
        labeled_rows.append(df_lab)

    labels_df = pd.concat(labeled_rows, ignore_index=True) if labeled_rows else pd.DataFrame(columns=["subject_id","t_center","pm_value"])

    valid_mask = np.isfinite(labels_df["pm_value"].to_numpy(dtype=np.float32))
    n_valid = int(valid_mask.sum())
    n_total = int(labels_df.shape[0])

    # ---- Квантили и классы (ИСПРАВЛЕНО) ----
    n_classes = int(args.n_classes)
    if n_valid >= max(n_classes * 20, 100):
        vals_valid = labels_df.loc[valid_mask, "pm_value"].astype(np.float32).to_numpy(copy=False)
        qs = np.linspace(0, 1, n_classes + 1)
        bins = np.quantile(vals_valid, qs)

        eps = np.finfo(np.float32).eps
        for j in range(1, len(bins)):
            if bins[j] <= bins[j - 1]:
                bins[j] = bins[j - 1] + eps

        cls = np.full(labels_df.shape[0], -1, dtype=np.int16)
        # считаем ТОЛЬКО для валидных:
        cls_valid = np.digitize(vals_valid, bins[1:-1], right=False).astype(np.int16)
        cls[valid_mask] = cls_valid
        labels_df["label"] = cls
        quantile_bins = bins
    else:
        labels_df["label"] = -1
        quantile_bins = None

    # ---- Сохранение ----
    labels_out = out_dir / "labels.parquet"
    labels_df.to_parquet(labels_out, index=False)

    seg_full = pd.read_parquet(seg_path)
    dataset = seg_full.merge(labels_df[["subject_id", "t_center", "pm_value", "label"]],
                             on=["subject_id", "t_center"], how="left")
    dataset_out = out_dir / "dataset_labeled.parquet"
    dataset.to_parquet(dataset_out, index=False)

    # LOSO-сплиты
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    subjects_all = seg["subject_id"].unique().tolist()
    for sid in subjects_all:
        test_mask = (dataset["subject_id"].astype(str).str.lower() == sid)
        test_idx = np.where(test_mask.to_numpy())[0]
        train_idx = np.where(~test_mask.to_numpy())[0]
        pd.Series(test_idx, dtype=np.int64).to_csv(splits_dir / f"test_{sid}.csv", index=False, header=False)
        pd.Series(train_idx, dtype=np.int64).to_csv(splits_dir / f"train_{sid}.csv", index=False, header=False)

    # ---- Итоговый отчёт ----
    print("\nBuild summary")
    print("============")
    print(f"Segments total: {len(seg)}")
    print(f"Subjects in segments: {len(subjects_all)}")
    print(f"PM subjects loaded: {sum(1 for s in subjects_all if np.isfinite(subj_pm_data.get(s, (np.array([]),np.array([]),None))[1]).sum() >= 10)}")
    if skip_details:
        print("Skipped (no numeric/too few values):")
        for line in skip_details[:12]:
            print(line)
        if len(skip_details) > 12:
            print(f"  ... and {len(skip_details)-12} more")
    print(f"Labeled rows: {n_valid} / {n_total}")
    if quantile_bins is not None:
        print("Quantile bins:", np.round(quantile_bins, 6))
    else:
        print("Quantile bins: [not computed] (слишком мало валидных значений)")
    print("Outputs:", str(out_dir))
    print("  - labels.parquet")
    print("  - dataset_labeled.parquet")
    print("  - splits/* (LOSO)")


if __name__ == "__main__":
    main()
