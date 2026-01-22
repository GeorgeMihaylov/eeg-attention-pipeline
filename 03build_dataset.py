#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EEG Dataset Builder — segments + features + PM labels + POW/ANN + LOSO splits
=============================================================================
- Сканирует проект по glob-паттернам для EEG/PM/POW/Annotations CSV.
- Нормализует время, режет на окна (по умолчанию 2 с).
- Считает базовые признаки EEG (включено по умолчанию).
- Присэмпливает POW/Annotations по центрам окон.
- Генерирует метки из PM (quantiles|fixed|none).
- Сохраняет объединённые файлы и делает LOSO-разбиение (по умолчанию включено).
- Parquet в приоритете; при отсутствии движка — CSV-фоллбек.
- Совместим с NumPy 1.x и 2.x.

Примеры:
# 1) Только EEG (фичи по умолчанию включены), без меток
python 9_12.py ^
  --root "D:\\PythonProjects\\pythonProject\\EEG_Analays" ^
  --eeg-glob "**\\*_eeg.csv" ^
  --out-dir "D:\\PythonProjects\\pythonProject\\EEG_Analays\\build" ^
  --verbose

# 2) С метками из PM (5 квантильных классов по первой числовой PM-колонке)
python 9_12.py ^
  --root "D:\\PythonProjects\\pythonProject\\EEG_Analays" ^
  --eeg-glob "**\\*_eeg.csv" ^
  --pm-glob  "**\\*pm*.csv" ^
  --labeling quantiles --n-classes 5 ^
  --out-dir "D:\\PythonProjects\\pythonProject\\EEG_Analays\\build" ^
  --verbose
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch

# --- безопасный импорт trapezoid (NumPy 2.0+), иначе SciPy fallback, иначе trapz ---
try:
    from numpy import trapezoid as _trapezoid
except Exception:
    try:
        from scipy.integrate import trapezoid as _trapezoid  # type: ignore
    except Exception:
        def _trapezoid(y, x):
            return float(np.trapz(y, x))


# =============================================================================
# I/O helpers (Parquet with CSV fallback)
# =============================================================================
def _can_write_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        try:
            import fastparquet  # noqa: F401
            return True
        except Exception:
            return False


def save_table(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    if ext == ".parquet":
        if _can_write_parquet():
            df.to_parquet(out_path, index=False)
        else:
            csv_path = out_path.with_suffix(".csv")
            df.to_csv(csv_path, index=False)
            print(f"[WARN] Parquet engine not found. Saved CSV fallback: {csv_path}")
    elif ext == ".csv":
        df.to_csv(out_path, index=False)
    else:
        if _can_write_parquet():
            df.to_parquet(out_path.with_suffix(".parquet"), index=False)
        else:
            df.to_csv(out_path.with_suffix(".csv"), index=False)


# =============================================================================
# Robust CSV reading & time standardization
# =============================================================================
def _safe_read_csv(p: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-16", "utf-16-le", "cp1251", "cp1252"]
    seps = [",", ";", "\t"]
    last_err = None
    for enc in encodings:
        for sep in seps:
            try:
                # устойчивое чтение (без DtypeWarning на смешанных типах)
                df = pd.read_csv(p, sep=sep, encoding=enc, low_memory=False)
                if not df.empty:
                    return df
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(f"Failed to read CSV {p}: {last_err}")


def _standardize_time(
    df: pd.DataFrame,
    time_col_candidates=(
        "t", "timestamp", "time", "utc_time", "datetime", "sample_time",
        "ts", "ms", "sec", "seconds"
    )
) -> pd.DataFrame:
    """
    Возвращает копию с монотонной колонкой 't' (секунды, float).
    Если исходная шкала плохая (не монотонна/нулевой span) — синтетическая шкала @256 Гц.
    """
    df = df.copy()

    def _to_sec_series(s: pd.Series) -> Optional[pd.Series]:
        if np.issubdtype(s.dtype, np.number):
            arr = pd.to_numeric(s, errors='coerce').astype(float).to_numpy()
            if np.isnan(arr).all():
                return None
            med = np.nanmedian(arr)
            if med > 1e12:      # ns
                arr = arr / 1e9
            elif med > 1e9:     # µs
                arr = arr / 1e6
            elif med > 1e7:     # ms
                arr = arr / 1e3
            return pd.Series(arr)
        dt = pd.to_datetime(s, errors='coerce', utc=True)
        if not dt.isna().all():
            return pd.Series((dt.view('int64') / 1e9).astype(float))
        return None

    def _is_bad_time(sec: pd.Series) -> bool:
        if sec is None or sec.isna().all():
            return True
        arr = sec.to_numpy()
        if not np.all(np.isfinite(arr)):
            return True
        if np.any(np.diff(arr) < -1e-9):
            return True
        span = float(np.nanmax(arr) - np.nanmin(arr)) if len(arr) else 0.0
        return not (span >= (1.0 / 256.0))

    if 't' in df.columns:
        sec = _to_sec_series(df['t'])
        if sec is not None and not _is_bad_time(sec):
            df['t'] = sec
            return df.sort_values('t').reset_index(drop=True)

    for c in df.columns:
        if str(c).strip().lower() in time_col_candidates:
            sec = _to_sec_series(df[c])
            if sec is not None and not _is_bad_time(sec):
                df['t'] = sec
                return df.sort_values('t').reset_index(drop=True)

    df['t'] = np.arange(len(df), dtype=float) / 256.0
    return df.reset_index(drop=True)


# =============================================================================
# Subject/session inference
# =============================================================================
def infer_subject_session(path: Path) -> Tuple[str, str]:
    parts = path.as_posix().split('/')
    subject_id = None
    for p in parts:
        pl = p.lower()
        if pl.startswith(('subject-', 'subject_', 'sub-', 'sub_', 'user-', 'user_', 's')):
            digits = ''.join(ch for ch in p if ch.isdigit())
            if digits:
                subject_id = f"sub{digits}"
                break
    if subject_id is None:
        subject_id = path.stem.split('_')[0]
    session_id = 'session_1'
    stem = path.stem.lower()
    for token in ("part2", "part1", "session2", "session1", "day2", "day1"):
        if token in stem:
            session_id = token
            break
    return subject_id, session_id


# =============================================================================
# EEG loading, optional preprocessing, basic features
# =============================================================================
SERVICE_TOKENS = {"counter", "interpolated", "timestamp", "marker", "event", "label", "index", "id"}
EPOC_CHANNELS = {
    # Emotiv EPOC X / EPOC+
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
}

def load_eeg_csv(path: Path, preprocess: bool = False, fs_default: float = 256.0) -> pd.DataFrame:
    df = _safe_read_csv(path)
    df = _standardize_time(df)

    cand = []
    for c in df.columns:
        if c == 't':
            continue
        cl = str(c).lower()
        if any(tok in cl for tok in SERVICE_TOKENS):
            continue
        if np.issubdtype(df[c].dtype, np.number):
            cand.append(c)

    sig_cols = cand if cand else [c for c in df.columns if c != 't' and np.issubdtype(df[c].dtype, np.number)]
    df = df[['t'] + sig_cols]

    if preprocess and sig_cols:
        fs = fs_default
        nyq = 0.5 * fs
        b, a = butter(N=4, Wn=[1.0/nyq, 45.0/nyq], btype='band')
        for c in sig_cols:
            x = df[c].astype(float).to_numpy()
            try:
                df[c] = filtfilt(b, a, x, method='gust')
            except Exception:
                df[c] = filtfilt(b, a, x)
    df.attrs['fs'] = fs_default
    return df


def bandpower_welch(x: np.ndarray, fs: float, fmin: float, fmax: float) -> float:
    f, Pxx = welch(x, fs=fs, nperseg=min(512, len(x)))
    mask = (f >= fmin) & (f <= fmax)
    if not np.any(mask):
        return float('nan')
    return float(_trapezoid(Pxx[mask], f[mask]))


def extract_features(eeg: pd.DataFrame, centers: np.ndarray, win_s: float, fs: float) -> pd.DataFrame:
    bands = {
        'theta': (4.0, 7.0),
        'alpha': (8.0, 13.0),
        'betaL': (13.0, 20.0),
        'betaH': (20.0, 30.0),
        'gamma': (30.0, 45.0),
    }
    sig_cols_all = [c for c in eeg.columns if c != 't' and np.issubdtype(eeg[c].dtype, np.number)]

    def _norm_name(ch: str) -> str:
        return ch.replace("EEG.", "").replace(".", "").upper()

    epoc_like = [c for c in sig_cols_all if _norm_name(c) in EPOC_CHANNELS]
    sig_cols = epoc_like if len(epoc_like) >= 6 else sig_cols_all

    half = win_s / 2.0
    rows = []
    t_arr = eeg['t'].to_numpy()
    for tc in centers:
        t0, t1 = tc - half, tc + half
        lo = np.searchsorted(t_arr, t0, side='left')
        hi = np.searchsorted(t_arr, t1, side='right')
        seg = eeg.iloc[lo:hi]
        row = {'t_center': tc}
        for ch in sig_cols:
            x = seg[ch].to_numpy(dtype=float)
            if x.size < 3:
                row[f'{ch}__mean'] = np.nan
                row[f'{ch}__std']  = np.nan
                for bname in bands:
                    row[f'{ch}__bp_{bname}'] = np.nan
                continue
            row[f'{ch}__mean'] = float(np.nanmean(x))
            row[f'{ch}__std']  = float(np.nanstd(x))
            for bname, (f1, f2) in bands.items():
                row[f'{ch}__bp_{bname}'] = bandpower_welch(x, fs, f1, f2)
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# PM/POW/Annotations loading + resampling at window centers
# =============================================================================
def load_generic_time_csv(path: Path) -> pd.DataFrame:
    df = _safe_read_csv(path)
    df = _standardize_time(df)
    return df


def resample_at_centers(df: pd.DataFrame, centers: np.ndarray, value_cols: List[str]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame({"t_center": centers})
    arr_t = df['t'].to_numpy()
    out = {"t_center": centers}
    for c in value_cols:
        arr_v = df[c].to_numpy()
        idx = np.searchsorted(arr_t, centers, side='left')
        idx = np.clip(idx, 0, len(arr_t)-1)
        idx2 = np.clip(idx-1, 0, len(arr_t)-1)
        left_is_better = np.abs(arr_t[idx] - centers) >= np.abs(arr_t[idx2] - centers)
        choose = np.where(left_is_better, idx2, idx)
        out[c] = arr_v[choose]
    return pd.DataFrame(out)


# =============================================================================
# Labeling from PM (UPDATED)
# =============================================================================
def make_labels_from_pm(pm_centered: pd.DataFrame, *,
                        strategy: str = 'quantiles',
                        label_col: Optional[str] = None,
                        n_classes: int = 5,
                        fixed_cuts: Optional[List[float]] = None,
                        smooth_k: int = 1) -> pd.Series:
    """
    Возвращает серию меток (nullable Int64) длины len(pm_centered).
    - 'quantiles'  — устойчивые квантили (с понижением K при дубликатах);
    - 'fixed'      — монотонные пороги (число классов = len(cuts)+1);
    - 'none'       — вся серия = <NA>.
    """
    if pm_centered is None or pm_centered.empty:
        return pd.Series([pd.NA] * 0, dtype="Int64")

    # выбираем числовую колонку
    num_cols = [c for c in pm_centered.columns
                if c != 't_center' and pd.api.types.is_numeric_dtype(pm_centered.get(c, pd.Series(dtype='float64')))]
    col = label_col if (label_col in pm_centered.columns) else (num_cols[0] if num_cols else None)
    if col is None:
        return pd.Series([pd.NA] * len(pm_centered), index=pm_centered.index, dtype="Int64")

    s = pd.to_numeric(pm_centered[col], errors='coerce').replace([np.inf, -np.inf], np.nan)

    # сглаживание (опционально)
    if smooth_k and smooth_k > 1:
        s = s.rolling(window=smooth_k, min_periods=1, center=True).mean()

    # почти константный ряд → один класс 0
    if s.nunique(dropna=True) <= 1:
        return pd.Series([0] * len(s), index=s.index, dtype="Int64")

    if strategy == 'fixed':
        cuts = sorted({float(x) for x in (fixed_cuts or [])})
        if not cuts:
            cuts = [float(s.quantile(0.5))]  # две группы по медиане
        bins = [-np.inf] + cuts + [np.inf]
        labels = list(range(len(bins) - 1))
        out = pd.cut(s, bins=bins, labels=labels)
        return out.astype("Int64")

    if strategy == 'quantiles':
        k = max(2, int(n_classes))
        while k >= 2:
            try:
                out = pd.qcut(s, q=k, labels=list(range(k)), duplicates='drop')
                # если реально бинов меньше — уменьшаем k и повторяем
                if getattr(out.cat, "categories", pd.Index([])).size < k:
                    k -= 1
                    continue
                return out.astype("Int64")
            except Exception:
                k -= 1
        # fallback: один класс
        return pd.Series([0] * len(s), index=s.index, dtype="Int64")

    # strategy == 'none'
    return pd.Series([pd.NA] * len(s), index=s.index, dtype="Int64")


# =============================================================================
# Scan & build helpers
# =============================================================================
def should_skip(path: Path, exclude_tokens: List[str]) -> bool:
    name = path.name.lower()
    return any(tok in name for tok in exclude_tokens)


def scan_catalog(root: Path, patterns: Dict[str, Optional[str]], exclude: List[str]) -> pd.DataFrame:
    records = []
    for kind, pat in patterns.items():
        if not pat:
            continue
        for p in root.glob(pat):
            if not p.is_file():
                continue
            if should_skip(p, exclude):
                continue
            sub, ses = infer_subject_session(p)
            records.append({
                'kind': kind,
                'path': p.as_posix(),
                'subject_id': sub,
                'session_id': ses,
                'fname': p.name,
                'parent': p.parent.as_posix(),
            })
    return pd.DataFrame.from_records(records)


def build_for_group(group: pd.DataFrame, *, win_s: float, hop_s: float, preprocess: bool,
                    labeling: str, label_col: Optional[str], n_classes: int, fixed_cuts: Optional[List[float]],
                    pm_smooth_k: int, verbose: bool):
    eeg_paths = group.loc[group.kind == 'eeg', 'path'].tolist()
    if not eeg_paths:
        return None

    # EEG merge
    eeg_list = [load_eeg_csv(Path(p), preprocess=preprocess) for p in sorted(eeg_paths)]
    eeg = pd.concat(eeg_list, ignore_index=True).sort_values('t')
    fs = float(eeg.attrs.get('fs', 256.0))

    t0, t1 = float(eeg['t'].min()), float(eeg['t'].max())
    if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
        return None

    centers = np.arange(t0 + win_s/2, t1 - win_s/2 + 1e-9, hop_s)
    if verbose:
        dur = t1 - t0
        print(f"[OK] EEG: files={len(eeg_paths)}, samples={len(eeg):,}, duration={dur:.2f}s, centers={len(centers)}")

    # PM / POW / ANN
    pm_centered = None
    pow_centered = None
    ann_centered = None

    pm_paths = group.loc[group.kind == 'pm', 'path'].tolist()
    if pm_paths:
        pm = pd.concat([load_generic_time_csv(Path(p)) for p in sorted(pm_paths)], ignore_index=True)
        pm_cols = [c for c in pm.columns if c != 't' and np.issubdtype(pm[c].dtype, np.number)]
        if pm_cols:
            pm_centered = resample_at_centers(pm, centers, pm_cols)
            if verbose:
                print(f"[OK] PM: cols={len(pm_cols)}")

    pow_paths = group.loc[group.kind == 'pow', 'path'].tolist()
    if pow_paths:
        pow_df = pd.concat([load_generic_time_csv(Path(p)) for p in sorted(pow_paths)], ignore_index=True)
        pow_cols = [c for c in pow_df.columns if c != 't' and np.issubdtype(pow_df[c].dtype, np.number)]
        if pow_cols:
            pow_centered = resample_at_centers(pow_df, centers, pow_cols)
            if verbose:
                print(f"[OK] POW: cols={len(pow_cols)}")

    ann_paths = group.loc[group.kind == 'ann', 'path'].tolist()
    if ann_paths:
        ann_df = pd.concat([load_generic_time_csv(Path(p)) for p in sorted(ann_paths)], ignore_index=True)
        ann_cols = [c for c in ann_df.columns if c != 't']
        if ann_cols:
            ann_centered = resample_at_centers(ann_df, centers, ann_cols)
            if verbose:
                print(f"[OK] ANN: cols={len(ann_cols)}")

    # segments
    sub = group['subject_id'].iloc[0]
    ses = group['session_id'].iloc[0]
    segments = pd.DataFrame({
        'subject_id': sub,
        'session_id': ses,
        't_center': centers,
        'win_s': win_s,
    })

    # attach PM/POW/ANN
    if pm_centered is not None:
        segments = segments.merge(pm_centered.add_prefix('pm_'), left_on='t_center', right_on='pm_t_center', how='left')
        segments.drop(columns=['pm_t_center'], inplace=True)
    if pow_centered is not None:
        segments = segments.merge(pow_centered.add_prefix('pow_'), left_on='t_center', right_on='pow_t_center', how='left')
        segments.drop(columns=['pow_t_center'], inplace=True)
    if ann_centered is not None:
        segments = segments.merge(ann_centered.add_prefix('ann_'), left_on='t_center', right_on='ann_t_center', how='left')
        segments.drop(columns=['ann_t_center'], inplace=True)

    # features
    feat = extract_features(eeg, centers, win_s, fs)
    feat.insert(0, 'session_id', ses)
    feat.insert(0, 'subject_id', sub)

    # labels
    labels = None
    if labeling != 'none' and pm_centered is not None:
        labels = make_labels_from_pm(pm_centered, strategy=labeling, label_col=label_col,
                                     n_classes=n_classes, fixed_cuts=fixed_cuts, smooth_k=pm_smooth_k)

    return segments, feat, labels


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description='EEG Dataset Builder (features + PM labels + POW/ANN + LOSO)')
    ap.add_argument('--root', type=str, default='.', help='Root directory to scan')
    ap.add_argument('--out-dir', type=str, default='./build', help='Output directory')

    # globs
    ap.add_argument('--eeg-glob', type=str, default='**/*_eeg.csv', help='Glob for EEG CSV files')
    ap.add_argument('--pm-glob',  type=str, default=None, help='Glob for PM CSV files (optional)')
    ap.add_argument('--pow-glob', type=str, default=None, help='Glob for spectral power CSV files (optional)')
    ap.add_argument('--ann-glob', type=str, default=None, help='Glob for annotations CSV files (optional)')

    # processing
    ap.add_argument('--win-s', type=float, default=2.0, help='Window size, seconds')
    ap.add_argument('--hop-s', type=float, default=2.0, help='Hop size, seconds (use <win for overlap)')
    ap.add_argument('--preprocess', action='store_true', help='Apply 1–45 Hz bandpass to EEG (Butterworth 4th)')

    # features
    ap.add_argument('--with-features', action='store_true', dest='with_features', default=True,
                    help='Extract baseline features (default: ON)')

    # labeling
    ap.add_argument('--labeling', type=str, choices=['quantiles', 'fixed', 'none'], default='none',
                    help='How to derive labels from PM (default: none)')
    ap.add_argument('--label-col', type=str, default=None, help='PM column to use for labeling (default: first numeric)')
    ap.add_argument('--n-classes', type=int, default=5, help='Number of classes for quantiles/fixed (default: 5)')
    ap.add_argument('--fixed-cuts', type=str, default=None,
                    help='Comma-separated cutpoints for fixed labeling (n_classes-1 values)')
    ap.add_argument('--pm-smooth-k', type=int, default=1, help='Rolling window (in windows) for PM smoothing before binning')

    # splits
    ap.add_argument('--make-splits', action='store_true', default=True,
                    help='Make LOSO train/val splits if labels present (default: ON)')
    ap.add_argument('--splits-dir', type=str, default='splits', help='Subfolder for LOSO splits inside out-dir')

    # misc
    ap.add_argument('--exclude', type=str, nargs='*', default=['dataset', 'summary', 'meta'],
                    help='Case-insensitive tokens to exclude from filenames')
    ap.add_argument('--verbose', action='store_true', help='Print per-file diagnostics')
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patterns = {
        'eeg': args.eeg_glob,
        'pm': args.pm_glob,
        'pow': args.pow_glob,
        'ann': args.ann_glob,
    }

    catalog = scan_catalog(root, patterns, args.exclude)
    if catalog.empty:
        print('[INFO] No files matched; check --root and glob patterns.')
        save_table(pd.DataFrame(), out_dir / 'segments.parquet')
        return

    groups = catalog.groupby(['subject_id', 'session_id'], sort=False)

    all_segments: List[pd.DataFrame] = []
    all_features: List[pd.DataFrame] = []
    all_labels: List[pd.DataFrame] = []

    for (sub, ses), g in groups:
        res = build_for_group(
            g, win_s=args.win_s, hop_s=args.hop_s, preprocess=args.preprocess,
            labeling=args.labeling, label_col=args.label_col, n_classes=args.n_classes,
            fixed_cuts=[float(x) for x in args.fixed_cuts.split(',')] if args.fixed_cuts else None,
            pm_smooth_k=args.pm_smooth_k, verbose=args.verbose
        )
        if res is None:
            continue
        segments, feat, labels = res
        if not segments.empty:
            all_segments.append(segments)
        if args.with_features and feat is not None and not feat.empty:
            all_features.append(feat)
        if labels is not None and len(labels) == len(segments):
            all_labels.append(pd.DataFrame({
                'subject_id': sub, 'session_id': ses, 't_center': segments['t_center'], 'label': labels
            }))

    # save base tables
    segments_df = pd.concat(all_segments, ignore_index=True) if all_segments else pd.DataFrame()
    save_table(segments_df, out_dir / 'segments.parquet')

    features_df = pd.concat(all_features, ignore_index=True) if all_features else pd.DataFrame()
    if args.with_features and not features_df.empty:
        save_table(features_df, out_dir / 'features.parquet')

    labels_df = pd.concat(all_labels, ignore_index=True) if all_labels else pd.DataFrame()
    if not labels_df.empty:
        save_table(labels_df, out_dir / 'labels.parquet')

    # merged outputs
    merged = None
    if args.with_features and not features_df.empty:
        merged = segments_df.merge(features_df, on=['subject_id','session_id','t_center'],
                                   how='left', validate='one_to_one')
        save_table(merged, out_dir / 'segments_with_features.parquet')

    if not labels_df.empty:
        base = merged if (merged is not None and not merged.empty) else segments_df
        if not base.empty:
            dataset_labeled = base.merge(labels_df, on=['subject_id','session_id','t_center'],
                                         how='inner', validate='one_to_one')
            save_table(dataset_labeled, out_dir / 'dataset_labeled.parquet')

            # LOSO splits
            if args.make_splits:
                splits_dir = out_dir / args.splits_dir
                splits_dir.mkdir(parents=True, exist_ok=True)
                subs = dataset_labeled['subject_id'].unique()
                for subj in subs:
                    train_df = dataset_labeled[dataset_labeled['subject_id'] != subj]
                    val_df   = dataset_labeled[dataset_labeled['subject_id'] == subj]
                    save_table(train_df, splits_dir / f"train_excl_{subj}.parquet")
                    save_table(val_df,   splits_dir / f"val_only_{subj}.parquet")

    # columns schema
    schema: Dict[str, Dict[str, str]] = {
        'catalog': {c: str(t) for c, t in (catalog.dtypes.to_dict() if not catalog.empty else {}).items()},
        'segments': {c: str(t) for c, t in (segments_df.dtypes.to_dict() if not segments_df.empty else {}).items()},
    }
    if args.with_features and not features_df.empty:
        schema['features'] = {c: str(t) for c, t in features_df.dtypes.to_dict().items()}
    if not labels_df.empty:
        schema['labels'] = {c: str(t) for c, t in labels_df.dtypes.to_dict().items()}
    with open(out_dir / 'columns_schema.json', 'w', encoding='utf-8') as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    # summary
    print("\nBuild summary")
    print("============")
    print(f"Groups: {len(list(groups))}")
    print(f"Segments: {len(segments_df):,}" if not segments_df.empty else "Segments: 0")
    if args.with_features:
        print(f"Feature rows: {len(features_df):,}" if not features_df.empty else "Feature rows: 0")
    if not labels_df.empty:
        print(f"Labels: {len(labels_df):,}")
        if args.make_splits:
            print(f"LOSO splits: written to { (out_dir / args.splits_dir).resolve() }")
    print(f"Outputs: {out_dir.resolve()}\n"
          "  - segments.parquet (or CSV fallback)\n"
          "  - features.parquet (if with-features)\n"
          "  - labels.parquet (if labeling)\n"
          "  - segments_with_features.parquet (if features)\n"
          "  - dataset_labeled.parquet (if labels)\n"
          "  - splits/* (LOSO, if labels)\n"
          "  - columns_schema.json")


if __name__ == '__main__':
    main()
