#!/usr/bin/env python3
"""
EEG Dataset Builder — aligned windows + optional feature extraction
=================================================================
- Сканирует проект по glob-паттерну для EEG CSV.
- Игнорирует сводные/мета-файлы (dataset/summary/meta) по умолчанию.
- Нормализует время, режет на окна (по умолчанию 2 с без перекрытия),
  сохраняет `segments` даже без фичей.
- По флагу `--with-features` извлекает базовые признаки и сохраняет их.
- Паркет в приоритете; если `pyarrow`/`fastparquet` отсутствуют —
  автоматический **fallback в CSV**.

Примеры
-------
python 9_1.py \
  --root "D:/PythonProjects/pythonProject/EEG_Analays" \
  --eeg-glob "output/clean_data/*_eeg.csv" \
  --with-features \
  --out-dir "D:/PythonProjects/pythonProject/EEG_Analays/build"

python 9_1.py --root . --with-features --preprocess
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch

# ------------------------------
# I/O helpers (Parquet with CSV fallback)
# ------------------------------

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
    if out_path.suffix.lower() == ".parquet":
        if _can_write_parquet():
            df.to_parquet(out_path, index=False)
        else:
            # fallback рядом в CSV
            csv_path = out_path.with_suffix(".csv")
            df.to_csv(csv_path, index=False)
            print(f"[WARN] Parquet engine not found. Saved CSV fallback: {csv_path}")
    elif out_path.suffix.lower() == ".csv":
        df.to_csv(out_path, index=False)
    else:
        # default to parquet
        if _can_write_parquet():
            df.to_parquet(out_path.with_suffix(".parquet"), index=False)
        else:
            df.to_csv(out_path.with_suffix(".csv"), index=False)


# ------------------------------
# Robust CSV reading & time standardization
# ------------------------------

def _safe_read_csv(p: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-16", "utf-16-le", "cp1251", "cp1252"]
    seps = [",", ";", "\t"]
    last_err = None
    for enc in encodings:
        for sep in seps:
            try:
                df = pd.read_csv(p, sep=sep, encoding=enc)
                if not df.empty:
                    return df
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(f"Failed to read CSV {p}: {last_err}")


def _standardize_time(df: pd.DataFrame, time_col_candidates=(
        "t", "timestamp", "time", "utc_time", "datetime", "sample_time", "ts", "ms", "sec", "seconds")) -> pd.DataFrame:
    """Return a copy with a **monotonic** float-seconds column 't'.
    If an existing time column is constant/non-monotonic or has near-zero span,
    we **replace** it by a synthetic timeline at fs=256 Hz.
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
        # Check strictly increasing (allow equal within 1e-9)
        if np.any(np.diff(arr) < -1e-9):
            return True
        span = float(np.nanmax(arr) - np.nanmin(arr)) if len(arr) else 0.0
        # treat spans < 1 sample at 256 Hz as invalid
        return not (span >= (1.0/256.0))

    # 1) If 't' exists, try to coerce and validate
    if 't' in df.columns:
        sec = _to_sec_series(df['t'])
        if sec is not None and not _is_bad_time(sec):
            df['t'] = sec
            return df.sort_values('t').reset_index(drop=True)

    # 2) Try common time columns
    for c in df.columns:
        if str(c).strip().lower() in time_col_candidates:
            sec = _to_sec_series(df[c])
            if sec is not None and not _is_bad_time(sec):
                df['t'] = sec
                return df.sort_values('t').reset_index(drop=True)

    # 3) Fallback — synthetic time @256 Hz (monotonic by construction)
    df['t'] = np.arange(len(df), dtype=float) / 256.0
    return df.reset_index(drop=True)

    # find candidate
    tcol = None
    for c in df.columns:
        if str(c).strip().lower() in time_col_candidates:
            tcol = c
            break
    if tcol is None:
        # as last resort, create synthetic t (uniform @256 Hz)
        df['t'] = np.arange(len(df), dtype=float) / 256.0
        return df

    s = df[tcol]
    if np.issubdtype(s.dtype, np.number):
        arr = s.astype(float).to_numpy()
        med = np.nanmedian(arr)
        if med > 1e12:
            arr = arr / 1e9
        elif med > 1e9:
            arr = arr / 1e6
        elif med > 1e7:
            arr = arr / 1e3
        df['t'] = arr
    else:
        dt = pd.to_datetime(s, errors='coerce', utc=True)
        df['t'] = (dt.view('int64') / 1e9).astype(float)
    return df.sort_values('t').reset_index(drop=True)


# ------------------------------
# Subject/session inference
# ------------------------------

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


# ------------------------------
# EEG loading, optional preprocessing, basic features
# ------------------------------

def load_eeg_csv(path: Path, preprocess: bool = False, fs_default: float = 256.0) -> pd.DataFrame:
    df = _safe_read_csv(path)
    df = _standardize_time(df)
    # keep numeric signal columns besides 't'
    sig_cols = [c for c in df.columns if c != 't' and np.issubdtype(df[c].dtype, np.number)]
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
    return float(np.trapz(Pxx[mask], f[mask]))


def extract_features(eeg: pd.DataFrame, centers: np.ndarray, win_s: float, fs: float) -> pd.DataFrame:
    bands = {
        'theta': (4.0, 7.0),
        'alpha': (8.0, 13.0),
        'betaL': (13.0, 20.0),
        'betaH': (20.0, 30.0),
        'gamma': (30.0, 45.0),
    }
    sig_cols = [c for c in eeg.columns if c != 't']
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
                row[f'{ch}__std'] = np.nan
                for bname in bands:
                    row[f'{ch}__bp_{bname}'] = np.nan
                continue
            row[f'{ch}__mean'] = float(np.nanmean(x))
            row[f'{ch}__std'] = float(np.nanstd(x))
            for bname, (f1, f2) in bands.items():
                row[f'{ch}__bp_{bname}'] = bandpower_welch(x, fs, f1, f2)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------
# Scan & build
# ------------------------------

def should_skip(path: Path, exclude_tokens: List[str]) -> bool:
    name = path.name.lower()
    return any(tok in name for tok in exclude_tokens)


def build_segments_for_file(eeg_path: Path, win_s: float, hop_s: float, preprocess: bool,
                            exclude_tokens: List[str]) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    if should_skip(eeg_path, exclude_tokens):
        return pd.DataFrame(), None

    eeg = load_eeg_csv(eeg_path, preprocess=preprocess)
    fs = float(eeg.attrs.get('fs', 256.0))

    t0, t1 = float(eeg['t'].min()), float(eeg['t'].max())
    if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
        return pd.DataFrame(), None
    centers = np.arange(t0 + win_s/2, t1 - win_s/2 + 1e-9, hop_s)

    sub, ses = infer_subject_session(eeg_path)
    segments = pd.DataFrame({
        'subject_id': sub,
        'session_id': ses,
        't_center': centers,
        'win_s': win_s,
        'source_file': eeg_path.as_posix(),
    })

    return segments, (eeg, centers, fs)


def main():
    ap = argparse.ArgumentParser(description='EEG Dataset Builder (segments + optional features)')
    ap.add_argument('--root', type=str, default='.', help='Root directory to scan')
    ap.add_argument('--eeg-glob', type=str, default='**/*_eeg.csv', help='Glob for EEG CSV files (default: any *_eeg.csv)')
    ap.add_argument('--out-dir', type=str, default='./build', help='Output directory')
    ap.add_argument('--win-s', type=float, default=2.0, help='Window size, seconds')
    ap.add_argument('--hop-s', type=float, default=2.0, help='Hop size, seconds (use <win for overlap)')
    ap.add_argument('--preprocess', action='store_true', help='Apply 1–45 Hz bandpass (Butterworth 4th, filtfilt)')
    ap.add_argument('--with-features', action='store_true', dest='with_features', help='Extract baseline features')
    ap.add_argument('--verbose', action='store_true', help='Print per-file diagnostics')
    ap.add_argument('--exclude', type=str, nargs='*', default=['dataset', 'summary', 'meta'],
                    help='Case-insensitive tokens to exclude from filenames')
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = [p for p in root.glob(args.eeg_glob) if p.is_file()]
    if not eeg_files:
        print('[INFO] No EEG files matched. Adjust --root/--eeg-glob.')

    all_segments: List[pd.DataFrame] = []
    feats_collector: List[pd.DataFrame] = []

    for eeg_path in sorted(eeg_files):
        # skip unwanted aggregate files
        if should_skip(eeg_path, args.exclude):
            if args.verbose:
                print(f"[SKIP] {eeg_path.name} (excluded token)")
            continue

        seg, meta = build_segments_for_file(
            eeg_path=eeg_path,
            win_s=args.win_s,
            hop_s=args.hop_s,
            preprocess=args.preprocess,
            exclude_tokens=args.exclude,
        )
        if args.verbose:
            try:
                # quick stats
                if meta is not None:
                    eeg, centers, fs = meta
                    dur = float(eeg['t'].max() - eeg['t'].min()) if len(eeg) else 0.0
                    print(f"[OK] {eeg_path.name}: samples={len(eeg):,}, dur={dur:.2f}s, centers={len(centers)}")
                else:
                    print(f"[WARN] {eeg_path.name}: no meta returned")
            except Exception as _:
                print(f"[WARN] {eeg_path.name}: could not compute stats")

        if seg.empty:
            if args.verbose:
                print(f"[EMPTY] {eeg_path.name}: 0 segments (duration < window?)")
            continue
        all_segments.append(seg)

        if args.with_features and meta is not None:
            eeg, centers, fs = meta
            feat = extract_features(eeg, centers, args.win_s, fs)
            sub, ses = seg['subject_id'].iloc[0], seg['session_id'].iloc[0]
            feat.insert(0, 'session_id', ses)
            feat.insert(0, 'subject_id', sub)
            feats_collector.append(feat)

    # Save segments (even if features are off)
    segments_df = pd.concat(all_segments, ignore_index=True) if all_segments else pd.DataFrame()
    # Save segments (write an empty file too so пользователь видит факт запуска)
    save_table(segments_df, out_dir / 'segments.parquet')
    if segments_df.empty:
        print('[WARN] No segments produced. Possible reasons:')
        print('  - Длительность записи меньше окна (--win-s)')
        print('  - Временная колонка не распознана; включён синтетический t @256 Гц')
        print('  - Путь/паттерн подобрал не те файлы (смотрите --verbose)')

    # Save features if requested
    if args.with_features and feats_collector:
        features_df = pd.concat(feats_collector, ignore_index=True)
        save_table(features_df, out_dir / 'features.parquet')

    # Columns schema
    schema: Dict[str, Dict[str, str]] = {
        'segments': {c: str(t) for c, t in (segments_df.dtypes.to_dict() if not segments_df.empty else {}).items()},
    }
    if args.with_features and feats_collector:
        schema['features'] = {c: str(t) for c, t in features_df.dtypes.to_dict().items()}
    with open(out_dir / 'columns_schema.json', 'w', encoding='utf-8') as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    # Console summary
    print("\nBuild summary")
    print("============")
    print(f"EEG files scanned: {len(eeg_files)} (excluded by tokens: {args.exclude})")
    print(f"Segments: {len(segments_df):,}" if not segments_df.empty else "Segments: 0")
    if args.with_features:
        n_feat = sum(len(df) for df in feats_collector) if feats_collector else 0
        print(f"Feature rows: {n_feat:,}")
    print(f"Outputs: {out_dir.resolve()}\n  - segments.parquet (or CSV fallback)\n  - features.parquet (if --with-features)\n  - columns_schema.json")


if __name__ == '__main__':
    main()
