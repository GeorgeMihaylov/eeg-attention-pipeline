#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
9_21_pm_diagnose.py — диагностика интеграции PM в сборку EEG.

Показывает:
- совпадение временных диапазонов EEG (из build/segments.parquet) и PM;
- какие PM-колонки действительно числовые (с долей валидных значений);
- ожидаемую долю непустых значений после ресемплинга на центры окон.

Запуск:
  python 9_21_pm_diagnose.py --root "D:\\PythonProjects\\pythonProject\\EEG_Analays" \
    --pm-glob "**\\*pm*.csv" --segments "build/segments.parquet" --top 10 --verbose
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd

# ---------- устойчивое чтение CSV ----------
def _safe_read_csv(p: Path) -> pd.DataFrame:
    import io, csv
    def _try_file(engine: str, sep, encoding: str | None):
        kwargs = {}
        if engine == "c":
            kwargs["engine"] = "c"
            kwargs["low_memory"] = False
            kwargs["sep"] = "," if sep is None else sep
        else:
            kwargs["engine"] = "python"
            kwargs["on_bad_lines"] = "skip"
            kwargs["sep"] = sep
        if encoding is not None:
            kwargs["encoding"] = encoding
        return pd.read_csv(p, **kwargs)

    def _try_text(txt: str, sep):
        return pd.read_csv(io.StringIO(txt), engine="python", on_bad_lines="skip", sep=sep)

    enc_c = [None, "utf-8", "cp1251", "cp1252", "latin-1"]
    seps_c = [",", ";", "\t"]
    last_err = None
    for enc in enc_c:
        for sep in seps_c:
            try:
                df = _try_file("c", sep, enc)
                if not df.empty or df.shape[1] > 1:
                    return df
            except Exception as e:
                last_err = e
                continue

    enc_py = [None, "utf-8", "cp1251", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "latin-1"]
    for enc in enc_py:
        try:
            df = _try_file("python", None, enc)
            if not df.empty or df.shape[1] > 1:
                return df
        except Exception as e:
            last_err = e
            continue

    try:
        raw = p.read_bytes()
        head = raw[:4096]
        looks_utf16 = (b"\x00" in head) or head.startswith((b"\xff\xfe", b"\xfe\xff"))
        if looks_utf16:
            for enc in ("utf-16", "utf-16-le", "utf-16-be"):
                try:
                    txt = raw.decode(enc, errors="ignore").replace("\x00", "")
                    try:
                        sep = pd.io.common.csv.Sniffer().sniff(txt.splitlines()[0]).delimiter  # type: ignore
                    except Exception:
                        sep = None
                    df = _try_text(txt, sep)
                    if not df.empty or df.shape[1] > 1:
                        return df
                except Exception as e:
                    last_err = e
                    continue
        else:
            txt = raw.decode("latin-1", errors="ignore")
            df = _try_text(txt, None)
            if not df.empty or df.shape[1] > 1:
                return df
    except Exception as e:
        last_err = e
    raise RuntimeError(f"Failed to read CSV {p}: {last_err}")

def _standardize_time(
    df: pd.DataFrame,
    time_col_candidates=("t","timestamp","time","utc_time","datetime","sample_time","ts","ms","sec","seconds")
) -> pd.DataFrame:
    df = df.copy()
    def _to_sec_series(s: pd.Series) -> Optional[pd.Series]:
        if np.issubdtype(s.dtype, np.number):
            arr = pd.to_numeric(s, errors='coerce').astype(float).to_numpy()
            if np.isnan(arr).all():
                return None
            med = np.nanmedian(arr)
            if med > 1e12:   arr = arr/1e9
            elif med > 1e9:  arr = arr/1e6
            elif med > 1e7:  arr = arr/1e3
            return pd.Series(arr)
        dt = pd.to_datetime(s, errors='coerce', utc=True)
        if not dt.isna().all():
            return pd.Series((dt.view('int64')/1e9).astype(float))
        return None

    def _is_bad_time(sec: pd.Series) -> bool:
        if sec is None or sec.isna().all(): return True
        arr = sec.to_numpy()
        if not np.all(np.isfinite(arr)): return True
        if np.any(np.diff(arr) < -1e-9): return True
        span = float(np.nanmax(arr) - np.nanmin(arr)) if len(arr) else 0.0
        return not (span >= (1.0/256.0))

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

    df['t'] = np.arange(len(df), dtype=float)/256.0
    return df.reset_index(drop=True)

def _coerce_numeric_df(df: pd.DataFrame, exclude={'t'}) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in exclude: continue
        s = out[c]
        if s.dtype == object:
            s = (s.astype(str)
                   .str.replace('\xa0','',regex=False)
                   .str.replace(' ','',regex=False)
                   .str.replace(',','.',regex=False))
            out[c] = pd.to_numeric(s, errors='coerce')
        elif not pd.api.types.is_numeric_dtype(s):
            out[c] = pd.to_numeric(s, errors='coerce')
    return out

def load_pm(path: Path) -> pd.DataFrame:
    df = _safe_read_csv(path)
    df = _standardize_time(df)
    df = _coerce_numeric_df(df, exclude={'t'})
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

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=str, required=True)
    ap.add_argument('--pm-glob', type=str, required=True, help='например "**\\*pm*.csv"')
    ap.add_argument('--segments', type=str, default="build/segments.parquet")
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    root = Path(args.root)
    seg_path = (root / args.segments) if not Path(args.segments).is_absolute() else Path(args.segments)

    if not seg_path.exists():
        print(f"[ERROR] segments not found: {seg_path}")
        return

    seg = pd.read_parquet(seg_path)
    if 't_center' not in seg.columns:
        print("[ERROR] segments.parquet has no 't_center'")
        return
    eeg_min, eeg_max = float(seg['t_center'].min()), float(seg['t_center'].max())
    print(f"[EEG] segments: rows={len(seg)}  t_center range: {eeg_min:.3f}..{eeg_max:.3f}")

    pm_files = list(root.glob(args.pm_glob))
    print(f"[PM] matched files: {len(pm_files)}")
    for p in pm_files[:min(len(pm_files), 5)]:
        print("   -", p)

    if not pm_files:
        print("[HINT] Похоже, паттерн --pm-glob не нашёл файлы. Уточни маску (например, **\\pm\\*.csv или **\\*pm*.csv).")
        return

    # возьмём не более 20 файлов для быстрого аудита
    subset = pm_files[:min(20, len(pm_files))]
    rows = []
    best_col_global = None
    best_score = (-1.0, -1)  # ratio, unique

    for p in subset:
        try:
            pm = load_pm(p)
        except Exception as e:
            print(f"[WARN] skip {p.name}: {e}")
            continue
        pm_min, pm_max = float(pm['t'].min()), float(pm['t'].max())
        overlap = not (pm_max < eeg_min or pm_min > eeg_max)
        if args.verbose:
            print(f"[{p.name}] t: {pm_min:.3f}..{pm_max:.3f} overlap_with_EEG={overlap}")

        ratios = pm.drop(columns=['t']).notna().mean().sort_values(ascending=False)
        if ratios.empty:
            continue
        top = ratios.head(args.top)
        print(f"[{p.name}] numeric ratio (top {len(top)}):")
        print(top.to_string())

        # pick local best
        col_local = top.index[0]
        ratio_local = float(top.iloc[0])
        unique_local = int(pd.to_numeric(pm[col_local], errors='coerce').nunique(dropna=True))
        if (ratio_local, unique_local) > best_score:
            best_score = (ratio_local, unique_local)
            best_col_global = col_local

        rows.append({
            "file": p.as_posix(),
            "fname": p.name,
            "t_min": pm_min,
            "t_max": pm_max,
            "overlap": overlap,
            "top_col": col_local,
            "top_ratio": ratio_local,
            "top_unique": unique_local,
        })

        # оценим ожидаемую долю non-NaN после ресемплинга
        centers = seg['t_center'].to_numpy()
        pmc = resample_at_centers(pm, centers, [col_local])
        nonnan_ratio = float(pmc[col_local].notna().mean())
        print(f"    -> expected non-NaN after resample for '{col_local}': {nonnan_ratio:.3f}")

    if best_col_global:
        print("\n[RECOMMENDATION]")
        print(f"- Лучший кандидат колонки: {best_col_global}  (ratio={best_score[0]:.3f}, unique={best_score[1]})")
        print("- Запусти сборку с PM так:")
        print(rf"""python {root/'9_19.py'} --root "{root}" --eeg-glob "**\*_eeg.csv" --pm-glob "{args.pm_glob}" --labeling quantiles --n-classes 5 --force-col "{best_col_global}" --verbose""")
    else:
        print("\n[RECOMMENDATION] Не удалось найти пригодную числовую колонку в просмотренных PM. Проверь формат PM или паттерн --pm-glob.")

if __name__ == "__main__":
    main()
