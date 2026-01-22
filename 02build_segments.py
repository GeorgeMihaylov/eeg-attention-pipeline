# -*- coding: utf-8 -*-
"""
Инспекция результатов билда:
1) Проверяем segments.*
2) Генерируем features (через твой 9_5.py) и проверяем features.*
3) Делаем merge сегментов и фич по ключам (subject_id, session_id, t_center)
"""

from pathlib import Path
import subprocess
import sys
import pandas as pd

# === НАСТРОЙ ПУТИ ПОД СЕБЯ ===
ROOT = Path(r"D:\PythonProjects\pythonProject\EEG_Analays")
BUILD = ROOT / "build"
SCRIPT = ROOT / "9_5.py"   # твой скрипт-сборщик (если у тебя сейчас называется по-другому — поменяй)

SEG_BASE = BUILD / "segments"   # без расширения — ниже есть умный ридер
FEAT_BASE = BUILD / "features"  # без расширения

def read_any(base: Path) -> pd.DataFrame:
    """
    Умный ридер: сначала пробуем .parquet, если нет/нечем читать — пробуем .csv
    """
    pq = base.with_suffix(".parquet")
    cs = base.with_suffix(".csv")
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception as e:
            print(f"[WARN] Не удалось прочитать {pq.name} как parquet: {e}. Пробую CSV…")
            if cs.exists():
                return pd.read_csv(cs)
            raise
    elif cs.exists():
        return pd.read_csv(cs)
    else:
        raise FileNotFoundError(f"Не найдено ни {pq.name}, ни {cs.name} в {base.parent}")

def print_overview(df: pd.DataFrame, name: str, head_n: int = 8):
    print(f"\n=== {name} ===")
    print(f"shape: {df.shape}")
    # первые столбцы и их типы
    cols_preview = pd.DataFrame({
        "column": df.columns[:20],
        "dtype": [str(df[c].dtype) for c in df.columns[:20]]
    })
    print("columns (первые 20):")
    print(cols_preview.to_string(index=False))
    # первые строки
    print(f"\nhead({head_n}):")
    print(df.head(head_n))

def ensure_build_folder():
    BUILD.mkdir(parents=True, exist_ok=True)

def main():
    ensure_build_folder()

    # 1) читаем segments
    try:
        seg = read_any(SEG_BASE)
        print_overview(seg, "SEGMENTS")
    except FileNotFoundError as e:
        print(f"[INFO] {e}")
        print("[INFO] Похоже, segments ещё не созданы. Запускаю генератор без фич для их создания…")
        cmd = [sys.executable, str(SCRIPT),
               "--root", str(ROOT),
               "--out-dir", str(BUILD)]
        print("CMD:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        seg = read_any(SEG_BASE)
        print_overview(seg, "SEGMENTS")

    # 2) запускаем генерацию фич (если их ещё нет)
    need_features = False
    try:
        feat = read_any(FEAT_BASE)
        print_overview(feat, "FEATURES (уже были)")
    except FileNotFoundError:
        need_features = True

    if need_features:
        print("\n[INFO] Генерирую features через твой скрипт…")
        cmd = [sys.executable, str(SCRIPT),
               "--root", str(ROOT),
               "--with-features",
               "--out-dir", str(BUILD)]
        print("CMD:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        feat = read_any(FEAT_BASE)
        print_overview(feat, "FEATURES (свежесгенерированные)")

    # 3) быстрый merge для проверки ключей
    # ожидаемые ключи для стыковки
    keys = ["subject_id", "session_id", "t_center"]
    missing_seg = [k for k in keys if k not in seg.columns]
    missing_feat = [k for k in keys if k not in feat.columns]

    if missing_seg:
        print(f"\n[WARN] В segments нет ключей: {missing_seg} — пропускаю merge.")
        return
    if missing_feat:
        print(f"\n[WARN] В features нет ключей: {missing_feat} — пропускаю merge.")
        return

    merged = seg.merge(feat, on=keys, how="left")
    print_overview(merged, "MERGED (segments ⟂ features)", head_n=5)

    # sanity-check: сколько окон без фич (если вдруг что-то не состыковалось)
    missing_count = merged.filter(regex=r"__mean|__std|__bp_").isna().all(axis=1).sum()
    print(f"\n[CHECK] окон без совпавших фич: {missing_count} из {len(merged)}")

if __name__ == "__main__":
    main()
