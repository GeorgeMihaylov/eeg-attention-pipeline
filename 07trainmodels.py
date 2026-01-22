# 10_4_train_baseline.py
# Автор: Михайлов Георгий Николаевич
# Базовые модели классификации с LOSO по субъектам на EEG-фичах.
# Вход: build/dataset_labeled.parquet, build/segments_with_features.parquet
# Выход: build/metrics_loso.csv, preds_*.parquet, feature_importances_*.csv, columns_used.json, train_log.txt

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, classification_report, precision_score, recall_score
)
from sklearn.utils import check_random_state

# Попытка подключить LightGBM (необязательно)
try:
    import lightgbm as lgb

    HAS_LGB = True
except Exception:
    HAS_LGB = False


def log(msg, fh=None, flush=True):
    ts = datetime.now().strftime("%H:%M:%S")
    s = f"[{ts}] {msg}"
    print(s)
    if fh is not None:
        fh.write(s + "\n")
        if flush:
            fh.flush()


def safe_read_parquet(p: Path, use_fast=True):
    try:
        return pd.read_parquet(p)
    except Exception:
        # Fallback: CSV/Parquet совместимость
        if p.suffix.lower() == ".csv":
            return pd.read_csv(p)
        raise


def pick_feature_columns(df: pd.DataFrame, extra_drop=None):
    """Выбираем числовые фичи. По приоритету: начинающиеся с 'EEG.'.
       Если таковых нет — все числовые, кроме служебных.
    """
    id_cols = {'subject_id', 'session_id', 't_center', 'label'}
    if extra_drop:
        id_cols = id_cols.union(set(extra_drop))

    eeg_cols = [c for c in df.columns if c.startswith("EEG.")]
    if eeg_cols:
        feats = eeg_cols
    else:
        # все числовые
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        feats = [c for c in numeric if c not in id_cols]
    return feats


def clean_features(X: pd.DataFrame, logf=None):
    """Очистка: бесконечности -> NaN, удаление столбцов с большим числом NaN,
       заполнение медианой, удаление константных колонок.
    """
    X = X.copy()
    # inf -> nan
    X = X.replace([np.inf, -np.inf], np.nan)

    # дроп с >30% NaN
    nan_ratio = X.isna().mean()
    drop_many_nan = nan_ratio[nan_ratio > 0.30].index.tolist()
    if drop_many_nan:
        log(f"[CLEAN] drop columns with >30% NaN: {len(drop_many_nan)}", logf)
        X = X.drop(columns=drop_many_nan)

    # медианная импутация
    med = X.median(numeric_only=True)
    X = X.fillna(med)

    # удаление констант
    std = X.std(numeric_only=True)
    const_cols = std[std == 0].index.tolist()
    if const_cols:
        log(f"[CLEAN] drop constant columns: {len(const_cols)}", logf)
        X = X.drop(columns=const_cols)

    return X, drop_many_nan, const_cols


def loso_splits(subjects):
    """Генератор индексов LOSO: для каждого субъекта оставляем его как тестовую выборку."""
    uniq = pd.Index(subjects.unique())
    for s in uniq:
        test_mask = (subjects == s).values
        train_mask = ~test_mask
        yield s, train_mask, test_mask


def train_and_eval(model_key, X_train, y_train, X_test, y_test, seed, n_jobs, logf=None):
    """Обучение и оценка выбранной модели; возвращает предсказания и метрики."""
    if model_key == "lr":
        # Многоклассовая логистическая регрессия
        clf = LogisticRegression(
            multi_class="multinomial",
            solver="saga",
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
            n_jobs=n_jobs if n_jobs and n_jobs > 0 else None,
        )
    elif model_key == "rf":
        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=-1 if (n_jobs is None or n_jobs == 0) else n_jobs,
            random_state=seed
        )
    elif model_key == "lgbm":
        if not HAS_LGB:
            raise RuntimeError("LightGBM недоступен (модуль не установлен).")
        clf = lgb.LGBMClassifier(
            n_estimators=600,
            num_leaves=63,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=0.0,
            objective="multiclass",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1 if (n_jobs is None or n_jobs == 0) else n_jobs,
        )
    else:
        raise ValueError(f"unknown model: {model_key}")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    try:
        y_proba = clf.predict_proba(X_test)
    except Exception:
        # не каждая модель гарантирует predict_proba
        y_proba = None

    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)

    return clf, y_pred, y_proba, {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "macro_f1": f1m,
        "macro_precision": precision_macro,
        "macro_recall": recall_macro
    }


def main():
    ap = argparse.ArgumentParser(description="Baseline training with LOSO on EEG features.")
    ap.add_argument("--root", type=str, required=True, help="Корень проекта")
    ap.add_argument("--dataset", type=str, default="build/dataset_labeled.parquet")
    ap.add_argument("--features", type=str, default="build/segments_with_features.parquet")
    ap.add_argument("--out-dir", type=str, default="build")
    ap.add_argument("--models", type=str, nargs="+", default=["lr", "rf", "lgbm"],
                    help="Список моделей: lr rf lgbm")
    ap.add_argument("--scale", action="store_true", help="Масштабировать признаки (StandardScaler; нужно для LR)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=0, help="0 или None => максимальный параллелизм")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    outdir = (root / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    log_path = outdir / "train_log.txt"
    with open(log_path, "w", encoding="utf-8") as logf:
        log("=== 10_4_train_baseline.py ===", logf)
        log(f"root={root}", logf)
        log(f"dataset={args.dataset}", logf)
        log(f"features={args.features}", logf)
        log(f"models={args.models}", logf)
        log(f"scale={args.scale}", logf)
        log(f"seed={args.seed}", logf)

        ds_path = (root / args.dataset) if not Path(args.dataset).is_absolute() else Path(args.dataset)
        ft_path = (root / args.features) if not Path(args.features).is_absolute() else Path(args.features)

        # 1) Загрузка
        log("[LOAD] dataset_labeled", logf)
        ds = safe_read_parquet(ds_path)
        # ожидаем колонки: subject_id, session_id, t_center, label (+ сервисные)
        base_cols = {"subject_id", "session_id", "t_center", "label"}
        missing = base_cols - set(ds.columns)
        if missing:
            raise RuntimeError(f"В dataset_labeled отсутствуют колонки: {missing}")

        log("[LOAD] segments_with_features", logf)
        feats = safe_read_parquet(ft_path)
        if not {"subject_id", "session_id", "t_center"}.issubset(feats.columns):
            raise RuntimeError("В segments_with_features нет ключевых колонок: subject_id, session_id, t_center")

        # 2) Merge фичей с метками
        log("[MERGE] соединяем фичи и метки по (subject_id, session_id, t_center)", logf)
        df = pd.merge(
            feats, ds[["subject_id", "session_id", "t_center", "label"]],
            on=["subject_id", "session_id", "t_center"], how="inner"
        )

        # 3) Фильтруем только размеченные окна (label != -1)
        before = len(df)
        df = df.loc[df["label"] != -1].copy()
        after = len(df)
        log(f"[FILTER] отброшено label == -1: {before - after} строк (оставлено {after})", logf)

        # 3.1) ДОПОЛНИТЕЛЬНАЯ ФИЛЬТРАЦИЯ: УДАЛЯЕМ NaN В МЕТКАХ
        before_nan = len(df)
        df = df[df["label"].notna()].copy()
        after_nan = len(df)
        if before_nan != after_nan:
            log(f"[FILTER] дополнительно отброшено NaN в label: {before_nan - after_nan} строк (оставлено {after_nan})",
                logf)

        # Блокируем типы
        for c in ["subject_id", "session_id"]:
            if c in df.columns:
                df[c] = df[c].astype("category")

        # 4) Выбор и очистка признаков
        feature_cols = pick_feature_columns(df)
        if len(feature_cols) == 0:
            raise RuntimeError("Не найдены колонки-признаки. Проверьте segments_with_features.parquet")

        X = df[feature_cols]
        y = df["label"].astype(int)
        subjects = df["subject_id"].astype(str)
        sessions = df["session_id"].astype(str)

        log(f"[INFO] samples={len(df)}  features={len(feature_cols)}  subjects={subjects.nunique()}", logf)
        log(f"[DEBUG] Распределение классов:\n{y.value_counts().sort_index()}", logf)
        log(f"[DEBUG] NaN в y: {y.isna().sum()}", logf)

        log("[CLEAN] очистка признаков", logf)
        X_clean, dropped_nan, dropped_const = clean_features(X, logf=logf)
        log(f"[CLEAN] итоговое количество признаков: {X_clean.shape[1]}", logf)

        # сохраняем список итоговых фичей
        used_cols = X_clean.columns.tolist()
        (outdir / "columns_used.json").write_text(json.dumps(used_cols, ensure_ascii=False, indent=2), encoding="utf-8")

        # 5) Масштабирование (по всему трейн на каждом фолде)
        need_scale = args.scale

        # 6) LOSO
        uniq_subjects = subjects.unique()
        log(f"[CV] LOSO по {len(uniq_subjects)} субъектам: {list(uniq_subjects)}", logf)

        all_rows = []
        preds_frames = {m: [] for m in args.models}
        feature_importances = {m: [] for m in args.models}
        rng = check_random_state(args.seed)

        for left_out, train_mask, test_mask in loso_splits(subjects):
            n_tr, n_te = train_mask.sum(), test_mask.sum()
            if n_te == 0 or n_tr == 0:
                log(f"[CV] skip subject={left_out}: train={n_tr} test={n_te}", logf)
                continue

            log(f"[CV] subject={left_out}: train={n_tr}, test={n_te}", logf)
            X_tr = X_clean.iloc[train_mask]
            y_tr = y.iloc[train_mask]
            X_te = X_clean.iloc[test_mask]
            y_te = y.iloc[test_mask]

            scaler = None
            if need_scale:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_te = scaler.transform(X_te)
            else:
                # sklearn требует numpy массивы
                X_tr = X_tr.values
                X_te = X_te.values

            for mk in args.models:
                if mk == "lgbm" and not HAS_LGB:
                    log("[WARN] LightGBM недоступен — пропускаем", logf)
                    continue
                try:
                    clf, y_pred, y_proba, metrics = train_and_eval(
                        mk, X_tr, y_tr, X_te, y_te, seed=args.seed, n_jobs=args.n_jobs, logf=logf
                    )
                except Exception as e:
                    log(f"[ERROR] model={mk} fold={left_out}: {repr(e)}", logf)
                    continue

                row = {"left_out_subject": str(left_out), "model": mk}
                row.update(metrics)
                all_rows.append(row)
                log(f"[RESULT] {mk} на subject {left_out}: accuracy={metrics['accuracy']:.4f}, f1_macro={metrics['macro_f1']:.4f}",
                    logf)

                # Сохраним предсказания
                fold_df = pd.DataFrame({
                    "subject_id": subjects.iloc[test_mask].values,
                    "session_id": sessions.iloc[test_mask].values,
                    "true": y_te,
                    "pred": y_pred
                })
                # вероятности (если есть)
                if y_proba is not None:
                    # имена классов
                    classes = clf.classes_
                    for i, c in enumerate(classes):
                        fold_df[f"proba_{c}"] = y_proba[:, i]
                preds_frames[mk].append(fold_df)

                # Важности признаков
                if mk in ("rf", "lgbm"):
                    try:
                        if mk == "rf":
                            importances = clf.feature_importances_
                        else:
                            importances = clf.booster_.feature_importance(importance_type="gain")

                        # Сохраняем важности для каждого фолда
                        imp_df = pd.DataFrame({"feature": used_cols, "importance": importances})
                        imp_df = imp_df.sort_values("importance", ascending=False)
                        imp_df["fold"] = left_out
                        feature_importances[mk].append(imp_df)

                        # Сохраняем топ-50 признаков для этого фолда
                        imp_df.head(50).to_csv(outdir / f"feature_importances_{mk}_fold_{left_out}.csv", index=False,
                                               encoding="utf-8")
                    except Exception as e:
                        log(f"[WARN] Не удалось извлечь важности признаков для {mk}: {e}", logf)

        # Сохраняем агрегированные важности признаков
        for mk, imp_list in feature_importances.items():
            if imp_list:
                imp_combined = pd.concat(imp_list, ignore_index=True)
                # Средняя важность по всем фолдам
                imp_mean = imp_combined.groupby("feature")["importance"].mean().reset_index()
                imp_mean = imp_mean.sort_values("importance", ascending=False)
                imp_mean.to_csv(outdir / f"feature_importances_{mk}_mean.csv", index=False, encoding="utf-8")
                log(f"[SAVE] feature_importances_{mk}_mean.csv", logf)

        # Итоговые метрики
        if not all_rows:
            log("[FATAL] Нет результатов валидации. Проверьте входные данные.", logf)
            sys.exit(1)

        metrics_df = pd.DataFrame(all_rows)

        # Детальная статистика по моделям
        log("\n[RESULTS] Итоговые метрики по моделям:", logf)
        for model in metrics_df["model"].unique():
            model_data = metrics_df[metrics_df["model"] == model]
            log(f"[RESULTS] {model}:", logf)
            for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"]:
                if metric in model_data.columns:
                    mean_val = model_data[metric].mean()
                    std_val = model_data[metric].std()
                    log(f"  {metric}: {mean_val:.4f} ± {std_val:.4f}", logf)

        # усреднение по субъектам
        summary = metrics_df.groupby("model")[
            ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"]].mean().reset_index()
        summary["left_out_subject"] = "MEAN"
        summary = summary[metrics_df.columns]  # привести к тем же колонкам

        metrics_out = pd.concat([metrics_df, summary], ignore_index=True)
        metrics_out.to_csv(outdir / "metrics_loso.csv", index=False, encoding="utf-8")
        log(f"[SAVE] metrics_loso.csv → {outdir / 'metrics_loso.csv'}", logf)

        # Сохранение предсказаний
        for mk, frames in preds_frames.items():
            if not frames:
                continue
            p = pd.concat(frames, ignore_index=True)
            p.to_parquet(outdir / f"preds_{mk}.parquet", index=False)
            log(f"[SAVE] preds_{mk}.parquet", logf)

        log("Готово ✅", logf)
        log(f"Результаты сохранены в: {outdir}", logf)


if __name__ == "__main__":
    pd.set_option("future.no_silent_downcasting", True)
    # более устойчивое чтение чисел
    pd.options.mode.use_inf_as_na = True
    main()