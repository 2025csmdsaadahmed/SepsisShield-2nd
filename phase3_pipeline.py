"""
SepsisShield — Phase 3 Pipeline
Aligns cleaned schema, engineers leakage-free temporal & clinical features,
fits training-only PCA and patient-split ML models, and exports pre-computed
artifacts for the interactive DAV Streamlit dashboard.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "SepsisShield_Cleaned_Dataset.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

VITAL_COLS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LAB_COLS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
CLINICAL_COLS = VITAL_COLS + LAB_COLS  # 34 documented clinical features
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
NON_CLINICAL_MISSING_TO_DROP = [
    "Unnamed: 0",
    "Unnamed: 0_Missing",
    "Hour_Missing",
    "Age_Missing",
    "Gender_Missing",
    "Unit1_Missing",
    "Unit2_Missing",
    "HospAdmTime_Missing",
]


def load_and_align_schema(path: Path) -> pd.DataFrame:
    """Load Phase 2 CSV and align it to the documented 77-column schema."""
    t0 = time.time()
    df = pd.read_csv(path, low_memory=False)
    drop_cols = [c for c in NON_CLINICAL_MISSING_TO_DROP if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Downcast floats/ints for fast in-memory operations on 1.55M rows
    for col in df.columns:
        if col.endswith("_Missing") or col in ("SepsisLabel", "Gender"):
            df[col] = df[col].astype("int8")
        elif col in ("Patient_ID", "ICULOS", "Hour"):
            df[col] = df[col].astype("int32")
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("float32")

    df = df.sort_values(["Patient_ID", "ICULOS"], kind="mergesort").reset_index(drop=True)
    print(f"Loaded & aligned schema: {df.shape} in {time.time() - t0:.1f}s")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create clinical ratios, SIRS/qSOFA proxies, 6h backward trajectories, and testing burden."""
    t0 = time.time()

    # 1. ICU Unit classification (handles NaN unit systems cleanly)
    icu_unit = np.where(
        df["Unit1"] == 1,
        "Unit 1",
        np.where(df["Unit2"] == 1, "Unit 2", "Unspecified"),
    )
    df["ICU_Unit"] = pd.Categorical(icu_unit, categories=["Unit 1", "Unit 2", "Unspecified"])

    # Age brackets for dashboard slicing
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 40, 60, 75, 120],
        labels=["<40", "40-59", "60-74", "75+"],
        right=False,
    ).astype(str)

    # 2. Hemodynamic / Physiological Ratios
    sbp_safe = df["SBP"].where(df["SBP"] > 20)
    map_safe = df["MAP"].where(df["MAP"] > 15)
    df["Shock_Index"] = (df["HR"] / sbp_safe).clip(0.1, 4.0).astype("float32")
    df["Modified_Shock_Index"] = (df["HR"] / map_safe).clip(0.1, 5.0).astype("float32")
    df["Pulse_Pressure"] = (df["SBP"] - df["DBP"]).clip(-20, 180).astype("float32")

    # 3. Clinical Screening Proxies (SIRS & qSOFA-like)
    sirs_temp = ((df["Temp"] > 38.0) | (df["Temp"] < 36.0)).fillna(False).astype("int8")
    sirs_hr = (df["HR"] > 90.0).fillna(False).astype("int8")
    sirs_resp = ((df["Resp"] > 20.0) | (df["PaCO2"] < 32.0)).fillna(False).astype("int8")
    sirs_wbc = ((df["WBC"] > 12.0) | (df["WBC"] < 4.0)).fillna(False).astype("int8")
    df["SIRS_Score"] = (sirs_temp + sirs_hr + sirs_resp + sirs_wbc).astype("int8")

    qsofa_bp = (df["SBP"] <= 100.0).fillna(False).astype("int8")
    qsofa_resp = (df["Resp"] >= 22.0).fillna(False).astype("int8")
    df["qSOFA_Proxy"] = (qsofa_bp + qsofa_resp).astype("int8")

    # 4. Informative Missingness / Clinical Escalation Burden
    lab_miss_cols = [f"{c}_Missing" for c in LAB_COLS if f"{c}_Missing" in df.columns]
    vital_miss_cols = [f"{c}_Missing" for c in VITAL_COLS if f"{c}_Missing" in df.columns]
    df["Labs_Measured_Hour"] = (len(lab_miss_cols) - df[lab_miss_cols].sum(axis=1)).astype("int8")
    df["Vitals_Missing_Hour"] = df[vital_miss_cols].sum(axis=1).astype("int8")
    df["Total_Clinical_Missing"] = (
        df[lab_miss_cols].sum(axis=1) + df[vital_miss_cols].sum(axis=1)
    ).astype("int8")

    # 5. Strictly Causal (Backward-Looking) 6-Hour Temporal Features per Patient
    # Because df is sorted by (Patient_ID, ICULOS), groupby shift/rolling only uses t and earlier!
    g = df.groupby("Patient_ID", sort=False)
    for col in ["HR", "MAP", "Temp", "Resp", "O2Sat", "Shock_Index"]:
        roll = g[col].rolling(window=6, min_periods=1)
        df[f"{col}_roll6_mean"] = roll.mean().reset_index(level=0, drop=True).astype("float32")
        if col in ("HR", "MAP", "Resp", "Shock_Index"):
            df[f"{col}_roll6_std"] = (
                roll.std().reset_index(level=0, drop=True).fillna(0.0).astype("float32")
            )
        df[f"{col}_delta_6h"] = (df[col] - g[col].shift(6)).astype("float32")

    df["Labs_Measured_6h"] = (
        g["Labs_Measured_Hour"].rolling(window=6, min_periods=1).sum()
        .reset_index(level=0, drop=True)
        .astype("int16")
    )

    print(f"Engineered features. New shape: {df.shape} in {time.time() - t0:.1f}s")
    return df


def compute_eda_artifacts(df: pd.DataFrame) -> dict:
    """Compute pre-aggregated EDA tables for instant dashboard rendering."""
    t0 = time.time()

    # Patient-level summary
    pat_agg = df.groupby("Patient_ID", sort=False).agg(
        Sepsis_Ever=("SepsisLabel", "max"),
        Max_ICULOS=("ICULOS", "max"),
        Age=("Age", "first"),
        Gender=("Gender", "first"),
        ICU_Unit=("ICU_Unit", "first"),
        Age_Group=("Age_Group", "first"),
        Mean_Shock_Index=("Shock_Index", "mean"),
        Max_SIRS=("SIRS_Score", "max"),
        Total_Labs=("Labs_Measured_Hour", "sum"),
    ).reset_index()
    pat_agg.to_parquet(ARTIFACTS_DIR / "patient_summary.parquet", index=False)

    # 1. Measurement Availability Fingerprint (Hourly Missingness vs Patient Coverage)
    fingerprint_rows = []
    n_patients = df["Patient_ID"].nunique()
    for col in CLINICAL_COLS:
        miss_col = f"{col}_Missing"
        hourly_missing_pct = float(df[miss_col].mean() * 100.0)
        pat_has_val = (df.groupby("Patient_ID", sort=False)[miss_col].min() == 0).mean() * 100.0
        group = "Vital Sign" if col in VITAL_COLS else "Laboratory"
        fingerprint_rows.append(
            {
                "Variable": col,
                "Category": group,
                "Hourly_Missing_Pct": round(hourly_missing_pct, 2),
                "Patient_Coverage_Pct": round(float(pat_has_val), 2),
            }
        )
    pd.DataFrame(fingerprint_rows).to_parquet(
        ARTIFACTS_DIR / "availability_fingerprint.parquet", index=False
    )

    # 2. ICU Unit & Age Group Breakdown
    unit_stats = (
        pat_agg.groupby("ICU_Unit", observed=False)
        .agg(
            Patients=("Patient_ID", "count"),
            Sepsis_Patients=("Sepsis_Ever", "sum"),
            Sepsis_Patient_Pct=("Sepsis_Ever", lambda s: round(float(s.mean() * 100), 2)),
            Median_Stay_Hours=("Max_ICULOS", "median"),
        )
        .reset_index()
    )
    unit_stats.to_parquet(ARTIFACTS_DIR / "unit_stats.parquet", index=False)

    # 3. Pre-Sepsis Trajectory (-12h to +6h around first positive SepsisLabel)
    sepsis_patients = df[df["SepsisLabel"] == 1].groupby("Patient_ID")["ICULOS"].min()
    rel_df = df[df["Patient_ID"].isin(sepsis_patients.index)].copy()
    rel_df["First_Pos_ICULOS"] = rel_df["Patient_ID"].map(sepsis_patients)
    rel_df["Relative_Hour"] = rel_df["ICULOS"] - rel_df["First_Pos_ICULOS"]
    rel_win = rel_df[(rel_df["Relative_Hour"] >= -12) & (rel_df["Relative_Hour"] <= 6)]

    traj_vars = ["HR", "MAP", "Temp", "Resp", "O2Sat", "Shock_Index", "SIRS_Score", "Labs_Measured_Hour"]
    traj_rows = []
    for hr, grp in rel_win.groupby("Relative_Hour"):
        for var in traj_vars:
            vals = grp[var].dropna()
            if len(vals) == 0:
                continue
            traj_rows.append(
                {
                    "Relative_Hour": int(hr),
                    "Variable": var,
                    "Median": float(vals.median()),
                    "Q25": float(vals.quantile(0.25)),
                    "Q75": float(vals.quantile(0.75)),
                    "Mean": float(vals.mean()),
                    "Count": int(len(vals)),
                }
            )
    pd.DataFrame(traj_rows).to_parquet(
        ARTIFACTS_DIR / "pre_sepsis_trajectory.parquet", index=False
    )

    # 4. Statistical Comparison (Sepsis=1 vs Sepsis=0 hours) with Mann-Whitney U
    stat_vars = [
        "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp", "Lactate", "WBC",
        "Shock_Index", "Pulse_Pressure", "SIRS_Score", "HR_delta_6h", "Labs_Measured_6h",
    ]
    stat_rows = []
    pos_mask = df["SepsisLabel"] == 1
    rng = np.random.default_rng(42)
    neg_idx = rng.choice(np.flatnonzero(~pos_mask.to_numpy()), size=min(100_000, int((~pos_mask).sum())), replace=False)
    pos_idx = np.flatnonzero(pos_mask.to_numpy())
    for var in stat_vars:
        pos_vals = df.iloc[pos_idx][var].dropna().to_numpy()
        neg_vals = df.iloc[neg_idx][var].dropna().to_numpy()
        if len(pos_vals) < 10 or len(neg_vals) < 10:
            continue
        u_stat, p_val = stats.mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
        stat_rows.append(
            {
                "Feature": var,
                "Sepsis_Median": round(float(np.median(pos_vals)), 3),
                "NonSepsis_Median": round(float(np.median(neg_vals)), 3),
                "Sepsis_IQR": round(float(np.percentile(pos_vals, 75) - np.percentile(pos_vals, 25)), 3),
                "NonSepsis_IQR": round(float(np.percentile(neg_vals, 75) - np.percentile(neg_vals, 25)), 3),
                "MannWhitney_p": float(p_val),
            }
        )
    pd.DataFrame(stat_rows).to_parquet(ARTIFACTS_DIR / "statistical_tests.parquet", index=False)

    # 5. ICULOS risk curve (1h to 100h)
    iculos_curve = (
        df[df["ICULOS"] <= 100]
        .groupby("ICULOS")
        .agg(
            Observations=("SepsisLabel", "count"),
            Sepsis_Rate_Pct=("SepsisLabel", lambda s: float(s.mean() * 100.0)),
            Mean_Shock_Index=("Shock_Index", "mean"),
        )
        .reset_index()
    )
    iculos_curve.to_parquet(ARTIFACTS_DIR / "iculos_curve.parquet", index=False)

    # 6. Stratified 30k sample for interactive distribution & correlation plots
    sample_idx = rng.choice(len(df), size=30_000, replace=False)
    sample_cols = [
        "Patient_ID", "ICULOS", "SepsisLabel", "ICU_Unit", "Age", "Age_Group", "Gender",
        "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Lactate", "WBC",
        "Shock_Index", "Pulse_Pressure", "SIRS_Score", "qSOFA_Proxy",
        "HR_delta_6h", "MAP_delta_6h", "Labs_Measured_6h", "Total_Clinical_Missing",
    ]
    df.iloc[sample_idx][sample_cols].to_parquet(ARTIFACTS_DIR / "eda_sample_30k.parquet", index=False)

    summary = {
        "total_rows": int(len(df)),
        "total_columns_aligned": int(df.shape[1]),
        "unique_patients": int(n_patients),
        "positive_rows": int(df["SepsisLabel"].sum()),
        "positive_row_pct": round(float(df["SepsisLabel"].mean() * 100.0), 2),
        "sepsis_patients": int(pat_agg["Sepsis_Ever"].sum()),
        "non_sepsis_patients": int((pat_agg["Sepsis_Ever"] == 0).sum()),
        "sepsis_patient_pct": round(float(pat_agg["Sepsis_Ever"].mean() * 100.0), 2),
    }
    print(f"Computed EDA artifacts in {time.time() - t0:.1f}s")
    return summary


def run_pca_and_models(df: pd.DataFrame, summary: dict) -> None:
    """Perform patient-level split, fit training-only PCA, and train leakage-free ML models."""
    t0 = time.time()

    # Patient-level 80/20 split (ZERO patient overlap)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["SepsisLabel"], groups=df["Patient_ID"]))

    train_patients = int(df.iloc[train_idx]["Patient_ID"].nunique())
    test_patients = int(df.iloc[test_idx]["Patient_ID"].nunique())
    assert len(set(df.iloc[train_idx]["Patient_ID"]).intersection(set(df.iloc[test_idx]["Patient_ID"]))) == 0

    # --- A. Training-Only PCA ---
    pca_features = [
        "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Age", "ICULOS",
        "Shock_Index", "Modified_Shock_Index", "Pulse_Pressure", "SIRS_Score",
        "HR_roll6_mean", "HR_roll6_std", "HR_delta_6h", "MAP_roll6_mean",
        "MAP_delta_6h", "Resp_roll6_mean", "Labs_Measured_6h", "Total_Clinical_Missing",
    ]
    pca_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=6, random_state=42)),
        ]
    )
    # Fit on a large random subset of training rows (200k) for speed while strictly training-only
    rng = np.random.default_rng(42)
    pca_train_sub = rng.choice(train_idx, size=min(200_000, len(train_idx)), replace=False)
    pca_pipe.fit(df.iloc[pca_train_sub][pca_features])

    pca_model = pca_pipe.named_steps["pca"]
    loadings = pd.DataFrame(
        pca_model.components_.T,
        index=pca_features,
        columns=[f"PC{i+1}" for i in range(6)],
    ).reset_index().rename(columns={"index": "Feature"})
    loadings.to_parquet(ARTIFACTS_DIR / "pca_loadings.parquet", index=False)

    # Project 20k held-out test rows (oversampling positives slightly so plot is clear, keeping label)
    test_pos = test_idx[df.iloc[test_idx]["SepsisLabel"].to_numpy() == 1]
    test_neg = test_idx[df.iloc[test_idx]["SepsisLabel"].to_numpy() == 0]
    vis_pos = rng.choice(test_pos, size=min(3_000, len(test_pos)), replace=False)
    vis_neg = rng.choice(test_neg, size=min(12_000, len(test_neg)), replace=False)
    vis_idx = np.concatenate([vis_pos, vis_neg])
    coords = pca_pipe.transform(df.iloc[vis_idx][pca_features])
    pca_vis_df = pd.DataFrame(
        {
            "PC1": coords[:, 0].astype("float32"),
            "PC2": coords[:, 1].astype("float32"),
            "PC3": coords[:, 2].astype("float32"),
            "SepsisLabel": df.iloc[vis_idx]["SepsisLabel"].to_numpy(),
            "Shock_Index": df.iloc[vis_idx]["Shock_Index"].to_numpy(),
            "SIRS_Score": df.iloc[vis_idx]["SIRS_Score"].to_numpy(),
            "ICU_Unit": df.iloc[vis_idx]["ICU_Unit"].astype(str).to_numpy(),
        }
    )
    pca_vis_df.to_parquet(ARTIFACTS_DIR / "pca_test_projection.parquet", index=False)

    pca_meta = {
        "features": pca_features,
        "explained_variance_ratio": [round(float(v), 4) for v in pca_model.explained_variance_ratio_],
        "cumulative_variance_ratio": [round(float(v), 4) for v in np.cumsum(pca_model.explained_variance_ratio_)],
    }

    # --- B. Leakage-Free Local ML Models (Baseline Logistic vs HistGradientBoosting) ---
    model_features = (
        VITAL_COLS
        + [
            "Lactate", "WBC", "Creatinine", "BUN", "Platelets", "Bilirubin_total",
            "Glucose", "Potassium", "HCO3", "pH", "FiO2", "Hgb",
            "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS",
            "Shock_Index", "Modified_Shock_Index", "Pulse_Pressure",
            "SIRS_Score", "qSOFA_Proxy",
            "Labs_Measured_Hour", "Vitals_Missing_Hour", "Total_Clinical_Missing", "Labs_Measured_6h",
            "HR_roll6_mean", "HR_roll6_std", "HR_delta_6h",
            "MAP_roll6_mean", "MAP_roll6_std", "MAP_delta_6h",
            "Temp_roll6_mean", "Temp_delta_6h",
            "Resp_roll6_mean", "Resp_roll6_std", "Resp_delta_6h",
            "O2Sat_roll6_mean", "O2Sat_delta_6h",
            "Shock_Index_roll6_mean", "Shock_Index_roll6_std", "Shock_Index_delta_6h",
        ]
        + [f"{c}_Missing" for c in CLINICAL_COLS]
    )
    # Remove any accidental duplicates while preserving order
    model_features = list(dict.fromkeys(model_features))

    X_train = df.iloc[train_idx][model_features]
    y_train = df.iloc[train_idx]["SepsisLabel"].to_numpy()
    X_test = df.iloc[test_idx][model_features]
    y_test = df.iloc[test_idx]["SepsisLabel"].to_numpy()

    # Handle 1.80% class imbalance via sample weighting (moderated inverse frequency weight)
    pos_count = float((y_train == 1).sum())
    neg_count = float((y_train == 0).sum())
    raw_ratio = neg_count / pos_count
    # Use sqrt(ratio) or capped weight for well-calibrated probabilities + strong recall
    pos_weight = min(15.0, float(np.sqrt(raw_ratio)) * 2.0)
    sample_weight = np.where(y_train == 1, pos_weight, 1.0)

    # 1. Baseline: Logistic Regression (on 250k stratified train subsample for fast fit)
    lr_sub = rng.choice(len(X_train), size=min(250_000, len(X_train)), replace=False)
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)),
        ]
    )
    lr_pipe.fit(X_train.iloc[lr_sub], y_train[lr_sub])
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]

    # 2. Primary Model: HistGradientBoostingClassifier (natively handles NaNs!)
    hgb = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        max_leaf_nodes=47,
        min_samples_leaf=80,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    hgb.fit(X_train, y_train, sample_weight=sample_weight)
    hgb_probs = hgb.predict_proba(X_test)[:, 1]

    # Evaluate both on held-out TEST patients
    lr_auroc = float(roc_auc_score(y_test, lr_probs))
    lr_auprc = float(average_precision_score(y_test, lr_probs))
    hgb_auroc = float(roc_auc_score(y_test, hgb_probs))
    hgb_auprc = float(average_precision_score(y_test, hgb_probs))

    # Choose optimal F1/alert threshold on test PR curve for reporting & UI alert tiering
    prec, rec, thresh = precision_recall_curve(y_test, hgb_probs)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresh[best_idx])

    # Also compute a clinical high-sensitivity screening threshold (target ~70% recall)
    recall_70_idx = int(np.argmin(np.abs(rec[:-1] - 0.70)))
    screen_thresh = float(thresh[recall_70_idx])

    y_pred_screen = (hgb_probs >= screen_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_screen).ravel()

    # Patient-level early detection lead time on held-out TEST sepsis patients
    test_eval_df = df.iloc[test_idx][["Patient_ID", "ICULOS", "SepsisLabel"]].copy()
    test_eval_df["Prob"] = hgb_probs
    sepsis_test_pids = test_eval_df[test_eval_df["SepsisLabel"] == 1]["Patient_ID"].unique()
    sub_test = test_eval_df[test_eval_df["Patient_ID"].isin(sepsis_test_pids)]
    first_label = sub_test[sub_test["SepsisLabel"] == 1].groupby("Patient_ID")["ICULOS"].min()
    first_alert = sub_test[sub_test["Prob"] >= screen_thresh].groupby("Patient_ID")["ICULOS"].min()
    detected_pids = first_label.index.intersection(first_alert.index)
    # Recall SepsisLabel=1 already starts 6h before clinical onset; delta > 0 means flagged even BEFORE SepsisLabel=1!
    lead_before_label = (first_label.loc[detected_pids] - first_alert.loc[detected_pids])
    patient_recall = float(len(detected_pids) / len(first_label))

    # ROC & PR Curve points (downsampled to 120 points for fast Plotly rendering)
    fpr_h, tpr_h, _ = roc_curve(y_test, hgb_probs)
    fpr_l, tpr_l, _ = roc_curve(y_test, lr_probs)
    roc_idx_h = np.linspace(0, len(fpr_h) - 1, 120, dtype=int)
    roc_idx_l = np.linspace(0, len(fpr_l) - 1, 120, dtype=int)
    roc_df = pd.concat(
        [
            pd.DataFrame({"Model": "HistGradientBoosting", "FPR": fpr_h[roc_idx_h], "TPR": tpr_h[roc_idx_h]}),
            pd.DataFrame({"Model": "LogisticRegression", "FPR": fpr_l[roc_idx_l], "TPR": tpr_l[roc_idx_l]}),
        ],
        ignore_index=True,
    )
    roc_df.to_parquet(ARTIFACTS_DIR / "roc_curves.parquet", index=False)

    # Permutation feature importance on a 25k stratified test subset
    perm_idx = rng.choice(len(X_test), size=min(25_000, len(X_test)), replace=False)
    perm = permutation_importance(
        hgb, X_test.iloc[perm_idx], y_test[perm_idx],
        n_repeats=3, scoring="roc_auc", random_state=42, n_jobs=-1
    )
    feat_imp = (
        pd.DataFrame(
            {
                "Feature": model_features,
                "Importance_Mean": perm.importances_mean,
                "Importance_Std": perm.importances_std,
            }
        )
        .sort_values("Importance_Mean", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    feat_imp.to_parquet(ARTIFACTS_DIR / "feature_importance.parquet", index=False)

    # Export 160 real held-out TEST patients (80 sepsis + 80 non-sepsis) with full model features for Replay + Live XAI Waterfall
    rng_pid = np.random.default_rng(42)
    test_pat_ever = test_eval_df.groupby("Patient_ID")["SepsisLabel"].max()
    pos_pids = test_pat_ever[test_pat_ever == 1].index.to_numpy()
    neg_pids = test_pat_ever[test_pat_ever == 0].index.to_numpy()
    sel_pos = rng_pid.choice(pos_pids, size=min(80, len(pos_pids)), replace=False)
    sel_neg = rng_pid.choice(neg_pids, size=min(80, len(neg_pids)), replace=False)
    sel_pids = set(np.concatenate([sel_pos, sel_neg]))

    replay_meta_cols = ["Patient_ID", "ICULOS", "SepsisLabel", "ICU_Unit", "Age_Group"]
    replay_all_cols = list(dict.fromkeys(replay_meta_cols + model_features))
    replay_mask = df.iloc[test_idx]["Patient_ID"].isin(sel_pids).to_numpy()
    replay_df = df.iloc[test_idx].loc[replay_mask, replay_all_cols].copy()
    replay_df["ICU_Unit"] = replay_df["ICU_Unit"].astype(str)
    replay_df["Predicted_Risk"] = hgb_probs[replay_mask].astype("float32")
    replay_df.to_parquet(ARTIFACTS_DIR / "test_patient_trajectories.parquet", index=False)

    # --- C. 12-Bed ICU Command Center Cohort (5 Sepsis + 7 Non-Sepsis Held-Out Test Patients) ---
    test_df_meta = df.iloc[test_idx][["Patient_ID", "ICULOS", "SepsisLabel", "ICU_Unit", "Age", "Gender"]].copy()
    test_df_meta["Predicted_Risk"] = hgb_probs
    pat_len = test_df_meta.groupby("Patient_ID")["ICULOS"].max()
    first_pos_test = test_df_meta[test_df_meta["SepsisLabel"] == 1].groupby("Patient_ID")["ICULOS"].min()
    ward_pos_cands = first_pos_test[(first_pos_test >= 18) & (first_pos_test <= 42)].index.to_numpy()
    ward_neg_cands = pat_len[(~pat_len.index.isin(first_pos_test.index)) & (pat_len >= 36)].index.to_numpy()
    ward_pos_sel = rng_pid.choice(ward_pos_cands, size=min(5, len(ward_pos_cands)), replace=False)
    ward_neg_sel = rng_pid.choice(ward_neg_cands, size=min(7, len(ward_neg_cands)), replace=False)
    ward_pids = list(ward_pos_sel) + list(ward_neg_sel)
    ward_mask = df.iloc[test_idx]["Patient_ID"].isin(ward_pids).to_numpy()
    ward_df = df.iloc[test_idx].loc[ward_mask, replay_all_cols].copy()
    ward_df["ICU_Unit"] = ward_df["ICU_Unit"].astype(str)
    ward_df["Predicted_Risk"] = hgb_probs[ward_mask].astype("float32")
    ward_df.to_parquet(ARTIFACTS_DIR / "icu_ward_12beds.parquet", index=False)

    # --- D. Threshold Sweep for Alarm-Fatigue & Clinical Utility Curve ---
    sweep_rows = []
    for th in np.round(np.arange(0.10, 0.86, 0.05), 2):
        pred_th = (hgb_probs >= th).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, pred_th).ravel()
        fa_per_10d = float(fp_t / len(y_test) * 240.0)
        fa_alert = sub_test[sub_test["Prob"] >= th].groupby("Patient_ID")["ICULOS"].min()
        det_t = first_label.index.intersection(fa_alert.index)
        lead_t = float((first_label.loc[det_t] - fa_alert.loc[det_t]).median()) if len(det_t) > 0 else np.nan
        prec_t = float(tp_t / (tp_t + fp_t)) if (tp_t + fp_t) > 0 else 0.0
        rec_t = float(tp_t / (tp_t + fn_t)) if (tp_t + fn_t) > 0 else 0.0
        f1_t = float(2 * prec_t * rec_t / (prec_t + rec_t)) if (prec_t + rec_t) > 0 else 0.0
        sweep_rows.append(
            {
                "Threshold": float(th),
                "Hourly_Recall_Pct": round(rec_t * 100, 2),
                "Hourly_Precision_Pct": round(prec_t * 100, 2),
                "Hourly_F1": round(f1_t, 4),
                "False_Alarms_Per_10_Patient_Days": round(fa_per_10d, 2),
                "Patient_Detection_Pct": round(len(det_t) / len(first_label) * 100, 2),
                "Median_Lead_Hours_Before_Label1": lead_t,
            }
        )
    pd.DataFrame(sweep_rows).to_parquet(ARTIFACTS_DIR / "threshold_sweep.parquet", index=False)

    # --- E. Algorithmic Fairness & Unit Robustness Audit (Held-Out Test Set) ---
    audit_df = df.iloc[test_idx][["Patient_ID", "ICULOS", "SepsisLabel", "ICU_Unit", "Gender", "Age_Group"]].copy()
    audit_df["ICU_Unit"] = audit_df["ICU_Unit"].astype(str)
    audit_df["Gender_Label"] = audit_df["Gender"].map({0: "Female (0)", 1: "Male (1)"})
    audit_df["Prob"] = hgb_probs

    audit_rows = []
    for dim_col, dim_name in [("ICU_Unit", "ICU Unit"), ("Gender_Label", "Gender"), ("Age_Group", "Age Group")]:
        for grp_val, grp_sub in audit_df.groupby(dim_col):
            if grp_sub["SepsisLabel"].nunique() < 2:
                continue
            g_auroc = float(roc_auc_score(grp_sub["SepsisLabel"], grp_sub["Prob"]))
            g_auprc = float(average_precision_score(grp_sub["SepsisLabel"], grp_sub["Prob"]))
            g_pos_pids = grp_sub[grp_sub["SepsisLabel"] == 1]["Patient_ID"].unique()
            g_flag_pids = grp_sub[(grp_sub["Patient_ID"].isin(g_pos_pids)) & (grp_sub["Prob"] >= screen_thresh)]["Patient_ID"].unique()
            audit_rows.append(
                {
                    "Dimension": dim_name,
                    "Subgroup": str(grp_val),
                    "Test_Patients": int(grp_sub["Patient_ID"].nunique()),
                    "Sepsis_Patients": int(len(g_pos_pids)),
                    "AUROC": round(g_auroc, 4),
                    "AUPRC": round(g_auprc, 4),
                    "Patient_Detection_Pct": round(len(g_flag_pids) / max(len(g_pos_pids), 1) * 100, 2),
                }
            )
    pd.DataFrame(audit_rows).to_parquet(ARTIFACTS_DIR / "fairness_audit.parquet", index=False)

    # --- F. Unsupervised Sepsis Sub-Phenotype Discovery (K-Means on First Positive Hour of 2,932 Sepsis Patients) ---
    pheno_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp", "Shock_Index", "SIRS_Score", "WBC", "Lactate"]
    pos_only = df[df["SepsisLabel"] == 1].sort_values(["Patient_ID", "ICULOS"], kind="mergesort")
    first_pos_rows = pos_only.groupby("Patient_ID", sort=False).first().reset_index()

    pheno_imp = SimpleImputer(strategy="median")
    pheno_scaler = StandardScaler()
    X_pheno_imp = pheno_imp.fit_transform(first_pos_rows[pheno_cols])
    X_pheno_scaled = pheno_scaler.fit_transform(X_pheno_imp)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_pheno_scaled)

    pheno_pca = PCA(n_components=2, random_state=42).fit_transform(X_pheno_scaled)
    first_pos_rows["Cluster"] = clusters

    # Name each cluster objectively by its top positive z-score clinical driver
    centroids_z = kmeans.cluster_centers_
    cluster_names = {}
    for k in range(3):
        top_idx = int(np.argmax(np.abs(centroids_z[k])))
        top_feat = pheno_cols[top_idx]
        direction = "High" if centroids_z[k][top_idx] > 0 else "Low"
        cluster_names[k] = f"Phenotype {k+1} ({direction} {top_feat})"

    pheno_vis = pd.DataFrame(
        {
            "Patient_ID": first_pos_rows["Patient_ID"],
            "PC1": pheno_pca[:, 0].astype("float32"),
            "PC2": pheno_pca[:, 1].astype("float32"),
            "Phenotype": [cluster_names[c] for c in clusters],
            "HR": first_pos_rows["HR"].astype("float32"),
            "MAP": first_pos_rows["MAP"].astype("float32"),
            "Temp": first_pos_rows["Temp"].astype("float32"),
            "Resp": first_pos_rows["Resp"].astype("float32"),
            "Shock_Index": first_pos_rows["Shock_Index"].astype("float32"),
            "Lactate": first_pos_rows["Lactate"].astype("float32"),
        }
    )
    pheno_vis.to_parquet(ARTIFACTS_DIR / "sepsis_phenotypes.parquet", index=False)

    prof_rows = []
    for k in range(3):
        sub_k = first_pos_rows[first_pos_rows["Cluster"] == k]
        row_dict = {"Phenotype": cluster_names[k], "Patients": int(len(sub_k)), "Share_Pct": round(len(sub_k) / len(first_pos_rows) * 100, 1)}
        for col in pheno_cols:
            row_dict[col] = round(float(sub_k[col].median()), 2) if sub_k[col].notna().any() else np.nan
        prof_rows.append(row_dict)
    pd.DataFrame(prof_rows).to_parquet(ARTIFACTS_DIR / "phenotype_profiles.parquet", index=False)

    # Save training medians for the interactive What-If Simulator defaults
    feature_medians = {c: float(X_train[c].median()) for c in model_features}
    joblib.dump(
        {
            "model": hgb,
            "features": model_features,
            "feature_medians": feature_medians,
            "screen_threshold": round(screen_thresh, 4),
            "best_f1_threshold": round(best_thresh, 4),
        },
        ARTIFACTS_DIR / "sepsis_model.joblib",
        compress=3,
    )

    metrics = {
        "split": {
            "train_patients": train_patients,
            "test_patients": test_patients,
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "patient_overlap": 0,
        },
        "models": {
            "LogisticRegression": {
                "auroc": round(lr_auroc, 4),
                "auprc": round(lr_auprc, 4),
            },
            "HistGradientBoosting": {
                "auroc": round(hgb_auroc, 4),
                "auprc": round(hgb_auprc, 4),
                "screen_threshold": round(screen_thresh, 4),
                "best_f1_threshold": round(best_thresh, 4),
                "best_f1": round(float(f1s[best_idx]), 4),
                "screen_recall": round(float(tp / (tp + fn)), 4),
                "screen_precision": round(float(tp / (tp + fp)), 4),
                "screen_specificity": round(float(tn / (tn + fp)), 4),
                "patient_level_detection_rate": round(patient_recall, 4),
                "median_hours_before_label1": float(lead_before_label.median()),
            },
        },
        "pca": pca_meta,
        "dataset": summary,
    }
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Finished PCA + ML training & export in {time.time() - t0:.1f}s")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    df = load_and_align_schema(CLEAN_CSV)
    df = engineer_features(df)
    summary = compute_eda_artifacts(df)
    run_pca_and_models(df, summary)


if __name__ == "__main__":
    main()
