"""
SepsisShield — NIErnaya 2026 Grand Finale (Phase 3) Dashboard
Team OUTLIERS MINDS | DAV-26-065
Interactive Clinical Analytics, Sepsis Phenotypes, 12-Bed ICU Command Center,
Alarm-Fatigue Simulator, Fairness Audit & Local Explainable AI.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

st.set_page_config(
    page_title="SepsisShield | ICU Early Warning & Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

px.defaults.template = "plotly_white"

st.markdown(
    """
    <style>
    /* Clinical Hospital Canvas & Full-Width Spacing */
    .stApp {
        background-color: #F3F7FA;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.2rem !important;
    }
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 2.1rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 100% !important;
    }

    /* Deep Hospital Navy Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B2545 0%, #0F3156 100%);
        border-right: 1px solid #1E4268;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] .stMultiSelect [data-baseweb="tag"] {
        background-color: #0D9488 !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #133960 !important;
        border-color: #2B5784 !important;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background-color: rgba(13, 148, 136, 0.18) !important;
        border: 1px solid #14B8A6 !important;
        border-radius: 10px !important;
    }

    /* Hospital Command Header Banner */
    .hospital-banner {
        background: linear-gradient(110deg, #0B2545 0%, #0D9488 58%, #07152B 100%);
        border-radius: 14px;
        padding: 16px 24px;
        color: #FFFFFF;
        margin-bottom: 14px;
        box-shadow: 0 4px 16px rgba(11, 37, 69, 0.14);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .hospital-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        margin: 0;
        color: #FFFFFF;
    }
    .hospital-badges {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin-top: 10px;
    }
    .h-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #F8FAFC;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .h-badge-live {
        background: rgba(16, 185, 129, 0.22);
        border: 1px solid #34D399;
        color: #ECFDF5;
    }

    /* Pill Navigation Tabs */
    [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E6EFF6;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #D3E0EC;
    }
    [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px !important;
        padding: 8px 14px !important;
        font-weight: 600 !important;
        color: #334155 !important;
        border: none !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background-color: #0D9488 !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.28);
    }
    [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Clinical White KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DCE6F0;
        border-left: 4px solid #0D9488;
        border-radius: 12px;
        padding: 14px 16px;
        color: #0F172A;
        margin-bottom: 8px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.73rem;
        color: #64748B;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0B2545;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #0D9488;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Clinical 12-Bed Ward Cards */
    .bed-card {
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
        background-color: #FFFFFF;
        color: #0F172A;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }

    /* Dark Telemetry Card for Single-Bed Monitor */
    .monitor-card {
        background: linear-gradient(145deg, #0B1220 0%, #111C30 100%);
        border-radius: 12px;
        padding: 16px;
        color: #F8FAFC;
        box-shadow: 0 4px 14px rgba(11, 18, 32, 0.16);
    }

    /* Triage Legend Bar */
    .triage-legend {
        display: flex;
        gap: 16px;
        align-items: center;
        background: #FFFFFF;
        border: 1px solid #DCE6F0;
        border-radius: 10px;
        padding: 8px 14px;
        margin-bottom: 12px;
        font-size: 0.80rem;
        color: #334155;
        flex-wrap: wrap;
    }
    .dot {
        height: 10px;
        width: 10px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
    }

    /* Insights & Clinical Decision Boxes */
    .insight-box {
        background-color: #FFFFFF;
        border: 1px solid #DCE6F0;
        border-left: 5px solid #0284C7;
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        box-shadow: 0 1px 6px rgba(15, 23, 42, 0.04);
    }
    .decision-box {
        background-color: #FFFFFF;
        border: 1px solid #DCE6F0;
        border-left: 5px solid #0D9488;
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        box-shadow: 0 1px 6px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_bundle():
    return joblib.load(ARTIFACTS_DIR / "sepsis_model.joblib")


@st.cache_data
def load_artifacts():
    with open(ARTIFACTS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return {
        "metrics": metrics,
        "patient_summary": pd.read_parquet(ARTIFACTS_DIR / "patient_summary.parquet"),
        "fingerprint": pd.read_parquet(ARTIFACTS_DIR / "availability_fingerprint.parquet"),
        "unit_stats": pd.read_parquet(ARTIFACTS_DIR / "unit_stats.parquet"),
        "pre_traj": pd.read_parquet(ARTIFACTS_DIR / "pre_sepsis_trajectory.parquet"),
        "stat_tests": pd.read_parquet(ARTIFACTS_DIR / "statistical_tests.parquet"),
        "iculos_curve": pd.read_parquet(ARTIFACTS_DIR / "iculos_curve.parquet"),
        "eda_sample": pd.read_parquet(ARTIFACTS_DIR / "eda_sample_30k.parquet"),
        "pca_loadings": pd.read_parquet(ARTIFACTS_DIR / "pca_loadings.parquet"),
        "pca_proj": pd.read_parquet(ARTIFACTS_DIR / "pca_test_projection.parquet"),
        "roc_curves": pd.read_parquet(ARTIFACTS_DIR / "roc_curves.parquet"),
        "feat_imp": pd.read_parquet(ARTIFACTS_DIR / "feature_importance.parquet"),
        "replay_df": pd.read_parquet(ARTIFACTS_DIR / "test_patient_trajectories.parquet"),
        "ward_df": pd.read_parquet(ARTIFACTS_DIR / "icu_ward_12beds.parquet"),
        "thresh_sweep": pd.read_parquet(ARTIFACTS_DIR / "threshold_sweep.parquet"),
        "fairness": pd.read_parquet(ARTIFACTS_DIR / "fairness_audit.parquet"),
        "pheno_vis": pd.read_parquet(ARTIFACTS_DIR / "sepsis_phenotypes.parquet"),
        "pheno_prof": pd.read_parquet(ARTIFACTS_DIR / "phenotype_profiles.parquet"),
    }


XAI_CANDIDATES = [
    ("Shock_Index", "Shock Index (HR/SBP)"),
    ("HR", "Heart Rate"),
    ("HR_delta_6h", "6h HR Change"),
    ("SBP", "Systolic BP"),
    ("MAP", "Mean Arterial Pressure"),
    ("Temp", "Temperature"),
    ("Resp", "Respiratory Rate"),
    ("Resp_roll6_mean", "6h Mean Resp Rate"),
    ("O2Sat", "O2 Saturation"),
    ("SIRS_Score", "SIRS Proxy Score"),
    ("WBC", "WBC Count"),
    ("Lactate", "Lactate"),
    ("Labs_Measured_6h", "Labs Ordered (6h)"),
    ("ICULOS", "ICU Stay Hour"),
    ("Age", "Patient Age"),
    ("HospAdmTime", "Hospital Admit Offset"),
]


def compute_local_xai(row_series_or_dict, bundle: dict) -> tuple[float, pd.DataFrame]:
    """
    Compute local feature attributions in <5ms by replacing each key clinical feature
    with its training median (and restoring its Missing flag if lab/vital) in one batched call.
    """
    features = bundle["features"]
    medians = bundle["feature_medians"]
    base_vec = {f: row_series_or_dict.get(f, medians[f]) for f in features}

    batch_rows = [base_vec]
    labels = []
    for feat, display in XAI_CANDIDATES:
        if feat not in medians:
            continue
        mod = base_vec.copy()
        mod[feat] = medians[feat]
        miss_col = f"{feat}_Missing"
        if miss_col in medians:
            mod[miss_col] = medians[miss_col]
        batch_rows.append(mod)
        val = base_vec[feat]
        val_str = "Missing" if pd.isna(val) else f"{float(val):.2f}".rstrip("0").rstrip(".")
        labels.append((feat, f"{display} = {val_str}"))

    X_batch = pd.DataFrame(batch_rows)[features]
    probs = bundle["model"].predict_proba(X_batch)[:, 1]
    base_prob = float(probs[0])

    contrib_rows = []
    for idx, (feat, lbl) in enumerate(labels, start=1):
        delta_pct = (base_prob - float(probs[idx])) * 100.0
        contrib_rows.append(
            {
                "Feature_Display": lbl,
                "Delta_Pct": round(delta_pct, 2),
                "Direction": "Increases Risk" if delta_pct >= 0 else "Lowers Risk",
            }
        )
    df_xai = pd.DataFrame(contrib_rows)
    df_xai["Abs"] = df_xai["Delta_Pct"].abs()
    df_xai = df_xai.sort_values("Abs", ascending=False).head(8).sort_values("Delta_Pct", ascending=True)
    return base_prob, df_xai


def plot_xai_bar(df_xai: pd.DataFrame, title: str) -> go.Figure:
    fig = px.bar(
        df_xai,
        x="Delta_Pct",
        y="Feature_Display",
        color="Direction",
        orientation="h",
        color_discrete_map={"Increases Risk": "#ef4444", "Lowers Risk": "#10b981"},
        labels={"Delta_Pct": "Risk Shift vs. ICU Median (pct pts)", "Feature_Display": ""},
        title=title,
    )
    fig.add_vline(x=0, line_color="#6b7280", line_width=1)
    fig.update_layout(height=320, margin=dict(t=40, b=20, l=10, r=10), legend_title_text="")
    return fig


if not (ARTIFACTS_DIR / "metrics.json").exists():
    st.error("Artifacts not found. Run `python3 phase3_pipeline.py` first.")
    st.stop()

art = load_artifacts()
bundle = load_model_bundle()
metrics = art["metrics"]
pat_df = art["patient_summary"]
sample_df = art["eda_sample"]

@st.cache_data
def load_logo_b64(filename: str = "sepsisshield_logo.png") -> str:
    logo_path = BASE_DIR / "assets" / filename
    if not logo_path.exists():
        return ""
    return base64.b64encode(logo_path.read_bytes()).decode("ascii")


# --- SIDEBAR FILTERS ---
logo_b64 = load_logo_b64("sepsisshield_logo.png")
banner_logo_b64 = load_logo_b64("sepsisshield_banner_logo.png")
if logo_b64:
    st.sidebar.markdown(
        f'<div style="background:#FFFFFF; padding:10px 12px; border-radius:12px; margin-bottom:10px; box-shadow:0 2px 8px rgba(0,0,0,0.18); text-align:center;">'
        f'<img src="data:image/png;base64,{logo_b64}" style="width:100%; height:auto; display:block;" alt="SepsisShield Logo"/>'
        f'</div>',
        unsafe_allow_html=True,
    )
else:
    st.sidebar.title("🛡️ SepsisShield")
st.sidebar.caption("Team OUTLIERS MINDS • NIErnaya 2026 Grand Finale")

units_avail = ["Unit 1", "Unit 2", "Unspecified"]
sel_units = st.sidebar.multiselect("ICU Unit", units_avail, default=units_avail)

age_groups_avail = ["<40", "40-59", "60-74", "75+"]
sel_ages = st.sidebar.multiselect("Age Group", age_groups_avail, default=age_groups_avail)

gender_map = {"Female (0)": 0, "Male (1)": 1}
sel_gender_labels = st.sidebar.multiselect("Gender", list(gender_map.keys()), default=list(gender_map.keys()))
sel_genders = [gender_map[g] for g in sel_gender_labels]

cohort_opt = st.sidebar.radio("Cohort Focus", ["All Patients", "Sepsis Patients Only", "Non-Sepsis Patients Only"])

st.sidebar.divider()
st.sidebar.markdown("**Pipeline Integrity**")
st.sidebar.success(
    f"• {metrics['dataset']['total_rows']:,} hourly ICU rows\n"
    f"• {metrics['dataset']['unique_patients']:,} unique patients\n"
    f"• {metrics['split']['patient_overlap']} train/test patient overlap\n"
    f"• {metrics['dataset']['total_columns_aligned']} Phase 3 cols (77 aligned + 27 FE)"
)

f_pat = pat_df[
    pat_df["ICU_Unit"].astype(str).isin(sel_units)
    & pat_df["Age_Group"].astype(str).isin(sel_ages)
    & pat_df["Gender"].isin(sel_genders)
]
f_sample = sample_df[
    sample_df["ICU_Unit"].astype(str).isin(sel_units)
    & sample_df["Age_Group"].astype(str).isin(sel_ages)
    & sample_df["Gender"].isin(sel_genders)
]
if cohort_opt == "Sepsis Patients Only":
    f_pat = f_pat[f_pat["Sepsis_Ever"] == 1]
    f_sample = f_sample[f_sample["Patient_ID"].isin(f_pat["Patient_ID"])]
elif cohort_opt == "Non-Sepsis Patients Only":
    f_pat = f_pat[f_pat["Sepsis_Ever"] == 0]
    f_sample = f_sample[f_sample["Patient_ID"].isin(f_pat["Patient_ID"])]

banner_right_html = (
    f'<div style="flex-shrink:0; display:flex; align-items:center;">'
    f'<img src="data:image/png;base64,{banner_logo_b64}" style="height:88px; width:auto; display:block; border-radius:10px;" alt="SepsisShield Badge"/>'
    f'</div>'
    if banner_logo_b64
    else ""
)

st.markdown(
    f'<div class="hospital-banner">'
    f'<div style="flex:1; min-width:280px;">'
    f'<div class="hospital-title">🛡️ SepsisShield — ICU Clinical Analytics &amp; Early-Warning Command Center</div>'
    f'<div class="hospital-badges">'
    f'<span class="h-badge h-badge-live">● ICU SURVEILLANCE ACTIVE</span>'
    f'<span class="h-badge">40,336 PATIENTS</span>'
    f'<span class="h-badge">1.55M HOURS</span>'
    f'<span class="h-badge">0 LEAKAGE</span>'
    f'</div>'
    f'</div>'
    f'{banner_right_html}'
    f'</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "1. Overview & KPIs",
        "2. Clinical EDA",
        "3. Feature Engineering & PCA",
        "4. ICU Command Center (12 Beds)",
        "5. ML, XAI & Alarm Simulator",
        "6. Insights & Clinical Decisions",
        "7. Quick 4-Vital Check",
    ]
)

# =====================================================================
# TAB 1: OVERVIEW & KPIs
# =====================================================================
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    n_pat = len(f_pat)
    sepsis_pat = int(f_pat["Sepsis_Ever"].sum()) if n_pat else 0
    sepsis_pct = (sepsis_pat / n_pat * 100.0) if n_pat else 0.0
    med_stay = f_pat["Max_ICULOS"].median() if n_pat else 0.0
    med_si = f_pat["Mean_Shock_Index"].median() if n_pat else 0.0

    kpi_card(c1, "Filtered Patients", f"{n_pat:,}", f"of {metrics['dataset']['unique_patients']:,} total")
    kpi_card(c2, "Sepsis Patients", f"{sepsis_pat:,}", f"{sepsis_pct:.2f}% cohort prevalence")
    kpi_card(c3, "Positive Hourly Rate", f"{metrics['dataset']['positive_row_pct']:.2f}%", f"{metrics['dataset']['positive_rows']:,} warning hours")
    kpi_card(c4, "Median ICU Stay", f"{med_stay:.0f} hrs", "Max ICULOS per patient")
    kpi_card(c5, "Median Shock Index", f"{med_si:.2f}", "HR / SBP ratio")

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Sepsis Prevalence Across ICU Units")
        if n_pat > 0:
            unit_view = (
                f_pat.groupby("ICU_Unit", observed=False)
                .agg(Patients=("Patient_ID", "count"), Sepsis_Patients=("Sepsis_Ever", "sum"))
                .reset_index()
            )
            unit_view = unit_view[unit_view["Patients"] > 0]
            unit_view["Prevalence_Pct"] = (unit_view["Sepsis_Patients"] / unit_view["Patients"] * 100).round(2)
            fig_unit = px.bar(
                unit_view,
                x="ICU_Unit",
                y="Prevalence_Pct",
                text="Prevalence_Pct",
                color="ICU_Unit",
                hover_data=["Patients", "Sepsis_Patients"],
                labels={"Prevalence_Pct": "Sepsis Patient Rate (%)", "ICU_Unit": "ICU Unit"},
                color_discrete_sequence=["#3b82f6", "#10b981", "#f59e0b"],
            )
            fig_unit.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_unit.update_layout(showlegend=False, height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_unit, width="stretch")

    with col_b:
        st.subheader("Sepsis Prevalence by Age Group & Gender")
        if n_pat > 0:
            age_view = (
                f_pat.groupby(["Age_Group", "Gender"], observed=False)
                .agg(Patients=("Patient_ID", "count"), Sepsis=("Sepsis_Ever", "sum"))
                .reset_index()
            )
            age_view["Prevalence_Pct"] = (age_view["Sepsis"] / age_view["Patients"] * 100).round(2)
            age_view["Gender_Label"] = age_view["Gender"].map({0: "Female (0)", 1: "Male (1)"})
            fig_age = px.bar(
                age_view,
                x="Age_Group",
                y="Prevalence_Pct",
                color="Gender_Label",
                barmode="group",
                category_orders={"Age_Group": ["<40", "40-59", "60-74", "75+"]},
                hover_data=["Patients", "Sepsis"],
                labels={"Prevalence_Pct": "Sepsis Patient Rate (%)", "Age_Group": "Age Bracket"},
                color_discrete_sequence=["#6366f1", "#ec4899"],
            )
            fig_age.update_layout(height=360, margin=dict(t=20, b=20), legend_title_text="Gender")
            st.plotly_chart(fig_age, width="stretch")

    st.subheader("Hourly Sepsis Risk & Mean Shock Index Across ICU Stay (1–100h)")
    ic_df = art["iculos_curve"]
    fig_ic = go.Figure()
    fig_ic.add_trace(
        go.Scatter(x=ic_df["ICULOS"], y=ic_df["Sepsis_Rate_Pct"], name="Positive Warning Rate (%)", mode="lines", line=dict(color="#ef4444", width=2.5), yaxis="y1")
    )
    fig_ic.add_trace(
        go.Scatter(x=ic_df["ICULOS"], y=ic_df["Mean_Shock_Index"], name="Mean Shock Index (HR/SBP)", mode="lines", line=dict(color="#3b82f6", width=2, dash="dot"), yaxis="y2")
    )
    fig_ic.update_layout(
        height=330,
        xaxis_title="ICU Length of Stay (ICULOS, hours)",
        yaxis=dict(title="Positive SepsisLabel Rate (%)", side="left"),
        yaxis2=dict(title="Mean Shock Index", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=30, b=20),
    )
    st.plotly_chart(fig_ic, width="stretch")

# =====================================================================
# TAB 2: CLINICAL EDA & PRE-SEPSIS SIGNALS
# =====================================================================
with tab2:
    col1, col2 = st.columns([1.05, 1.0])
    with col1:
        st.subheader("The Measurement Availability Fingerprint")
        st.caption("Hourly Missingness % vs. Patient-Level Coverage (% of patients with >=1 recorded value).")
        fp = art["fingerprint"].copy()
        cat_filter = st.radio("Variable Type", ["All 34 Clinical Vars", "Vital Signs (8)", "Top 15 Sparse Labs"], horizontal=True)
        if cat_filter == "Vital Signs (8)":
            fp_view = fp[fp["Category"] == "Vital Sign"]
        elif cat_filter == "Top 15 Sparse Labs":
            fp_view = fp[fp["Category"] == "Laboratory"].sort_values("Hourly_Missing_Pct", ascending=False).head(15)
        else:
            fp_view = fp.sort_values("Hourly_Missing_Pct", ascending=False).head(18)

        fp_melt = fp_view.melt(
            id_vars=["Variable", "Category"],
            value_vars=["Hourly_Missing_Pct", "Patient_Coverage_Pct"],
            var_name="Metric",
            value_name="Percentage",
        )
        fp_melt["Metric"] = fp_melt["Metric"].map(
            {"Hourly_Missing_Pct": "Hourly Missingness (%)", "Patient_Coverage_Pct": "Patients With >=1 Value (%)"}
        )
        fig_fp = px.bar(
            fp_melt, y="Variable", x="Percentage", color="Metric", barmode="group", orientation="h",
            color_discrete_sequence=["#f97316", "#06b6d4"], height=440,
        )
        fig_fp.update_layout(margin=dict(t=15, b=20), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fp, width="stretch")

    with col2:
        st.subheader("Pre-Sepsis Trajectory (-12h to +6h Around Label=1)")
        st.caption("t = 0 marks first positive SepsisLabel (6h before challenge onset). Ribbons show IQR (25th–75th pct).")
        traj_df = art["pre_traj"]
        avail_traj_vars = sorted(traj_df["Variable"].unique())
        sel_traj_var = st.selectbox(
            "Select Signal", avail_traj_vars, index=avail_traj_vars.index("Shock_Index") if "Shock_Index" in avail_traj_vars else 0
        )
        t_sub = traj_df[traj_df["Variable"] == sel_traj_var].sort_values("Relative_Hour")
        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(
                x=pd.concat([t_sub["Relative_Hour"], t_sub["Relative_Hour"][::-1]]),
                y=pd.concat([t_sub["Q75"], t_sub["Q25"][::-1]]),
                fill="toself", fillcolor="rgba(59, 130, 246, 0.18)",
                line=dict(color="rgba(255,255,255,0)"), name="IQR (25th–75th)",
            )
        )
        fig_traj.add_trace(
            go.Scatter(x=t_sub["Relative_Hour"], y=t_sub["Median"], mode="lines+markers", line=dict(color="#2563eb", width=3), name=f"Median {sel_traj_var}")
        )
        fig_traj.add_vline(x=0, line_dash="dash", line_color="#ef4444", annotation_text="First SepsisLabel=1")
        fig_traj.update_layout(height=400, xaxis_title="Hours Relative to First Positive Label", yaxis_title=sel_traj_var, margin=dict(t=25, b=20))
        st.plotly_chart(fig_traj, width="stretch")

# =====================================================================
# TAB 3: FEATURE ENGINEERING & PCA
# =====================================================================
with tab3:
    st.subheader("Domain Feature Engineering & Training-Only PCA")
    fe_c1, fe_c2 = st.columns(2)
    with fe_c1:
        fe_choice = st.selectbox(
            "Inspect Engineered Feature Separation",
            ["Shock_Index", "SIRS_Score", "Pulse_Pressure", "HR_delta_6h", "Labs_Measured_6h"],
        )
        f_plot = f_sample[[fe_choice, "SepsisLabel"]].dropna().copy()
        f_plot["Status"] = f_plot["SepsisLabel"].map({0: "Non-Sepsis (0)", 1: "Sepsis Warning (1)"})
        if fe_choice == "SIRS_Score":
            sirs_dist = f_plot.groupby(["SIRS_Score", "Status"]).size().reset_index(name="Count")
            sirs_dist["Pct"] = sirs_dist.groupby("Status")["Count"].transform(lambda s: s / s.sum() * 100)
            fig_fe = px.bar(sirs_dist, x="SIRS_Score", y="Pct", color="Status", barmode="group", color_discrete_sequence=["#64748b", "#ef4444"])
        else:
            q_lo, q_hi = f_plot[fe_choice].quantile([0.01, 0.99])
            f_plot = f_plot[(f_plot[fe_choice] >= q_lo) & (f_plot[fe_choice] <= q_hi)]
            fig_fe = px.box(f_plot, x="Status", y=fe_choice, color="Status", color_discrete_sequence=["#64748b", "#ef4444"])
        fig_fe.update_layout(height=340, margin=dict(t=15, b=20))
        st.plotly_chart(fig_fe, width="stretch")

    with fe_c2:
        ev = metrics["pca"]["explained_variance_ratio"]
        cum = metrics["pca"]["cumulative_variance_ratio"]
        pca_df = pd.DataFrame(
            {"Component": [f"PC{i+1}" for i in range(len(ev))], "Variance_Pct": [round(x * 100, 2) for x in ev], "Cumulative_Pct": [round(x * 100, 2) for x in cum]}
        )
        fig_scree = go.Figure()
        fig_scree.add_trace(go.Bar(x=pca_df["Component"], y=pca_df["Variance_Pct"], name="Individual %", marker_color="#3b82f6"))
        fig_scree.add_trace(go.Scatter(x=pca_df["Component"], y=pca_df["Cumulative_Pct"], name="Cumulative %", mode="lines+markers", line=dict(color="#10b981", width=2.5)))
        fig_scree.update_layout(title="PCA Explained Variance (Fitted on Training Patients Only)", height=340, yaxis_title="Explained Variance (%)", margin=dict(t=40, b=20))
        st.plotly_chart(fig_scree, width="stretch")

    p_col1, p_col2 = st.columns([1.15, 1.0])
    with p_col1:
        pca_vis = art["pca_proj"].copy()
        color_by = st.radio("Color Test-Set PCA Projection By", ["SepsisLabel", "Shock_Index", "SIRS_Score"], horizontal=True)
        if color_by == "SepsisLabel":
            pca_vis["Label"] = pca_vis["SepsisLabel"].map({0: "Non-Sepsis (0)", 1: "Sepsis (1)"})
            fig_pca = px.scatter(
                pca_vis.sample(min(6000, len(pca_vis)), random_state=42), x="PC1", y="PC2", color="Label", opacity=0.55,
                color_discrete_map={"Non-Sepsis (0)": "#94a3b8", "Sepsis (1)": "#ef4444"},
            )
        else:
            fig_pca = px.scatter(
                pca_vis.sample(min(6000, len(pca_vis)), random_state=42), x="PC1", y="PC2", color=color_by, opacity=0.65,
                color_continuous_scale="Turbo",
            )
        fig_pca.update_layout(height=390, margin=dict(t=15, b=20))
        st.plotly_chart(fig_pca, width="stretch")

    with p_col2:
        load_df = art["pca_loadings"].set_index("Feature")[["PC1", "PC2", "PC3"]].round(2)
        fig_load = px.imshow(load_df, text_auto=True, color_continuous_scale="RdBu_r", zmin=-0.6, zmax=0.6, aspect="auto", title="PC1–PC3 Clinical Loadings")
        fig_load.update_layout(height=420, margin=dict(t=40, b=20))
        st.plotly_chart(fig_load, width="stretch")

# =====================================================================
# TAB 4: LIVE ICU COMMAND CENTER (12-BED WARD + 3-BED 3D ICU SIMULATOR)
# =====================================================================
def render_3d_icu_bed_svg(
    bed_title: str,
    tier: str,
    tier_color: str,
    hr_val: int,
    risk_pct: float,
    icu_equipment: bool = False,
) -> str:
    """Return a crisp isometric 3D-perspective SVG of an ICU bed with live telemetry."""
    if tier == "HIGH SEPSIS RISK ALERT":
        ecg_path = "M 18 46 L 44 46 L 51 36 L 57 52 L 64 18 L 71 60 L 77 42 L 85 46 L 126 46"
        sheet_top = "#FCA5A5"
        sheet_side = "#EF4444"
        badge_short = "CRITICAL ALERT"
        beacon_op = "0.96"
    elif tier == "WATCHLIST SCREEN":
        ecg_path = "M 18 46 L 48 46 L 54 39 L 60 51 L 66 24 L 72 55 L 78 44 L 86 46 L 126 46"
        sheet_top = "#FDE68A"
        sheet_side = "#F59E0B"
        badge_short = "WATCHLIST"
        beacon_op = "0.80"
    else:
        ecg_path = "M 18 46 L 50 46 L 56 41 L 61 50 L 66 28 L 71 53 L 76 46 L 84 46 L 126 46"
        sheet_top = "#A7F3D0"
        sheet_side = "#10B981"
        badge_short = "STABLE"
        beacon_op = "0.45"

    # Extra ICU Ward equipment for Critical / Bed 3: Dual IV pump + Bedside Ventilator + O2 Mask
    icu_gear_svg = ""
    if icu_equipment:
        icu_gear_svg = (
            # Second IV bag + digital infusion pump on IV stand
            '<rect x="76" y="72" width="14" height="22" rx="3" fill="#7DD3FC" stroke="#0284C7" stroke-width="1"/>'
            '<rect x="58" y="108" width="20" height="26" rx="3" fill="#1E293B" stroke="#38BDF8" stroke-width="1.2"/>'
            '<circle cx="64" cy="116" r="2.2" fill="#22C55E"/>'
            f'<circle cx="72" cy="116" r="2.2" fill="{tier_color}"/>'
            # Bedside Ventilator / Oxygen Console on right side of bed (3D box)
            '<polygon points="292,118 330,104 352,116 314,130" fill="#334155" stroke="#475569" stroke-width="1"/>'
            '<polygon points="292,118 314,130 314,198 292,186" fill="#1E293B" stroke="#475569" stroke-width="1"/>'
            '<polygon points="314,130 352,116 352,184 314,198" fill="#0F172A" stroke="#475569" stroke-width="1"/>'
            '<rect x="319" y="136" width="26" height="16" rx="2" fill="#0B1220" stroke="#38BDF8" stroke-width="1"/>'
            '<path d="M 322 146 Q 328 139 334 146 T 342 146" fill="none" stroke="#38BDF8" stroke-width="1.5"/>'
            # Oxygen tubing from ventilator to patient O2 mask
            '<path d="M 294 134 Q 250 118 176 112" fill="none" stroke="#38BDF8" stroke-width="2" stroke-dasharray="4,2"/>'
            '<ellipse cx="170" cy="112" rx="6" ry="4" fill="#BAE6FD" stroke="#0284C7" stroke-width="1"/>'
        )

    return (
        f'<svg viewBox="0 0 380 265" style="width:100%; height:auto; display:block;">'
        # Outer Clinical Monitor Frame
        f'<rect x="4" y="4" width="372" height="257" rx="14" fill="#0B1220" stroke="{tier_color}" stroke-width="2.6"/>'
        # Top Header Bar inside Card
        f'<text x="16" y="25" fill="#E2E8F0" font-size="11.5" font-weight="bold" font-family="sans-serif">{bed_title}</text>'
        f'<rect x="242" y="11" width="110" height="20" rx="10" fill="{tier_color}" opacity="0.22" stroke="{tier_color}" stroke-width="1.2"/>'
        f'<text x="297" y="25" text-anchor="middle" fill="{tier_color}" font-size="10" font-weight="bold" font-family="sans-serif">{badge_short}</text>'
        f'<circle cx="362" cy="21" r="7" fill="{tier_color}" opacity="{beacon_op}"/>'
        # Overhead Wall-Mounted ICU ECG Screen
        f'<rect x="14" y="34" width="122" height="44" rx="7" fill="#111827" stroke="#334155" stroke-width="1.4"/>'
        f'<text x="20" y="43" fill="#94A3B8" font-size="8.2" font-family="monospace">HR {hr_val} BPM • RISK {risk_pct:.1f}%</text>'
        f'<path d="{ecg_path}" fill="none" stroke="{tier_color}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
        # Isometric Floor Shadow
        f'<ellipse cx="195" cy="226" rx="126" ry="20" fill="#020617" opacity="0.72"/>'
        # IV Pole & Primary IV Bag
        f'<line x1="68" y1="62" x2="68" y2="202" stroke="#64748B" stroke-width="3"/>'
        f'<line x1="56" y1="62" x2="88" y2="62" stroke="#64748B" stroke-width="2.5"/>'
        f'<line x1="56" y1="202" x2="80" y2="202" stroke="#64748B" stroke-width="3"/>'
        f'<rect x="54" y="70" width="15" height="24" rx="3" fill="#38BDF8" opacity="0.9"/>'
        f'<path d="M 62 94 Q 76 122 142 138" fill="none" stroke="#38BDF8" stroke-width="1.6" stroke-dasharray="3,2"/>'
        # 3D Bed Frame Base & Caster Wheels
        f'<circle cx="102" cy="214" r="5" fill="#64748B"/>'
        f'<circle cx="192" cy="242" r="5" fill="#64748B"/>'
        f'<circle cx="302" cy="196" r="5" fill="#64748B"/>'
        # Bed Lower Frame (Isometric Faces)
        f'<polygon points="94,174 192,226 192,238 94,186" fill="#1E293B" stroke="#475569" stroke-width="1.2"/>'
        f'<polygon points="192,226 308,176 308,188 192,238" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>'
        # 3D Mattress (Top, Left-Front, Right-Front)
        f'<polygon points="96,154 212,104 306,154 190,204" fill="#E2E8F0" stroke="#94A3B8" stroke-width="1.2"/>'
        f'<polygon points="96,154 190,204 190,224 96,174" fill="#CBD5E1" stroke="#94A3B8" stroke-width="1.2"/>'
        f'<polygon points="190,204 306,154 306,174 190,224" fill="#94A3B8" stroke="#64748B" stroke-width="1.2"/>'
        # 3D Raised Headboard
        f'<polygon points="104,132 204,88 216,94 116,138" fill="#475569"/>'
        f'<polygon points="104,132 116,138 116,162 104,156" fill="#334155"/>'
        f'<polygon points="116,138 216,94 216,118 116,162" fill="#1E293B"/>'
        # Elevated Pillow + Patient Head
        f'<polygon points="132,124 186,101 206,112 152,135" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>'
        f'<circle cx="164" cy="112" r="14" fill="#E2E8F0" stroke="#94A3B8" stroke-width="1.2"/>'
        # 3D Patient Body & Severity-Colored Clinical Blanket
        f'<polygon points="154,132 222,106 286,144 206,184" fill="{sheet_top}" opacity="0.92" stroke="{tier_color}" stroke-width="1.4"/>'
        f'<polygon points="154,132 206,184 206,198 154,152" fill="{sheet_side}" opacity="0.88"/>'
        f'<polygon points="206,184 286,144 286,160 206,198" fill="{sheet_side}" opacity="0.72"/>'
        # 3D Front Side Safety Rail
        f'<line x1="126" y1="164" x2="176" y2="190" stroke="#94A3B8" stroke-width="3" stroke-linecap="round"/>'
        f'<line x1="130" y1="166" x2="130" y2="182" stroke="#64748B" stroke-width="2.2"/>'
        f'<line x1="172" y1="188" x2="172" y2="204" stroke="#64748B" stroke-width="2.2"/>'
        f'{icu_gear_svg}'
        f'</svg>'
    )


def score_bed_dict(p: dict, bundle: dict) -> tuple[float, pd.DataFrame, dict]:
    """Compute risk probability, XAI drivers, and derived clinical indices for a bedside dict."""
    sim_row = bundle["feature_medians"].copy()
    in_map = round(p["dbp"] + (p["sbp"] - p["dbp"]) / 3.0, 1)
    in_si = p["hr"] / max(p["sbp"], 25)
    in_msi = p["hr"] / max(in_map, 20)
    in_pp = p["sbp"] - p["dbp"]
    sirs_val = int((p["temp"] > 38.0 or p["temp"] < 36.0) + (p["hr"] > 90) + (p["resp"] > 20) + (p["wbc"] > 12 or p["wbc"] < 4))
    qsofa_val = int((p["sbp"] <= 100) + (p["resp"] >= 22))

    updates = {
        "HR": p["hr"], "O2Sat": p["o2"], "Temp": p["temp"], "SBP": p["sbp"], "MAP": in_map, "DBP": p["dbp"], "Resp": p["resp"],
        "WBC": p["wbc"], "WBC_Missing": 0, "Age": p["age"], "ICULOS": p["iculos"],
        "Shock_Index": in_si, "Modified_Shock_Index": in_msi, "Pulse_Pressure": in_pp,
        "SIRS_Score": sirs_val, "qSOFA_Proxy": qsofa_val,
        "HR_roll6_mean": p["hr"] - p["hr_delta"] / 2.0, "HR_delta_6h": p["hr_delta"],
        "MAP_roll6_mean": in_map, "Temp_roll6_mean": p["temp"], "Resp_roll6_mean": p["resp"],
        "O2Sat_roll6_mean": p["o2"], "Shock_Index_roll6_mean": in_si, "Labs_Measured_6h": p["labs_6h"],
        "HR_Missing": 0, "O2Sat_Missing": 0, "Temp_Missing": 0, "SBP_Missing": 0, "MAP_Missing": 0, "DBP_Missing": 0, "Resp_Missing": 0,
    }
    if p["lactate"] > 0:
        updates["Lactate"] = p["lactate"]
        updates["Lactate_Missing"] = 0
    else:
        updates["Lactate"] = np.nan
        updates["Lactate_Missing"] = 1
    for k, v in updates.items():
        if k in sim_row:
            sim_row[k] = v

    prob, xai_df = compute_local_xai(sim_row, bundle)
    derived = {"map": in_map, "si": in_si, "sirs": sirs_val, "qsofa": qsofa_val}
    return prob, xai_df, derived


with tab4:
    ward_mode = st.radio(
        "Command Center View",
        ["12-Bed Ward Triage Grid", "3-Bed 3D ICU Ward Simulator (Interactive)"],
        horizontal=True,
    )

    if ward_mode == "12-Bed Ward Triage Grid":
        st.subheader("Live 12-Bed ICU Command Center (Real Held-Out Test Patients)")
        st.caption(
            "Scrub the ICU Ward Clock to monitor 12 unseen patients simultaneously. Beds auto-sort by live sepsis risk so clinicians see who needs attention NOW and WHY."
        )
        ward_df = art["ward_df"]
        ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.2, 1.2])
        ward_hour = ctrl1.slider("ICU Ward Clock (Hour of Stay)", 6, 36, 22)
        ward_screen_th = ctrl2.slider("Watchlist Threshold", 0.15, 0.55, float(bundle["screen_threshold"]), step=0.05)
        ward_alert_th = ctrl3.slider("High-Alert Escalation Threshold", 0.35, 0.80, float(bundle["best_f1_threshold"]), step=0.05)

        snap = ward_df[ward_df["ICULOS"] <= ward_hour].sort_values(["Patient_ID", "ICULOS"]).groupby("Patient_ID", as_index=False).last()
        snap = snap.sort_values("Predicted_Risk", ascending=False).reset_index(drop=True)

        n_high = int((snap["Predicted_Risk"] >= ward_alert_th).sum())
        n_watch = int(((snap["Predicted_Risk"] >= ward_screen_th) & (snap["Predicted_Risk"] < ward_alert_th)).sum())
        n_stable = len(snap) - n_high - n_watch
        wc1, wc2, wc3, wc4 = st.columns(4)
        kpi_card(wc1, "Active ICU Beds", f"{len(snap)}", f"At ICU Hour {ward_hour}")
        kpi_card(wc2, "High Alert Beds", f"{n_high}", f"Risk >= {ward_alert_th:.2f}")
        kpi_card(wc3, "Watchlist Beds", f"{n_watch}", f"Risk {ward_screen_th:.2f}–{ward_alert_th:.2f}")
        kpi_card(wc4, "Stable Beds", f"{n_stable}", f"Risk < {ward_screen_th:.2f}")

        st.markdown(
            '<div class="triage-legend">'
            '<b>Hospital Triage Severity Legend:</b>'
            '<span><span class="dot" style="background:#10B981;"></span><b>Stable</b> (Routine hourly ICU check)</span>'
            '<span><span class="dot" style="background:#F59E0B;"></span><b>Watchlist</b> (15–30 min vital check + consider Lactate)</span>'
            '<span><span class="dot" style="background:#EF4444;"></span><b>High Alert</b> (Urgent physician sepsis evaluation)</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        for row_idx in range(0, len(snap), 4):
            cols = st.columns(4)
            for j in range(4):
                idx = row_idx + j
                if idx >= len(snap):
                    break
                b = snap.iloc[idx]
                risk = float(b["Predicted_Risk"])
                if risk >= ward_alert_th:
                    border, badge, b_color, card_bg, badge_txt = "#EF4444", "HIGH ALERT", "#DC2626", "#FEF2F2", "#FFFFFF"
                elif risk >= ward_screen_th:
                    border, badge, b_color, card_bg, badge_txt = "#F59E0B", "WATCHLIST", "#D97706", "#FFFBEB", "#111827"
                else:
                    border, badge, b_color, card_bg, badge_txt = "#10B981", "STABLE", "#059669", "#FFFFFF", "#FFFFFF"

                hr_d = b["HR_delta_6h"]
                trend_str = "—" if pd.isna(hr_d) else (f"↑ +{hr_d:.0f}" if hr_d > 0 else f"↓ {hr_d:.0f}")
                si_val = f"{b['Shock_Index']:.2f}" if pd.notna(b["Shock_Index"]) else "—"
                hr_val = f"{b['HR']:.0f}" if pd.notna(b["HR"]) else "—"
                map_val = f"{b['MAP']:.0f}" if pd.notna(b["MAP"]) else "—"
                lbl_tag = "⚠️ Label=1 Active" if b["SepsisLabel"] == 1 else "Pre-Onset / Negative"

                cols[j].markdown(
                    f"""
                    <div class="bed-card" style="border: 2px solid {border}; background-color: {card_bg};">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-weight:700; font-size:0.95rem; color:#0B2545;">Bed {idx+1} • #{int(b['Patient_ID'])}</span>
                            <span style="background:{b_color}; color:{badge_txt}; font-weight:700; font-size:0.70rem; padding:2px 8px; border-radius:999px;">{badge}</span>
                        </div>
                        <div style="font-size:1.45rem; font-weight:800; color:{b_color}; margin:6px 0 2px 0;">{risk*100:.1f}% Risk</div>
                        <div style="font-size:0.78rem; color:#334155;">
                            HR: <b>{hr_val}</b> ({trend_str}) &nbsp;|&nbsp; MAP: <b>{map_val}</b> &nbsp;|&nbsp; SI: <b>{si_val}</b>
                        </div>
                        <div style="font-size:0.74rem; color:#64748B; margin-top:4px;">
                            SIRS: {int(b['SIRS_Score'])}/4 &nbsp;|&nbsp; {b['ICU_Unit']} &nbsp;|&nbsp; {lbl_tag}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.subheader("Inspect Any Bed from the Ward Above (Trajectory + Live Local XAI)")
        bed_pids = snap["Patient_ID"].astype(int).tolist()
        sel_bed_pid = st.selectbox(
            "Select Bed Patient_ID to Inspect",
            bed_pids,
            format_func=lambda p: f"Patient #{p} (Risk at Hr {ward_hour}: {snap.loc[snap['Patient_ID']==p, 'Predicted_Risk'].iloc[0]*100:.1f}%)",
        )
        bed_hist = ward_df[ward_df["Patient_ID"] == sel_bed_pid].sort_values("ICULOS")
        bed_at_hr = bed_hist[bed_hist["ICULOS"] <= ward_hour].iloc[-1]

        b_left, b_right = st.columns([1.3, 1.0])
        with b_left:
            fig_bed = go.Figure()
            fig_bed.add_trace(go.Scatter(x=bed_hist["ICULOS"], y=bed_hist["Predicted_Risk"], name="Predicted Sepsis Risk", mode="lines+markers", line=dict(color="#ef4444", width=2.5)))
            fig_bed.add_hline(y=ward_screen_th, line_dash="dash", line_color="#f59e0b", annotation_text="Watchlist")
            fig_bed.add_hline(y=ward_alert_th, line_dash="dash", line_color="#ef4444", annotation_text="High Alert")
            fig_bed.add_vline(x=ward_hour, line_color="#3b82f6", line_width=2, annotation_text=f"Ward Clock ({ward_hour}h)")
            pos_b = bed_hist[bed_hist["SepsisLabel"] == 1]["ICULOS"]
            if len(pos_b) > 0:
                fig_bed.add_vrect(x0=float(pos_b.min()), x1=float(pos_b.max()), fillcolor="rgba(239,68,68,0.14)", line_width=0, annotation_text="SepsisLabel=1")
            fig_bed.update_layout(height=320, xaxis_title="ICU Hour", yaxis_title="Risk Probability", yaxis=dict(range=[0, 1.02]), margin=dict(t=25, b=20))
            st.plotly_chart(fig_bed, width="stretch")

        with b_right:
            _, bed_xai = compute_local_xai(bed_at_hr.to_dict(), bundle)
            st.plotly_chart(plot_xai_bar(bed_xai, f"Why Patient #{sel_bed_pid} Has {bed_at_hr['Predicted_Risk']*100:.1f}% Risk at Hr {int(bed_at_hr['ICULOS'])}"), width="stretch")

    else:
        st.subheader("3-Bed Isometric 3D ICU Ward Simulator & Early-Warning Triage")
        st.caption(
            "Compare a Stable patient (Bed 1) and Watchlist patient (Bed 2) against Bed 3 in full ICU ward condition (ventilator/O2 + dual IV infusion). Adjust Bed 3's readings below to test real-time AI escalation."
        )

        # Default Bed 3 to Critical ICU Ward Condition so the 3-bed contrast is immediately clear
        sim_defaults = {
            "sim_hr": 124, "sim_sbp": 84, "sim_dbp": 48, "sim_temp": 39.2,
            "sim_resp": 28, "sim_o2": 90, "sim_age": 74, "sim_iculos": 42,
            "sim_hr_delta": 28, "sim_wbc": 17.5, "sim_lactate": 3.8, "sim_labs_6h": 12,
        }
        for k, v in sim_defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        p1, p2, p3 = st.columns(3)
        if p1.button("Preset Bed 3: Stable ICU Patient", width="stretch"):
            st.session_state.update(
                sim_hr=74, sim_sbp=126, sim_dbp=76, sim_temp=36.8, sim_resp=15, sim_o2=98,
                sim_age=52, sim_iculos=14, sim_hr_delta=1, sim_wbc=7.8, sim_lactate=0.0, sim_labs_6h=1,
            )
        if p2.button("Preset Bed 3: Early Deterioration (Watchlist)", width="stretch"):
            st.session_state.update(
                sim_hr=98, sim_sbp=104, sim_dbp=62, sim_temp=38.0, sim_resp=22, sim_o2=95,
                sim_age=66, sim_iculos=26, sim_hr_delta=14, sim_wbc=12.6, sim_lactate=1.6, sim_labs_6h=5,
            )
        if p3.button("Preset Bed 3: Critical ICU Sepsis Alert", width="stretch"):
            st.session_state.update(
                sim_hr=124, sim_sbp=84, sim_dbp=48, sim_temp=39.2, sim_resp=28, sim_o2=90,
                sim_age=74, sim_iculos=42, sim_hr_delta=28, sim_wbc=17.5, sim_lactate=3.8, sim_labs_6h=12,
            )

        # Bed 3 live inputs from sliders
        s1, s2, s3, s4 = st.columns(4)
        in_hr = s1.slider("Bed 3 Heart Rate (bpm)", 45, 160, key="sim_hr")
        in_sbp = s1.slider("Bed 3 Systolic BP (mmHg)", 60, 200, key="sim_sbp")
        in_dbp = s1.slider("Bed 3 Diastolic BP (mmHg)", 35, 120, key="sim_dbp")

        in_temp = s2.slider("Bed 3 Temperature (°C)", 34.5, 41.0, step=0.1, key="sim_temp")
        in_resp = s2.slider("Bed 3 Resp Rate (/min)", 10, 45, key="sim_resp")
        in_o2 = s2.slider("Bed 3 O2Sat (%)", 75, 100, key="sim_o2")

        in_age = s3.slider("Bed 3 Age (years)", 18, 95, key="sim_age")
        in_iculos = s3.slider("Bed 3 ICU Hour (ICULOS)", 1, 150, key="sim_iculos")
        in_hr_delta = s3.slider("Bed 3 6h HR Change (bpm)", -30, 50, key="sim_hr_delta")

        in_wbc = s4.number_input("Bed 3 WBC (10^3/uL)", min_value=1.0, max_value=40.0, step=0.5, key="sim_wbc")
        in_lactate = s4.number_input("Bed 3 Lactate (mmol/L, 0 = none)", min_value=0.0, max_value=15.0, step=0.2, key="sim_lactate")
        in_labs_6h = s4.slider("Bed 3 Labs Ordered (6h)", 0, 25, key="sim_labs_6h")

        bed1_params = dict(hr=74, sbp=126, dbp=76, temp=36.8, resp=15, o2=98, age=52, iculos=14, hr_delta=1, wbc=7.8, lactate=0.0, labs_6h=1)
        bed2_params = dict(hr=98, sbp=104, dbp=62, temp=38.0, resp=22, o2=95, age=66, iculos=26, hr_delta=14, wbc=12.6, lactate=1.6, labs_6h=5)
        bed3_params = dict(hr=in_hr, sbp=in_sbp, dbp=in_dbp, temp=in_temp, resp=in_resp, o2=in_o2, age=in_age, iculos=in_iculos, hr_delta=in_hr_delta, wbc=in_wbc, lactate=in_lactate, labs_6h=in_labs_6h)

        b1_prob, _, b1_der = score_bed_dict(bed1_params, bundle)
        b2_prob, _, b2_der = score_bed_dict(bed2_params, bundle)
        b3_prob, b3_xai, b3_der = score_bed_dict(bed3_params, bundle)

        def classify_tier(prob: float) -> tuple[str, str]:
            if prob >= bundle["best_f1_threshold"]:
                return "HIGH SEPSIS RISK ALERT", "#EF4444"
            if prob >= bundle["screen_threshold"]:
                return "WATCHLIST SCREEN", "#F59E0B"
            return "LOW RISK", "#10B981"

        beds_spec = [
            ("BED 01 • STABLE WARD", bed1_params, b1_prob, b1_der, False),
            ("BED 02 • WATCHLIST WARD", bed2_params, b2_prob, b2_der, False),
            ("BED 03 • CRITICAL ICU BAY (LIVE)", bed3_params, b3_prob, b3_der, True),
        ]

        bcols = st.columns(3)
        for col, (b_title, bp, prob, der, has_icu_gear) in zip(bcols, beds_spec):
            t_label, t_col = classify_tier(prob)
            with col:
                st.markdown(
                    render_3d_icu_bed_svg(b_title, t_label, t_col, int(bp["hr"]), prob * 100.0, icu_equipment=has_icu_gear),
                    unsafe_allow_html=True,
                )
                lac_str = f"{bp['lactate']:.1f}" if bp["lactate"] > 0 else "—"
                st.markdown(
                    f'<div class="monitor-card" style="border:1.5px solid {t_col}; margin-top:8px; padding:12px 14px;">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                    f'<span style="font-size:1.35rem; font-weight:800; color:{t_col};">{prob*100:.1f}% Risk</span>'
                    f'<span style="font-size:0.75rem; font-weight:700; color:{t_col};">{t_label}</span>'
                    f'</div>'
                    f'<div style="font-family:monospace; font-size:0.80rem; color:#CBD5E1; margin-top:6px; line-height:1.55;">'
                    f'HR: <b>{int(bp["hr"])}</b> ({bp["hr_delta"]:+d}/6h) | BP: <b>{int(bp["sbp"])}/{int(bp["dbp"])}</b> (MAP {der["map"]:.0f})<br>'
                    f'Temp: <b>{bp["temp"]:.1f}°C</b> | SpO2: <b>{int(bp["o2"])}%</b> | Resp: <b>{int(bp["resp"])}</b><br>'
                    f'SI: <b>{der["si"]:.2f}</b> | SIRS: <b>{der["sirs"]}/4</b> | Lactate: <b>{lac_str}</b>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

        b3_tier, _ = classify_tier(b3_prob)
        st.markdown("---")
        act_col, xai_col = st.columns([1.0, 1.45])
        with act_col:
            st.subheader("Bed 3 Clinical Escalation Support")
            if b3_tier == "HIGH SEPSIS RISK ALERT":
                st.error(
                    "**ICU Escalation Recommended (Not a Standalone Diagnosis):** Bed 3 shows high 6-hour sepsis risk. Urgent physician evaluation recommended — verify serum Lactate, draw blood cultures, and review fluid/antibiotic bundle."
                )
            elif b3_tier == "WATCHLIST SCREEN":
                st.warning(
                    "**Watchlist Action:** Increase Bed 3 vital checks to every 15–30 min, trend Shock Index & Temperature, and consider targeted Lactate order."
                )
            else:
                st.success("**Stable Monitoring:** Bed 3 is currently low risk. Continue standard hourly ICU monitoring.")
        with xai_col:
            st.plotly_chart(
                plot_xai_bar(b3_xai, f"Bed 3 Live Local XAI — Why Risk Is {b3_prob*100:.1f}%"),
                width="stretch",
            )

# =====================================================================
# TAB 5: ML, XAI & ALARM-FATIGUE / FAIRNESS AUDIT
# =====================================================================
with tab5:
    m_hgb = metrics["models"]["HistGradientBoosting"]
    m_lr = metrics["models"]["LogisticRegression"]

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    kpi_card(mc1, "Test AUROC (HGB)", f"{m_hgb['auroc']:.3f}", f"vs {m_lr['auroc']:.3f} Logistic baseline")
    kpi_card(mc2, "Test AUPRC", f"{m_hgb['auprc']:.3f}", "6.7x over 0.018 random baseline")
    kpi_card(mc3, "Patient Detection", f"{m_hgb['patient_level_detection_rate']*100:.1f}%", "At 0.226 screening threshold")
    kpi_card(mc4, "Held-Out Test Set", f"{metrics['split']['test_patients']:,}", "0 overlap with 32,268 train pts")
    kpi_card(mc5, "High-Alert F1 Thresh", f"{m_hgb['best_f1_threshold']:.2f}", f"Precision {art['thresh_sweep'].loc[art['thresh_sweep']['Threshold']==0.60, 'Hourly_Precision_Pct'].iloc[0]:.1f}% at 0.60")

    st.markdown("---")
    ml_c1, ml_c2 = st.columns(2)
    with ml_c1:
        st.subheader("Interactive Alarm-Fatigue & Clinical Threshold Simulator")
        sweep_df = art["thresh_sweep"]
        sel_th = st.select_slider("Simulate Alert Threshold", options=sweep_df["Threshold"].tolist(), value=0.30)
        th_row = sweep_df[sweep_df["Threshold"] == sel_th].iloc[0]

        tc1, tc2, tc3 = st.columns(3)
        tc1.metric("Patients Caught", f"{th_row['Patient_Detection_Pct']:.1f}%")
        tc2.metric("False Alarms / 10 Pt-Days", f"{th_row['False_Alarms_Per_10_Patient_Days']:.1f}")
        tc3.metric("Hourly Precision", f"{th_row['Hourly_Precision_Pct']:.1f}%")

        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df["Patient_Detection_Pct"], name="Patients Caught (%)", mode="lines+markers", line=dict(color="#10b981", width=2.5), yaxis="y1"))
        fig_sw.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df["False_Alarms_Per_10_Patient_Days"], name="False Alarms / 10 Pt-Days", mode="lines+markers", line=dict(color="#ef4444", width=2.5), yaxis="y2"))
        fig_sw.add_vline(x=sel_th, line_dash="dash", line_color="#3b82f6")
        fig_sw.update_layout(
            height=300, xaxis_title="Decision Threshold",
            yaxis=dict(title="Patient Detection (%)", side="left"),
            yaxis2=dict(title="False Alarms / 10 Pt-Days", overlaying="y", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=30, b=20),
        )
        st.plotly_chart(fig_sw, width="stretch")

    with ml_c2:
        st.subheader("Algorithmic Fairness & ICU Unit Audit (Held-Out Test)")
        fair_df = art["fairness"]
        fair_dim = st.radio("Audit Dimension", ["ICU Unit", "Gender", "Age Group"], horizontal=True)
        f_sub = fair_df[fair_df["Dimension"] == fair_dim]
        fig_fair = px.bar(
            f_sub, x="Subgroup", y="Patient_Detection_Pct", text="AUROC", color="Subgroup",
            hover_data=["Test_Patients", "Sepsis_Patients", "AUPRC"],
            labels={"Patient_Detection_Pct": "Patient Detection Rate (%)"},
            color_discrete_sequence=["#3b82f6", "#10b981", "#f59e0b", "#6366f1"],
        )
        fig_fair.update_traces(texttemplate="AUROC %{text:.3f}", textposition="outside")
        fig_fair.update_layout(height=360, showlegend=False, yaxis=dict(range=[0, 112]), margin=dict(t=20, b=20))
        st.plotly_chart(fig_fair, width="stretch")

    st.markdown("---")
    r_left, r_right = st.columns(2)
    with r_left:
        st.subheader("ROC Benchmark (Logistic vs. HistGradientBoosting)")
        fig_roc = px.line(art["roc_curves"], x="FPR", y="TPR", color="Model", color_discrete_sequence=["#2563eb", "#94a3b8"])
        fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
        fig_roc.update_layout(height=330, margin=dict(t=15, b=20))
        st.plotly_chart(fig_roc, width="stretch")

    with r_right:
        st.subheader("Global Top 15 Risk Drivers (Permutation Importance)")
        imp_df = art["feat_imp"].head(15).sort_values("Importance_Mean", ascending=True)
        fig_imp = px.bar(imp_df, x="Importance_Mean", y="Feature", orientation="h", color="Importance_Mean", color_continuous_scale="Blues")
        fig_imp.update_layout(height=330, showlegend=False, coloraxis_showscale=False, margin=dict(t=15, b=20))
        st.plotly_chart(fig_imp, width="stretch")

    st.markdown("---")
    st.subheader("Real Held-Out Patient Replay + Live Local XAI")
    rep_df = art["replay_df"]
    pat_meta = rep_df.groupby("Patient_ID").agg(Sepsis=("SepsisLabel", "max"), Hours=("ICULOS", "max"), Max_Risk=("Predicted_Risk", "max")).reset_index()

    rp1, rp2 = st.columns([1.2, 2.5])
    with rp1:
        p_filter = st.radio("Cohort", ["Sepsis Patients (Positive)", "Non-Sepsis Patients (Negative)"], key="rep_radio")
        cand = pat_meta[pat_meta["Sepsis"] == (1 if p_filter.startswith("Sepsis") else 0)].sort_values("Max_Risk", ascending=False)
        sel_pid = st.selectbox(
            "Select Held-Out Patient_ID", cand["Patient_ID"].tolist(),
            format_func=lambda p: f"Patient #{p} ({int(cand.loc[cand['Patient_ID']==p, 'Hours'].iloc[0])}h stay, max risk {cand.loc[cand['Patient_ID']==p, 'Max_Risk'].iloc[0]:.2f})",
        )
    p_traj = rep_df[rep_df["Patient_ID"] == sel_pid].sort_values("ICULOS")
    with rp2:
        inspect_hr = st.slider("Inspect Specific ICU Hour for XAI Breakdown", int(p_traj["ICULOS"].min()), int(p_traj["ICULOS"].max()), int(p_traj.loc[p_traj["Predicted_Risk"].idxmax(), "ICULOS"]))

    pt_col1, pt_col2 = st.columns([1.3, 1.0])
    with pt_col1:
        fig_pat = go.Figure()
        fig_pat.add_trace(go.Scatter(x=p_traj["ICULOS"], y=p_traj["Predicted_Risk"], name="Predicted Risk", mode="lines+markers", line=dict(color="#ef4444", width=2.5), yaxis="y1"))
        fig_pat.add_hline(y=bundle["screen_threshold"], line_dash="dash", line_color="#f59e0b", annotation_text=f"Screen ({bundle['screen_threshold']:.2f})")
        fig_pat.add_vline(x=inspect_hr, line_color="#3b82f6", line_width=2, annotation_text=f"Inspected Hr {inspect_hr}")
        fig_pat.add_trace(go.Scatter(x=p_traj["ICULOS"], y=p_traj["Shock_Index"], name="Shock Index", mode="lines", line=dict(color="#3b82f6", width=2, dash="dot"), yaxis="y2"))
        pos_hrs = p_traj[p_traj["SepsisLabel"] == 1]["ICULOS"]
        if len(pos_hrs) > 0:
            fig_pat.add_vrect(x0=float(pos_hrs.min()), x1=float(pos_hrs.max()), fillcolor="rgba(239,68,68,0.14)", line_width=0, annotation_text="SepsisLabel=1")
        fig_pat.update_layout(height=330, xaxis_title="ICU Hour", yaxis=dict(title="Risk Probability", range=[0, 1.02]), yaxis2=dict(title="Shock Index", overlaying="y", side="right"), margin=dict(t=25, b=20))
        st.plotly_chart(fig_pat, width="stretch")

    with pt_col2:
        hr_row = p_traj[p_traj["ICULOS"] <= inspect_hr].iloc[-1]
        _, pat_xai = compute_local_xai(hr_row.to_dict(), bundle)
        st.plotly_chart(plot_xai_bar(pat_xai, f"Local Risk Drivers at Hour {int(hr_row['ICULOS'])} (Risk {hr_row['Predicted_Risk']*100:.1f}%)"), width="stretch")

# =====================================================================
# TAB 6: INSIGHTS & CLINICAL DECISIONS
# =====================================================================
with tab6:
    st.subheader("5 Key Data-Backed Insights (NIErnaya 2026 Grand Finale)")
    insights = [
        (
            "1. Severe Class Imbalance & ICU Unit Heterogeneity",
            f"Only {metrics['dataset']['positive_row_pct']}% of 1.55M hourly observations ({metrics['dataset']['sepsis_patient_pct']}% of 40,336 patients) are positive, and sepsis prevalence differs sharply across ICU units (Unit 1: 7.87%, Unit 2: 5.22%, Unspecified: 8.43%).",
        ),
        (
            "2. Unsupervised Clustering Reveals 41.5% 'Cryptic Low-HR' Sepsis Patients",
            "K-Means clustering across all 2,932 sepsis patients identifies 3 phenotypes: Hypertensive (28.0%), High Shock-Index (30.5%, median SI=0.99, Lactate=1.88), and Low-HR Cryptic (41.5%, median HR=78, SIRS=0). Static SIRS rules miss this largest group.",
        ),
        (
            "3. Hourly Missingness & Lab Ordering Cadence Are Active Signals",
            "Temperature is missing in ~66% of hourly rows yet present in 99.3% of patients; Lactate is missing in 97.3% of rows yet ordered in 31.0% of patients. `Labs_Measured_6h` (median 9 in positive hours) is the #3 global model driver.",
        ),
        (
            "4. Uniform Thresholds Create a Hidden Unit-Level Fairness Gap",
            "Even though our model achieves higher AUROC in Unit 2 (0.841) than Unit 1 (0.819), a single global threshold (0.226) detects 92.4% of Unit 1 sepsis patients vs. only 83.6% in Unit 2 due to lower baseline prevalence.",
        ),
        (
            "5. Explainable Gradient Boosting + Threshold Control Solves Alarm Fatigue",
            f"On 8,068 unseen test patients, HistGradientBoosting reaches AUROC {m_hgb['auroc']:.3f} vs. {m_lr['auroc']:.3f} Logistic baseline. Moving from threshold 0.15 to 0.35 cuts false alarms from 71.3 to 23.7 per 10 patient-days while still catching 80.6% of sepsis patients.",
        ),
    ]
    for title, body in insights:
        st.markdown(f'<div class="insight-box"><strong>{title}</strong><br>{body}</div>', unsafe_allow_html=True)

    st.subheader("3 Practical Clinical & Operational Recommendations")
    decisions = [
        (
            "1. Adopt a Two-Tier Ward Triage Protocol (Watchlist + High Alert)",
            "Pair a sensitive Watchlist tier (~0.25–0.35) for low-cost nurse checks and Lactate draws with a high-precision Escalation tier (~0.55–0.60) for immediate physician sepsis-bundle action—cutting alarm fatigue while preserving early detection.",
        ),
        (
            "2. Replace Static Vital Cutoffs with Composite Shock Index & Local XAI",
            "Because 41.5% of sepsis patients present with SIRS=0 and modest HR changes, bedside monitors should surface Shock Index, 6h vital trends, lab-ordering cadence, and per-patient feature attributions on one screen.",
        ),
        (
            "3. Calibrate Alert Thresholds Separately by ICU Unit",
            "Tune alert thresholds per ICU unit (`Unit 1`, `Unit 2`, `Unspecified`) rather than deploying one hospital-wide cutoff, closing the 8.8 percentage-point detection gap observed in Unit 2.",
        ),
    ]
    for title, body in decisions:
        st.markdown(f'<div class="decision-box"><strong>{title}</strong><br>{body}</div>', unsafe_allow_html=True)

# =====================================================================
# TAB 7: QUICK 4-VITAL SEPSIS SCREENING CHECK + 3D PATIENT BED
# =====================================================================
with tab7:
    st.subheader("Quick 4-Vital Sepsis Screening Check")
    st.caption(
        "Enter the 4 fastest bedside measurements (Heart Rate, Systolic BP, Temperature, Respiratory Rate) to screen whether a patient matches the 6-hour pre-onset sepsis pattern. Background labs stay at ICU medians."
    )

    q_defaults = {"q_hr": 75, "q_sbp": 122, "q_temp": 36.8, "q_resp": 16}
    for k, v in q_defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    qb1, qb2 = st.columns(2)
    if qb1.button("Sample: Healthy Baseline Vitals", width="stretch"):
        st.session_state.update(q_hr=75, q_sbp=122, q_temp=36.8, q_resp=16)
    if qb2.button("Sample: High-Risk Sepsis Vitals", width="stretch"):
        st.session_state.update(q_hr=125, q_sbp=85, q_temp=39.2, q_resp=28)

    q_left, q_right = st.columns([1.0, 1.35])
    with q_left:
        with st.form("quick_4vital_form"):
            st.markdown("**Enter 4 Core Bedside Parameters**")
            q_hr = st.number_input("1. Heart Rate (bpm) — Normal: 60–90", min_value=30, max_value=220, step=1, key="q_hr")
            q_sbp = st.number_input("2. Systolic Blood Pressure (mmHg) — Normal: 110–130", min_value=40, max_value=250, step=1, key="q_sbp")
            q_temp = st.number_input("3. Body Temperature (°C) — Normal: 36.5–37.5", min_value=32.0, max_value=43.0, step=0.1, format="%.1f", key="q_temp")
            q_resp = st.number_input("4. Respiratory Rate (/min) — Normal: 12–18", min_value=6, max_value=60, step=1, key="q_resp")
            submitted = st.form_submit_button("Check Sepsis Status", type="primary", width="stretch")

        meds = bundle["feature_medians"]
        q_params = dict(
            hr=float(q_hr),
            sbp=float(q_sbp),
            dbp=float(meds["DBP"]),
            temp=float(q_temp),
            resp=float(q_resp),
            o2=float(meds["O2Sat"]),
            age=float(meds["Age"]),
            iculos=float(meds["ICULOS"]),
            hr_delta=0.0,
            wbc=float(meds["WBC"]),
            lactate=0.0,
            labs_6h=int(meds["Labs_Measured_6h"]),
        )
        q_prob, _, q_der = score_bed_dict(q_params, bundle)
        is_positive = q_prob >= bundle["screen_threshold"]

        st.markdown(
            f'<div class="kpi-card" style="margin-top:10px;">'
            f'<div class="kpi-label">Derived Bedside Indices</div>'
            f'<div style="font-size:0.95rem; font-weight:700; color:#0B2545;">'
            f'Shock Index (HR/SBP): {q_der["si"]:.2f} &nbsp;|&nbsp; SIRS Proxy: {q_der["sirs"]}/4 &nbsp;|&nbsp; qSOFA Proxy: {q_der["qsofa"]}/2'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with q_right:
        if is_positive:
            res_color = "#EF4444"
            res_bg = "#FEF2F2"
            res_title = "SEPSIS SCREENING: POSITIVE (6-Hour Early-Warning Alert)"
            res_note = (
                f"Risk Score <b>{q_prob*100:.1f}%</b> exceeds the <b>{bundle['screen_threshold']*100:.1f}%</b> screening threshold. "
                "Indicates early physiological deterioration matching pre-onset sepsis — urgent physician review, serum Lactate &amp; blood cultures recommended (not a standalone lab diagnosis)."
            )
            bed_tier = "HIGH SEPSIS RISK ALERT"
        else:
            res_color = "#10B981"
            res_bg = "#ECFDF5"
            res_title = "SEPSIS SCREENING: NEGATIVE (Low Risk)"
            res_note = (
                f"Risk Score <b>{q_prob*100:.1f}%</b> is below the <b>{bundle['screen_threshold']*100:.1f}%</b> screening threshold. "
                "Entered vitals remain within normal ICU baseline. Continue routine hourly monitoring."
            )
            bed_tier = "LOW RISK"

        st.markdown(
            f'<div style="background:{res_bg}; border:2px solid {res_color}; border-radius:12px; padding:14px 18px; margin-bottom:12px;">'
            f'<div style="font-size:1.25rem; font-weight:800; color:{res_color};">{res_title}</div>'
            f'<div style="font-size:0.86rem; color:#1E293B; margin-top:6px; line-height:1.45;">{res_note}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            render_3d_icu_bed_svg(
                f"QUICK CHECK • PATIENT BED",
                bed_tier,
                res_color,
                int(q_hr),
                q_prob * 100.0,
                icu_equipment=is_positive,
            ),
            unsafe_allow_html=True,
        )
