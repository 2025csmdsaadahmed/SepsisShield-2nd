"""
Build SepsisShield_Phase3_Final.pptx from Sepsis-2.pptx.
Preserves Slide 1 (Title/Team), Slides 2-10 (Phase 2 EDA & Preprocessing), and Slide 15 (Thank you!),
and populates Slides 11-14 with cohesive Phase 3 content matching exact verified metrics.
"""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent
SRC_PPTX = BASE_DIR / "Sepsis-2.pptx"
OUT_PPTX = BASE_DIR / "SepsisShield_Phase3_Final.pptx"

NAVY = RGBColor(0x14, 0x23, 0x42)
BLUE = RGBColor(0x24, 0x58, 0xE6)
TEAL = RGBColor(0x0D, 0x94, 0x88)
GREEN = RGBColor(0x10, 0xB9, 0x81)
RED = RGBColor(0xEF, 0x44, 0x44)
AMBER = RGBColor(0xD9, 0x77, 0x06)
SLATE = RGBColor(0x47, 0x55, 0x69)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_GREEN = RGBColor(0xEC, 0xFD, 0xF5)
SOFT_RED = RGBColor(0xFE, 0xF2, 0xF2)
SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

FONT = "Aptos"


def set_slide_bg(slide, color: RGBColor = BG_LIGHT) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, eyebrow: str, title: str, subtitle: str, page_num: str) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(20.0), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.32), Inches(16.0), Inches(0.35))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = eyebrow
    r.font.name = FONT
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = BLUE

    # Page pill top-right
    pill = slide.shapes.add_textbox(Inches(17.5), Inches(0.32), Inches(1.7), Inches(0.35))
    ptf = pill.text_frame
    ptf.margin_left = ptf.margin_top = ptf.margin_right = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = page_num
    pr.font.name = FONT
    pr.font.size = Pt(13)
    pr.font.bold = True
    pr.font.color.rgb = MUTED

    # Title
    t_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.68), Inches(18.4), Inches(0.65))
    ttf = t_box.text_frame
    ttf.word_wrap = True
    ttf.margin_left = ttf.margin_top = ttf.margin_right = ttf.margin_bottom = 0
    tp = ttf.paragraphs[0]
    tr = tp.add_run()
    tr.text = title
    tr.font.name = FONT
    tr.font.size = Pt(31)
    tr.font.bold = True
    tr.font.color.rgb = NAVY

    # Subtitle
    s_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.30), Inches(18.4), Inches(0.40))
    stf = s_box.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = subtitle
    sr.font.name = FONT
    sr.font.size = Pt(15)
    sr.font.color.rgb = MUTED


def add_footer(slide, text: str = "NIErnaya 2026  •  Team OUTLIERS MINDS (DAV-26-065)  •  SepsisShield Phase 3") -> None:
    fb = slide.shapes.add_textbox(Inches(0.8), Inches(10.72), Inches(18.4), Inches(0.35))
    ftf = fb.text_frame
    ftf.margin_left = ftf.margin_top = ftf.margin_right = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = text
    fr.font.name = FONT
    fr.font.size = Pt(11.5)
    fr.font.color.rgb = MUTED


def add_kpi_strip(slide, items: list[tuple[str, str, str, RGBColor]], top_in: float = 1.85) -> None:
    n = len(items)
    gap = 0.28
    total_w = 18.4
    card_w = (total_w - gap * (n - 1)) / n
    for i, (val, label, sub, accent) in enumerate(items):
        x = 0.8 + i * (card_w + gap)
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(top_in), Inches(card_w), Inches(1.22))
        card.adjustments[0] = 0.08
        card.fill.solid()
        card.fill.fore_color.rgb = WHITE
        card.line.color.rgb = BORDER_GRAY
        card.line.width = Pt(1.2)

        # Left accent stripe
        stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(top_in + 0.14), Inches(0.08), Inches(0.94))
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = accent
        stripe.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(x + 0.22), Inches(top_in + 0.12), Inches(card_w - 0.32), Inches(1.02))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        p1 = tf.paragraphs[0]
        r1 = p1.add_run()
        r1.text = val
        r1.font.name = FONT
        r1.font.size = Pt(24)
        r1.font.bold = True
        r1.font.color.rgb = accent

        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = label
        r2.font.name = FONT
        r2.font.size = Pt(11.5)
        r2.font.bold = True
        r2.font.color.rgb = NAVY

        p3 = tf.add_paragraph()
        r3 = p3.add_run()
        r3.text = sub
        r3.font.name = FONT
        r3.font.size = Pt(10.5)
        r3.font.color.rgb = MUTED


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    bullets: list[tuple[str, str]],
    accent: RGBColor = BLUE,
    bg: RGBColor = WHITE,
    title_size: int = 16,
    body_size: int = 12.5,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.color.rgb = BORDER_GRAY
    box.line.width = Pt(1.2)

    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.18), Inches(y + 0.14), Inches(w - 0.36), Inches(0.05))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = accent
    top_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.24), Inches(y + 0.28), Inches(w - 0.48), Inches(h - 0.40))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(8)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    for head, desc in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(6)
        if head:
            rh = p.add_run()
            rh.text = f"{head}: "
            rh.font.name = FONT
            rh.font.size = Pt(body_size)
            rh.font.bold = True
            rh.font.color.rgb = NAVY
        rd = p.add_run()
        rd.text = desc
        rd.font.name = FONT
        rd.font.size = Pt(body_size)
        rd.font.color.rgb = SLATE


def style_table(table, col_widths_in: list[float], headers: list[str], rows: list[list[str]], header_bg: RGBColor = NAVY) -> None:
    for j, w in enumerate(col_widths_in):
        table.columns[j].width = Inches(w)

    for j, h_text in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, row_vals in enumerate(rows, start=1):
        row_bg = WHITE if i % 2 == 1 else BG_LIGHT
        for j, val in enumerate(row_vals):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(11.5)
            r.font.bold = (j == 0)
            r.font.color.rgb = NAVY if j == 0 else SLATE


def build_slide_11(slide) -> None:
    """Feature Engineering, Training-Only PCA & Sepsis Sub-Phenotype Discovery."""
    set_slide_bg(slide)
    add_header(
        slide,
        "SEPSISSHIELD  /  PHASE 3  /  FEATURE ENGINEERING, PCA & PHENOTYPES",
        "From 77 Cleaned Columns to 104 Causal Features & 3 Sepsis Phenotypes",
        "Zero-leakage clinical indices, 6-hour backward trajectories, training-only PCA, and unsupervised K-Means sub-phenotyping",
        "11 / 15",
    )
    add_kpi_strip(
        slide,
        [
            ("77 → 104", "FEATURE EXPANSION", "+27 causal clinical & temporal cols", BLUE),
            ("66.5%", "PCA VARIANCE (6 PCs)", "Fitted on training patients only", TEAL),
            ("3 Clusters", "SEPSIS PHENOTYPES", "K-Means across 2,932 sepsis cases", GREEN),
            ("41.5%", "CRYPTIC LOW-HR GROUP", "Median HR 78 bpm & SIRS = 0 at onset", RED),
        ],
    )

    add_card(
        slide,
        0.8,
        3.32,
        8.95,
        7.10,
        "1. Four Causal Feature Families (Sorted by Patient_ID & ICULOS)",
        [
            ("Hemodynamic Ratios", "Shock Index (HR / SBP), Modified Shock Index (HR / MAP), and Pulse Pressure (SBP − DBP) capture subtle circulatory stress."),
            ("Clinical Screening Proxies", "Hourly SIRS Score (0–4 from Temp, HR, Resp/PaCO2, WBC) and qSOFA Proxy (0–2 from SBP ≤ 100, Resp ≥ 22)."),
            ("6-Hour Rolling Trajectories", "Strictly backward-looking rolling mean, std volatility, and 6h delta (t minus t−6) for HR, MAP, Temp, Resp, O2Sat, Shock Index."),
            ("Informative Testing Cadence", "Labs_Measured_Hour & Labs_Measured_6h quantify clinician suspicion — positive hours average 9 labs measured in past 6h."),
            ("Training-Only PCA", "Median imputation + StandardScaler + 6-component PCA fitted strictly on 80% training patients; PC1 (22.7%) & PC2 (16.2%) separate hemodynamic & vital spread."),
        ],
        accent=BLUE,
        title_size=16,
        body_size=12.5,
    )

    # Right side: K-Means Phenotypes card + table
    right_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.05), Inches(3.32), Inches(9.15), Inches(7.10))
    right_box.adjustments[0] = 0.04
    right_box.fill.solid()
    right_box.fill.fore_color.rgb = WHITE
    right_box.line.color.rgb = BORDER_GRAY
    right_box.line.width = Pt(1.2)

    rt = slide.shapes.add_textbox(Inches(10.30), Inches(3.52), Inches(8.65), Inches(0.85))
    rtf = rt.text_frame
    rtf.word_wrap = True
    p0 = rtf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "2. Unsupervised Sepsis Sub-Phenotypes (N = 2,932 First Positive Hours)"
    r0.font.name = FONT
    r0.font.size = Pt(16)
    r0.font.bold = True
    r0.font.color.rgb = NAVY
    p1 = rtf.add_paragraph()
    r1 = p1.add_run()
    r1.text = "K-Means (k=3) on standardized vitals, WBC & Lactate reveals why static rule alerts fail:"
    r1.font.name = FONT
    r1.font.size = Pt(12)
    r1.font.color.rgb = MUTED

    tbl_shape = slide.shapes.add_table(4, 7, Inches(10.30), Inches(4.48), Inches(8.65), Inches(2.55))
    style_table(
        tbl_shape.table,
        [2.75, 0.90, 0.90, 0.90, 0.95, 1.05, 1.20],
        ["Phenotype", "Share", "HR", "SBP", "Shock Idx", "SIRS", "Lactate"],
        [
            ["1. High SBP", "28.0%", "92", "149", "0.60", "1.0", "1.40"],
            ["2. High Shock Index", "30.5%", "105", "105", "0.99", "2.0", "1.88"],
            ["3. Low-HR Cryptic", "41.5%", "78", "115", "0.69", "0.0", "1.50"],
        ],
        header_bg=NAVY,
    )

    add_card(
        slide,
        10.30,
        7.35,
        8.65,
        2.78,
        "Key Analytical Takeaway",
        [
            ("Why SIRS Alone Fails", "Phenotype 3 represents 41.5% (1,217) of all sepsis patients yet presents with normal/low HR (78 bpm) and SIRS = 0 at first warning."),
            ("Need for Multi-Signal ML", "Combining 6h trends, Shock Index, and lab-ordering cadence (`Labs_Measured_6h`) catches cryptic deterioration missed by single-vital thresholds."),
        ],
        accent=RED,
        bg=SOFT_RED,
        title_size=14,
        body_size=12,
    )

    add_footer(slide)


def build_slide_12(slide) -> None:
    """Leakage-Free ML, Alarm-Fatigue Simulator & Algorithmic Fairness Audit."""
    set_slide_bg(slide)
    add_header(
        slide,
        "SEPSISSHIELD  /  PHASE 3  /  EARLY-WARNING MODEL, ALARM FATIGUE & FAIRNESS",
        "Patient-Split Validation, Operational Thresholds & ICU Unit Equity",
        "Evaluated strictly on 8,068 unseen test patients (310,997 hours) with 0 patient overlap against 32,268 training patients",
        "12 / 15",
    )
    add_kpi_strip(
        slide,
        [
            ("0.8378", "TEST AUROC (HGB)", "vs. 0.7775 Logistic baseline", BLUE),
            ("0.1207", "TEST AUPRC", "6.7× lift over 0.018 base rate", TEAL),
            ("91.3%", "PATIENTS DETECTED", "At 0.226 sensitivity screen cutoff", GREEN),
            ("8.8 pts", "UNIT 2 EQUITY GAP", "83.6% Unit 2 vs 92.4% Unit 1 recall", AMBER),
        ],
    )

    add_card(
        slide,
        0.8,
        3.32,
        8.95,
        3.40,
        "1. Leakage-Free Model Benchmark & Top Global Drivers",
        [
            ("Patient-Level Split", "GroupShuffleSplit on Patient_ID ensures zero same-patient leakage across train (1.24M rows) and test (311K rows)."),
            ("Native Missingness Handling", "HistGradientBoosting handles sparse lab NaNs directly without distorting clinical missingness patterns."),
            ("Top 5 Permutation Drivers", "ICULOS (0.090), HospAdmTime (0.024), Labs_Measured_6h (0.016), Unit1 (0.013), and Resp_roll6_mean (0.009)."),
        ],
        accent=BLUE,
        title_size=15,
        body_size=12,
    )

    # Top-right: Threshold Sweep Table
    sw_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.05), Inches(3.32), Inches(9.15), Inches(3.40))
    sw_box.adjustments[0] = 0.04
    sw_box.fill.solid()
    sw_box.fill.fore_color.rgb = WHITE
    sw_box.line.color.rgb = BORDER_GRAY
    sw_box.line.width = Pt(1.2)

    st_hdr = slide.shapes.add_textbox(Inches(10.30), Inches(3.46), Inches(8.65), Inches(0.45))
    p = st_hdr.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "2. Alarm-Fatigue Tradeoff Across Operating Thresholds (Held-Out Test)"
    r.font.name = FONT
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = NAVY

    tbl_sw = slide.shapes.add_table(5, 5, Inches(10.30), Inches(3.98), Inches(8.65), Inches(2.50))
    style_table(
        tbl_sw.table,
        [1.75, 1.75, 1.85, 1.65, 1.65],
        ["Threshold", "Patients Caught", "False Alarms / 10 Pt-Days", "Hourly Recall", "Precision"],
        [
            ["0.15 (Broad)", "97.5%", "71.3", "81.2%", "4.4%"],
            ["0.25 (Watchlist)", "88.9%", "38.8", "67.2%", "6.6%"],
            ["0.35 (Balanced)", "80.6%", "23.7", "55.3%", "8.6%"],
            ["0.60 (High Alert)", "50.5%", "7.0", "29.9%", "14.7%"],
        ],
        header_bg=BLUE,
    )

    # Bottom: Fairness Audit
    fair_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.95), Inches(18.4), Inches(3.50))
    fair_box.adjustments[0] = 0.04
    fair_box.fill.solid()
    fair_box.fill.fore_color.rgb = WHITE
    fair_box.line.color.rgb = BORDER_GRAY
    fair_box.line.width = Pt(1.2)

    fh = slide.shapes.add_textbox(Inches(1.05), Inches(7.10), Inches(17.9), Inches(0.45))
    fr = fh.text_frame.paragraphs[0].add_run()
    fr.text = "3. Algorithmic Fairness & ICU Unit Audit (Why Unit-Specific Calibration Matters)"
    fr.font.name = FONT
    fr.font.size = Pt(15.5)
    fr.font.bold = True
    fr.font.color.rgb = NAVY

    tbl_fair = slide.shapes.add_table(6, 6, Inches(1.05), Inches(7.62), Inches(10.60), Inches(2.58))
    style_table(
        tbl_fair.table,
        [2.20, 1.65, 1.65, 1.60, 1.60, 1.90],
        ["Subgroup", "Test Patients", "Sepsis Cases", "AUROC", "AUPRC", "Detection Rate"],
        [
            ["ICU Unit 1 (7.87% prev)", "2,449", "197", "0.8190", "0.1131", "92.39%"],
            ["ICU Unit 2 (5.22% prev)", "2,511", "122", "0.8407", "0.1133", "83.61%"],
            ["Unspecified Unit (8.43%)", "3,108", "232", "0.8460", "0.1378", "94.40%"],
            ["Female (0)", "3,569", "209", "0.8296", "0.0931", "88.04%"],
            ["Male (1)", "4,499", "342", "0.8419", "0.1447", "93.27%"],
        ],
        header_bg=TEAL,
    )

    add_card(
        slide,
        11.90,
        7.62,
        7.05,
        2.58,
        "Fairness Insight for Hospital Deployment",
        [
            ("Hidden Threshold Bias", "Unit 2 actually has higher AUROC (0.841) than Unit 1 (0.819), yet a uniform 0.226 threshold misses 16.4% of Unit 2 cases because Unit 2 has lower baseline sepsis prevalence."),
            ("Action", "Calibrate alert cutoffs per ICU unit rather than deploying a single global threshold."),
        ],
        accent=AMBER,
        bg=SOFT_AMBER,
        title_size=14,
        body_size=11.5,
    )

    add_footer(slide)


def build_slide_13(slide) -> None:
    """Working Live Dashboard & 12-Bed ICU Command Center."""
    set_slide_bg(slide)
    add_header(
        slide,
        "SEPSISSHIELD  /  PHASE 3  /  WORKING LIVE APPLICATION",
        "Interactive 6-Tab Streamlit + Plotly Clinical Decision Platform",
        "All 1.55M rows pre-aggregated into sub-second Parquet tables + pre-trained local ML inference (<5 ms per patient)",
        "13 / 15",
    )

    tabs = [
        ("TAB 1: Overview & KPIs", "Cohort filters (Unit, Age, Gender, Sepsis), prevalence cards, ICULOS risk curve", BLUE),
        ("TAB 2: EDA & Phenotypes", "Missingness fingerprint, -12h to +6h trajectories, K-Means phenotypes, Mann-Whitney U", TEAL),
        ("TAB 3: FE & PCA Lab", "Shock Index / SIRS separation, PCA scree plot, loadings heatmap & test scatter", BLUE),
        ("TAB 4: 12-Bed ICU Ward", "Live Ward Clock scrubbing, auto-sorted risk beds & one-click Bed XAI waterfall", RED),
        ("TAB 5: ML, XAI & Fairness", "Threshold alarm-fatigue simulator, unit/gender audit, patient replay & What-If", GREEN),
        ("TAB 6: Clinical Decisions", "5 data-backed insights & 3 operational recommendations tied to live metrics", AMBER),
    ]
    gap = 0.22
    w_tab = (18.4 - gap * 5) / 6
    for i, (t_head, t_desc, acc) in enumerate(tabs):
        x = 0.8 + i * (w_tab + gap)
        add_card(slide, x, 1.88, w_tab, 1.75, t_head, [("", t_desc)], accent=acc, title_size=12.5, body_size=10.5)

    add_card(
        slide,
        0.8,
        3.90,
        5.90,
        6.50,
        "1. Live 12-Bed ICU Command Center",
        [
            ("Multi-Patient Triage", "Monitors 12 unseen test patients simultaneously instead of isolated single-patient charts."),
            ("Real-Time Ward Clock", "Scrubbing Hour 6 → 36 shows beds shifting dynamically across STABLE, WATCHLIST, and HIGH ALERT tiers."),
            ("Actionable Bed Cards", "Every bed displays live Risk %, HR + 6h Trend Arrow (↑/↓), MAP, Shock Index, SIRS, and label status."),
            ("One-Click Bed Drilldown", "Selecting any bed renders its full hourly risk curve alongside its live local XAI explanation."),
        ],
        accent=RED,
        bg=SOFT_RED,
        title_size=16,
        body_size=12.5,
    )

    add_card(
        slide,
        7.05,
        3.90,
        5.90,
        6.50,
        "2. Real-Time Local Explainable AI",
        [
            ("Batched Perturbation XAI", "Computes exact model risk shift (percentage points vs. ICU median) for 16 clinical drivers in <5 ms."),
            ("Patient-Hour Transparency", "Answers 'Why is Patient #X flagged at Hour t?'—turning black-box scores into bedside clarity."),
            ("Bedside What-If Simulator", "Clinicians adjust HR, SBP, Temp, Resp, O2Sat, WBC, Lactate & 6h HR change to test escalation scenarios live."),
            ("Tiered Clinical Guidance", "Automatically pairs risk tiers with concrete nursing check vs. sepsis-bundle physician actions."),
        ],
        accent=BLUE,
        bg=SOFT_BLUE,
        title_size=16,
        body_size=12.5,
    )

    add_card(
        slide,
        13.30,
        3.90,
        5.90,
        6.50,
        "3. Demo Engineering & Reliability",
        [
            ("Zero Live Training Risk", "Model (396 KB) and 14 Parquet summaries (~2.4 MB total) are pre-computed and cached in memory."),
            ("Verified End-to-End", "Tested automatically with Streamlit AppTest across all 6 tabs and interactive slider states with 0 errors."),
            ("Localhost Privacy", "Runs 100% locally (`streamlit run app.py`) — patient ICU timelines never leave the hospital laptop."),
            ("15-Min Finale Ready", "Built for smooth live demonstration in front of the jury without waiting on 1.55M-row CSV reloads."),
        ],
        accent=GREEN,
        bg=SOFT_GREEN,
        title_size=16,
        body_size=12.5,
    )

    add_footer(slide)


def build_slide_14(slide) -> None:
    """5 Key Insights & 3 Practical Clinical Recommendations."""
    set_slide_bg(slide)
    add_header(
        slide,
        "SEPSISSHIELD  /  GRAND FINALE  /  FROM DATA TO DECISION",
        "Five Data-Backed Insights & Three Practical ICU Recommendations",
        "Translating 1.55 million ICU hours of analytical evidence into deployable hospital triage decisions",
        "14 / 15",
    )

    add_card(
        slide,
        0.8,
        1.90,
        9.45,
        8.55,
        "5 Meaningful Insights Discovered From the Data",
        [
            ("1. Extreme Imbalance & Unit Skew", "Only 1.80% of hourly rows (7.27% of patients) are positive, with Unit 1 (7.87%), Unit 2 (5.22%), and Unspecified (8.43%) showing distinct risk baselines."),
            ("2. 41.5% Cryptic Low-HR Sepsis Phenotype", "K-Means clustering reveals 41.5% of sepsis patients present with median HR 78 bpm and SIRS = 0 at first warning — explaining why rule-based SIRS fails."),
            ("3. Missingness Is Clinical Intent", "Lactate is missing in 97.3% of hours yet ordered for 31.0% of patients; 6h lab-ordering cadence (Labs_Measured_6h, median 9 in positive hours) is the #3 model driver."),
            ("4. Uniform Cutoffs Create a Unit Bias", "A single global threshold (0.226) misses 16.4% of Unit 2 sepsis patients (83.6% recall vs. 92.4% in Unit 1) despite Unit 2 having higher AUROC (0.841)."),
            ("5. Threshold Control Cuts Alarm Fatigue", "On 8,068 unseen test patients, HistGradientBoosting reaches AUROC 0.838; shifting from 0.15 to 0.35 cuts false alarms by 67% (71.3 → 23.7 / 10 pt-days) at 80.6% detection."),
        ],
        accent=BLUE,
        title_size=17,
        body_size=12.5,
    )

    add_card(
        slide,
        10.55,
        1.90,
        8.65,
        8.55,
        "3 Practical Recommendations Supported by Analysis",
        [
            ("1. Deploy a Two-Tier Ward Triage Protocol", "Use a sensitive Watchlist threshold (~0.25–0.35) to trigger low-cost nursing re-checks and early Lactate draws, while reserving the High-Alert tier (~0.55–0.60) for immediate physician sepsis-bundle escalation — balancing early catch rate with low alarm fatigue."),
            ("2. Embed Composite Shock Index & Local XAI at Bedside", "Replace isolated vital-sign alarms with Shock Index (HR/SBP), 6-hour rolling vital deltas, lab-ordering cadence, and live per-patient XAI drivers so clinicians detect cryptic normotensive/low-HR deterioration hours earlier."),
            ("3. Calibrate Alert Thresholds Separately Per ICU Unit", "Tune alert thresholds independently for Unit 1, Unit 2, and Unspecified hospital cohorts rather than applying a one-size-fits-all cutoff, eliminating the 8.8 percentage-point detection gap in lower-prevalence wards."),
        ],
        accent=GREEN,
        bg=SOFT_GREEN,
        title_size=17,
        body_size=13.0,
    )

    add_footer(slide)


def main() -> None:
    prs = Presentation(str(SRC_PPTX))
    # Slides 11, 12, 13, 14 are indices 10, 11, 12, 13 (currently blank placeholders)
    build_slide_11(prs.slides[10])
    build_slide_12(prs.slides[11])
    build_slide_13(prs.slides[12])
    build_slide_14(prs.slides[13])
    prs.save(str(OUT_PPTX))
    print(f"Saved updated Phase 3 deck to {OUT_PPTX} ({len(prs.slides)} slides total)")


if __name__ == "__main__":
    main()
