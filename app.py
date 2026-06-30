import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from data_generator import generate_student_dataset
from ml_models import (train_score_predictor, train_grade_classifier,
                       perform_kmeans_clustering, predict_for_student,
                       get_elbow_inertia, SUBJECT_COLS, FEATURE_COLS, preprocess_data)
from study_planner import (analyze_student_performance, generate_study_plan,
                            generate_performance_report, SUBJECT_DISPLAY)

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }
    .block-container { padding: 1.5rem 2rem 2rem; max-width: 1400px; }

    .hero-card {
        background: linear-gradient(135deg, #1a1f35 0%, #0f1429 50%, #1a2744 100%);
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
    }
    .hero-title {
        font-size: 2.1rem; font-weight: 700;
        background: linear-gradient(90deg, #818cf8, #38bdf8, #34d399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin: 0 0 6px;
    }
    .hero-subtitle { color: #94a3b8; font-size: 1rem; margin: 0; }

    .metric-card {
        background: #1e2433;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #e2e8f0; line-height: 1; }
    .metric-label { font-size: 0.78rem; color: #64748b; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-delta-pos { color: #34d399; font-size: 0.82rem; }
    .metric-delta-neg { color: #f87171; font-size: 0.82rem; }

    .section-header {
        font-size: 1.2rem; font-weight: 600; color: #e2e8f0;
        border-left: 3px solid #6366f1; padding-left: 12px;
        margin: 24px 0 16px;
    }

    .risk-badge-high { background: #450a0a; color: #fca5a5; border: 1px solid #991b1b; border-radius: 6px; padding: 3px 10px; font-size: 0.78rem; font-weight: 600; }
    .risk-badge-medium { background: #431407; color: #fdba74; border: 1px solid #9a3412; border-radius: 6px; padding: 3px 10px; font-size: 0.78rem; font-weight: 600; }
    .risk-badge-low { background: #052e16; color: #86efac; border: 1px solid #166534; border-radius: 6px; padding: 3px 10px; font-size: 0.78rem; font-weight: 600; }

    .insight-box {
        background: #1a1f35;
        border-left: 4px solid #6366f1;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 10px 0;
        color: #cbd5e1;
        font-size: 0.9rem;
    }
    .warning-box {
        background: #1c1206;
        border-left: 4px solid #f59e0b;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 10px 0;
        color: #fde68a;
        font-size: 0.9rem;
    }
    .success-box {
        background: #052014;
        border-left: 4px solid #10b981;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 10px 0;
        color: #a7f3d0;
        font-size: 0.9rem;
    }
    .danger-box {
        background: #1a0707;
        border-left: 4px solid #ef4444;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 10px 0;
        color: #fca5a5;
        font-size: 0.9rem;
    }

    .plan-card {
        background: #1e2433;
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
    }
    .plan-day { font-size: 1rem; font-weight: 600; color: #818cf8; margin-bottom: 8px; }
    .plan-focus { font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; }

    .subject-chip {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
        margin: 2px 3px;
    }

    .stDataFrame { font-size: 0.85rem; }
    .stSelectbox > div > div { background: #1e2433 !important; }
    .stSlider > div { background: transparent; }

    div[data-testid="stSidebarContent"] {
        background: #0d1117;
        border-right: 1px solid rgba(255,255,255,0.05);
    }

    .sidebar-logo {
        font-size: 1.4rem; font-weight: 700;
        background: linear-gradient(90deg, #818cf8, #38bdf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    .sidebar-tagline { color: #475569; font-size: 0.75rem; margin-bottom: 20px; }

    .stTabs [data-baseweb="tab-list"] { background: #1e2433; border-radius: 10px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { color: #94a3b8; border-radius: 8px; }
    .stTabs [aria-selected="true"] { background: #312e81 !important; color: #e0e7ff !important; }

    .score-gauge { font-family: 'JetBrains Mono', monospace; }
</style>
""", unsafe_allow_html=True)

# ─── Color Palette (for Plotly) ──────────────────────────────────────────────
PLOTLY_TEMPLATE = "plotly_dark"
ACCENT_COLORS = ["#6366f1", "#38bdf8", "#34d399", "#f59e0b", "#f87171", "#a78bfa"]
GRADE_COLORS = {"A+": "#10b981", "A": "#34d399", "B": "#38bdf8",
                "C": "#f59e0b", "D": "#fb923c", "F": "#ef4444"}
RISK_COLORS = {"Low": "#34d399", "Medium": "#f59e0b", "High": "#ef4444"}


# ─── Session State Init ──────────────────────────────────────────────────────
def init_session():
    defaults = {
        "df": None, "df_clustered": None, "reg_model": None, "reg_scaler": None,
        "reg_metrics": None, "feature_importance": None, "clf_model": None,
        "clf_scaler": None, "clf_le": None, "clf_acc": None,
        "kmeans": None, "kmeans_scaler": None, "cluster_feats": None,
        "model_trained": False, "active_tab": "Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─── Helper Functions ────────────────────────────────────────────────────────
def format_score(s, decimals=1):
    return f"{s:.{decimals}f}"

def score_color(s):
    if s >= 80: return "#34d399"
    elif s >= 65: return "#38bdf8"
    elif s >= 50: return "#f59e0b"
    else: return "#ef4444"

def risk_html(risk):
    cls = f"risk-badge-{risk.lower()}"
    return f'<span class="{cls}">{risk}</span>'

def grade_badge(grade):
    colors = {"A+": "#10b981","A": "#34d399","B": "#38bdf8","C": "#f59e0b","D": "#fb923c","F": "#ef4444"}
    c = colors.get(grade, "#94a3b8")
    return f'<span style="background:{c}22;color:{c};border:1px solid {c}55;border-radius:6px;padding:2px 10px;font-weight:600;">{grade}</span>'

def get_subject_cols_present(df):
    return [c for c in SUBJECT_COLS if c in df.columns]

def compute_eda_stats(df):
    stats = {}
    stats["total"] = len(df)
    stats["avg_score"] = df["Final_Score"].mean() if "Final_Score" in df.columns else 0
    stats["avg_attendance"] = df["Attendance_Percentage"].mean() if "Attendance_Percentage" in df.columns else 0
    stats["at_risk"] = (df["Risk_Level"] == "High").sum() if "Risk_Level" in df.columns else 0
    stats["avg_study"] = df["Study_Hours_Per_Day"].mean() if "Study_Hours_Per_Day" in df.columns else 0
    if "Grade" in df.columns:
        stats["grade_dist"] = df["Grade"].value_counts().to_dict()
    return stats


# ─── Load Data ───────────────────────────────────────────────────────────────
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = generate_student_dataset(250)
    return df


# ─── Run All Models ──────────────────────────────────────────────────────────
def run_all_models(df, model_type="Random Forest"):
    with st.spinner("⚙️ Training ML models and running analytics..."):
        df_c, km, km_sc, c_feats = perform_kmeans_clustering(df)
        st.session_state.df_clustered = df_c
        st.session_state.kmeans = km
        st.session_state.kmeans_scaler = km_sc
        st.session_state.cluster_feats = c_feats

        reg_model, reg_scaler, reg_metrics, fi = train_score_predictor(df, model_type)
        st.session_state.reg_model = reg_model
        st.session_state.reg_scaler = reg_scaler
        st.session_state.reg_metrics = reg_metrics
        st.session_state.feature_importance = fi

        clf_model, clf_scaler, clf_le, clf_acc = train_grade_classifier(df)
        st.session_state.clf_model = clf_model
        st.session_state.clf_scaler = clf_scaler
        st.session_state.clf_le = clf_le
        st.session_state.clf_acc = clf_acc
        st.session_state.model_trained = True
    st.success("✅ Models trained successfully!")


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="sidebar-logo">🎓 EduPredict AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-tagline">Student Performance Intelligence Platform</div>', unsafe_allow_html=True)
        st.divider()

        st.markdown("**📁 Data Source**")
        data_source = st.radio("", ["Use Sample Dataset", "Upload CSV File"], label_visibility="collapsed")

        uploaded_file = None
        if data_source == "Upload CSV File":
            uploaded_file = st.file_uploader("Upload student CSV", type=["csv"],
                                              help="CSV must include columns for scores, attendance, etc.")

        st.markdown("**🤖 ML Model**")
        model_choice = st.selectbox("Prediction Model", ["Random Forest", "Gradient Boosting", "XGBoost"])

        st.markdown("**🔢 Clustering**")
        n_clusters = st.slider("Number of Student Segments", 2, 6, 4)

        if st.button("🚀 Load Data & Train Models", type="primary", use_container_width=True):
            df = load_data(uploaded_file)
            st.session_state.df = df
            run_all_models(df, model_choice)
            # Re-cluster with chosen n
            df_c, km, km_sc, c_feats = perform_kmeans_clustering(df, n_clusters)
            st.session_state.df_clustered = df_c
            st.session_state.kmeans = km
            st.session_state.kmeans_scaler = km_sc
            st.session_state.cluster_feats = c_feats

        st.divider()
        if st.session_state.df is not None:
            df = st.session_state.df
            st.markdown("**📊 Dataset Info**")
            st.markdown(f"- 👥 Students: **{len(df)}**")
            st.markdown(f"- 📋 Features: **{len(df.columns)}**")
            if "Department" in df.columns:
                st.markdown(f"- 🏫 Departments: **{df['Department'].nunique()}**")
            if "Risk_Level" in df.columns:
                n_risk = (df["Risk_Level"] == "High").sum()
                st.markdown(f"- ⚠️ At-Risk: **{n_risk}**")
        else:
            st.info("👆 Click the button above to load data and start analysis.")

        st.divider()
        st.markdown('<div style="color:#475569;font-size:0.72rem;">Built with Python · Streamlit · Scikit-Learn · Plotly<br>100% Free & Open Source</div>', unsafe_allow_html=True)

    return model_choice, n_clusters


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: DASHBOARD / EDA
# ═══════════════════════════════════════════════════════════════════════════
def render_dashboard(df):
    st.markdown('<div class="hero-card"><div class="hero-title">Academic Analytics Dashboard</div><div class="hero-subtitle">Exploratory Data Analysis · Performance Trends · Key Insights</div></div>', unsafe_allow_html=True)

    stats = compute_eda_stats(df)

    # KPI Row
    cols = st.columns(5)
    kpis = [
        ("👥", str(stats["total"]), "Total Students"),
        ("📊", f"{stats['avg_score']:.1f}", "Avg Score"),
        ("📅", f"{stats['avg_attendance']:.1f}%", "Avg Attendance"),
        ("📚", f"{stats['avg_study']:.1f}h", "Avg Study/Day"),
        ("⚠️", str(stats["at_risk"]), "At-Risk Students"),
    ]
    for col, (icon, val, label) in zip(cols, kpis):
        with col:
            st.markdown(f'<div class="metric-card"><div style="font-size:1.5rem">{icon}</div><div class="metric-value">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Score & Grade Distribution</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        if "Final_Score" in df.columns:
            fig = px.histogram(df, x="Final_Score", nbins=25, color_discrete_sequence=["#6366f1"],
                               title="Final Score Distribution", template=PLOTLY_TEMPLATE)
            fig.add_vline(x=df["Final_Score"].mean(), line_dash="dash", line_color="#f59e0b",
                          annotation_text=f"Mean: {df['Final_Score'].mean():.1f}")
            fig.update_layout(bargap=0.05, height=330, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if "Grade" in df.columns:
            grade_order = ["A+","A","B","C","D","F"]
            grade_df = df["Grade"].value_counts().reindex(grade_order, fill_value=0).reset_index()
            grade_df.columns = ["Grade","Count"]
            fig = px.bar(grade_df, x="Grade", y="Count", title="Grade Distribution",
                         color="Grade", color_discrete_map=GRADE_COLORS, template=PLOTLY_TEMPLATE)
            fig.update_layout(height=330, margin=dict(t=40,b=20,l=20,r=20), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">Attendance & Study Habits Analysis</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        if "Attendance_Percentage" in df.columns and "Final_Score" in df.columns:
            fig = px.scatter(df, x="Attendance_Percentage", y="Final_Score",
                             color="Risk_Level" if "Risk_Level" in df.columns else None,
                             color_discrete_map=RISK_COLORS,
                             title="Attendance vs Final Score", template=PLOTLY_TEMPLATE,
                             opacity=0.7)
            # Manual trendline using numpy (no statsmodels needed)
            x_vals = df["Attendance_Percentage"].dropna().values
            y_vals = df["Final_Score"].dropna().values
            if len(x_vals) > 1:
                m, b = np.polyfit(x_vals, y_vals, 1)
                x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
                fig.add_trace(go.Scatter(x=x_line, y=m*x_line+b, mode="lines",
                                         line=dict(color="#f59e0b", width=2, dash="dash"),
                                         name="Trend", showlegend=False))
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if "Study_Hours_Per_Day" in df.columns and "Final_Score" in df.columns:
            fig = px.scatter(df, x="Study_Hours_Per_Day", y="Final_Score",
                             color="Grade" if "Grade" in df.columns else None,
                             color_discrete_map=GRADE_COLORS,
                             title="Study Hours vs Performance", template=PLOTLY_TEMPLATE,
                             opacity=0.7)
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    with c3:
        if "Risk_Level" in df.columns:
            risk_counts = df["Risk_Level"].value_counts()
            fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                         color=risk_counts.index, color_discrete_map=RISK_COLORS,
                         title="Risk Level Distribution", template=PLOTLY_TEMPLATE,
                         hole=0.5)
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    # Subject-wise analysis
    subj_cols = get_subject_cols_present(df)
    if subj_cols:
        st.markdown('<div class="section-header">Subject-Wise Score Analysis</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        with c1:
            subj_means = {SUBJECT_DISPLAY.get(c, c): df[c].mean() for c in subj_cols}
            subj_df = pd.DataFrame(list(subj_means.items()), columns=["Subject", "Avg Score"])
            subj_df = subj_df.sort_values("Avg Score")
            colors = [score_color(v) for v in subj_df["Avg Score"]]
            fig = go.Figure(go.Bar(x=subj_df["Avg Score"], y=subj_df["Subject"],
                                   orientation="h", marker_color=colors,
                                   text=subj_df["Avg Score"].round(1), textposition="outside"))
            fig.update_layout(title="Average Score by Subject", template=PLOTLY_TEMPLATE,
                              height=320, margin=dict(t=40,b=20,l=20,r=100))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            subj_display_cols = {c: SUBJECT_DISPLAY.get(c, c) for c in subj_cols}
            melted = df[subj_cols].rename(columns=subj_display_cols).melt(var_name="Subject", value_name="Score")
            fig = px.box(melted, x="Subject", y="Score", color="Subject",
                         color_discrete_sequence=ACCENT_COLORS,
                         title="Score Distribution by Subject", template=PLOTLY_TEMPLATE)
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    # Department analysis
    if "Department" in df.columns and "Final_Score" in df.columns:
        st.markdown('<div class="section-header">Department-Wise Performance</div>', unsafe_allow_html=True)
        dept_stats = df.groupby("Department").agg(
            Avg_Score=("Final_Score","mean"),
            Avg_Attendance=("Attendance_Percentage","mean") if "Attendance_Percentage" in df.columns else ("Final_Score","mean"),
            Count=("Final_Score","count")
        ).reset_index()

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(dept_stats.sort_values("Avg_Score"), x="Avg_Score", y="Department",
                         orientation="h", color="Avg_Score",
                         color_continuous_scale="Viridis",
                         title="Average Score by Department", template=PLOTLY_TEMPLATE,
                         text=dept_stats.sort_values("Avg_Score")["Avg_Score"].round(1))
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.scatter(dept_stats, x="Avg_Attendance", y="Avg_Score",
                             size="Count", color="Department",
                             color_discrete_sequence=ACCENT_COLORS,
                             title="Attendance vs Score by Department", template=PLOTLY_TEMPLATE,
                             text="Department")
            fig.update_traces(textposition="top center")
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown('<div class="section-header">Feature Correlation Analysis</div>', unsafe_allow_html=True)
    num_df = df.select_dtypes(include=np.number)
    keep_cols = [c for c in ["Attendance_Percentage","Study_Hours_Per_Day","Assignment_Completion_Rate",
                              "Participation_Level","Previous_GPA","Project_Score","Final_Score"] + subj_cols if c in num_df.columns]
    if len(keep_cols) >= 4:
        corr = num_df[keep_cols].corr()
        short_names = [SUBJECT_DISPLAY.get(c, c.replace("_Score","").replace("_"," ")) for c in keep_cols]
        fig = px.imshow(corr.values, x=short_names, y=short_names,
                        color_continuous_scale="RdYlGn", text_auto=".2f",
                        title="Feature Correlation Heatmap", template=PLOTLY_TEMPLATE)
        fig.update_layout(height=450, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    # Assignment completion
    if "Assignment_Completion_Rate" in df.columns and "Final_Score" in df.columns:
        st.markdown('<div class="section-header">Learning Behavior Assessment</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(df, x="Assignment_Completion_Rate", y="Final_Score",
                             color="Grade" if "Grade" in df.columns else None,
                             color_discrete_map=GRADE_COLORS,
                             title="Assignment Completion vs Final Score",
                             template=PLOTLY_TEMPLATE, opacity=0.7)
            x_vals = df["Assignment_Completion_Rate"].dropna().values
            y_vals = df["Final_Score"].dropna().values
            if len(x_vals) > 1:
                m, b = np.polyfit(x_vals, y_vals, 1)
                x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
                fig.add_trace(go.Scatter(x=x_line, y=m*x_line+b, mode="lines",
                                         line=dict(color="#f59e0b", width=2, dash="dash"),
                                         name="Trend", showlegend=False))
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            if "Participation_Level" in df.columns:
                fig = px.histogram(df, x="Participation_Level", color="Risk_Level" if "Risk_Level" in df.columns else None,
                                   color_discrete_map=RISK_COLORS, nbins=10, barmode="stack",
                                   title="Participation Level Distribution", template=PLOTLY_TEMPLATE)
                fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)

    # Raw data preview
    st.markdown('<div class="section-header">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20).style.background_gradient(subset=["Final_Score"] if "Final_Score" in df.columns else [],
                                                         cmap="RdYlGn"), use_container_width=True, height=350)




# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: STUDENT SEGMENTATION (K-MEANS)
# ═══════════════════════════════════════════════════════════════════════════
def render_clustering(df):
    st.markdown('<div class="hero-card"><div class="hero-title">Student Segmentation</div><div class="hero-subtitle">K-Means Clustering · Academic Performance Patterns · Segment Profiling</div></div>', unsafe_allow_html=True)

    if st.session_state.df_clustered is None:
        st.warning("⚠️ Please load data and train models first.")
        return

    df_c = st.session_state.df_clustered

    # Cluster summary
    st.markdown('<div class="section-header">Cluster Overview</div>', unsafe_allow_html=True)
    cluster_summary = df_c.groupby("Cluster_Label").agg(
        Count=("Final_Score","count"),
        Avg_Score=("Final_Score","mean"),
        Avg_Attendance=("Attendance_Percentage","mean"),
        Avg_Study=("Study_Hours_Per_Day","mean"),
        Avg_Assignment=("Assignment_Completion_Rate","mean"),
    ).reset_index().sort_values("Avg_Score", ascending=False)

    cols = st.columns(len(cluster_summary))
    palette = ["#10b981","#38bdf8","#f59e0b","#ef4444"]
    for i, (col, (_, row)) in enumerate(zip(cols, cluster_summary.iterrows())):
        clr = palette[i % len(palette)]
        with col:
            st.markdown(f"""
            <div style="background:#1e2433;border:1px solid {clr}44;border-top:3px solid {clr};border-radius:12px;padding:18px;text-align:center;">
                <div style="font-size:1.4rem;font-weight:700;color:{clr};">{row['Count']}</div>
                <div style="font-size:0.7rem;color:#64748b;text-transform:uppercase;letter-spacing:0.06em;">Students</div>
                <div style="font-size:0.82rem;font-weight:600;color:#e2e8f0;margin:8px 0 4px;">{row['Cluster_Label']}</div>
                <div style="font-size:0.75rem;color:#94a3b8;">Avg Score: <b style="color:{clr}">{row['Avg_Score']:.1f}</b></div>
                <div style="font-size:0.75rem;color:#94a3b8;">Attendance: <b>{row['Avg_Attendance']:.1f}%</b></div>
                <div style="font-size:0.75rem;color:#94a3b8;">Study: <b>{row['Avg_Study']:.1f}h/day</b></div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Cluster Visualizations</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        fig = px.scatter(df_c, x="Attendance_Percentage", y="Final_Score",
                         color="Cluster_Label",
                         color_discrete_sequence=ACCENT_COLORS,
                         title="Clusters: Attendance vs Score",
                         template=PLOTLY_TEMPLATE, opacity=0.75,
                         hover_data=["Name","Department","Grade"] if all(c in df_c.columns for c in ["Name","Department","Grade"]) else None)
        fig.update_layout(height=380, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.scatter(df_c, x="Study_Hours_Per_Day", y="Assignment_Completion_Rate",
                         color="Cluster_Label",
                         color_discrete_sequence=ACCENT_COLORS,
                         size="Final_Score" if "Final_Score" in df_c.columns else None,
                         title="Clusters: Study Hours vs Assignment Rate",
                         template=PLOTLY_TEMPLATE, opacity=0.75)
        fig.update_layout(height=380, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        # Radar chart per cluster
        cluster_feats_display = {
            "Attendance_Percentage": "Attendance",
            "Study_Hours_Per_Day": "Study Hrs",
            "Assignment_Completion_Rate": "Assignment",
            "Participation_Level": "Participation",
            "Final_Score": "Final Score",
            "Project_Score": "Project",
        }
        radar_cols = [c for c in cluster_feats_display if c in df_c.columns]
        cluster_radar = df_c.groupby("Cluster_Label")[radar_cols].mean()

        # Normalize 0-10 for radar
        norm = cluster_radar.copy()
        for col in radar_cols:
            mn, mx = df_c[col].min(), df_c[col].max()
            norm[col] = (cluster_radar[col] - mn) / (mx - mn + 1e-9) * 10

        fig = go.Figure()
        cats = [cluster_feats_display[c] for c in radar_cols]
        for i, (lbl, row) in enumerate(norm.iterrows()):
            vals = list(row.values) + [row.values[0]]
            fig.add_trace(go.Scatterpolar(r=vals, theta=cats + [cats[0]],
                                          fill="toself", name=lbl,
                                          line_color=ACCENT_COLORS[i % len(ACCENT_COLORS)],
                                          opacity=0.7))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,10])),
                          title="Cluster Profiles (Normalized)", template=PLOTLY_TEMPLATE,
                          height=400, margin=dict(t=50,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Elbow curve
        ks, inertias = get_elbow_inertia(df)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ks, y=inertias, mode="lines+markers",
                                 line=dict(color="#6366f1", width=2),
                                 marker=dict(size=8, color="#818cf8")))
        fig.update_layout(title="Elbow Curve (Optimal K Selection)",
                          xaxis_title="Number of Clusters (K)",
                          yaxis_title="Inertia",
                          template=PLOTLY_TEMPLATE, height=400,
                          margin=dict(t=50,b=30,l=40,r=20))
        st.plotly_chart(fig, use_container_width=True)

    # Distribution of grades in each cluster
    if "Grade" in df_c.columns:
        st.markdown('<div class="section-header">Grade Distribution Per Segment</div>', unsafe_allow_html=True)
        grade_cluster = df_c.groupby(["Cluster_Label","Grade"]).size().reset_index(name="Count")
        fig = px.bar(grade_cluster, x="Cluster_Label", y="Count", color="Grade",
                     color_discrete_map=GRADE_COLORS,
                     title="Grade Distribution Across Student Segments",
                     template=PLOTLY_TEMPLATE, barmode="group")
        fig.update_layout(height=360, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    # Cluster member table
    st.markdown('<div class="section-header">Segment Explorer</div>', unsafe_allow_html=True)
    selected_cluster = st.selectbox("Select Segment to Explore",
                                    df_c["Cluster_Label"].unique().tolist())
    seg_df = df_c[df_c["Cluster_Label"] == selected_cluster]
    show_cols = [c for c in ["Name","Student_ID","Department","Semester","Final_Score","Grade","Attendance_Percentage","Study_Hours_Per_Day","Risk_Level"] if c in seg_df.columns]
    st.dataframe(seg_df[show_cols].sort_values("Final_Score", ascending=False).reset_index(drop=True),
                 use_container_width=True, height=320)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3: ML PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
def render_prediction(df):
    st.markdown('<div class="hero-card"><div class="hero-title">Score Prediction Engine</div><div class="hero-subtitle">Random Forest · Gradient Boosting · XGBoost · Feature Importance</div></div>', unsafe_allow_html=True)

    if not st.session_state.model_trained:
        st.warning("⚠️ Please load data and train models first.")
        return

    reg_metrics = st.session_state.reg_metrics
    fi = st.session_state.feature_importance
    clf_acc = st.session_state.clf_acc

    # Model metrics
    st.markdown('<div class="section-header">Model Performance Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    metric_data = [
        ("Model", reg_metrics["Model"], "Algorithm"),
        ("R² Score", f"{reg_metrics['R2_Score']:.3f}", "Explained Variance"),
        ("RMSE", f"{reg_metrics['RMSE']:.2f}", "Root Mean Sq Error"),
        ("MAE", f"{reg_metrics['MAE']:.2f}", "Mean Abs Error"),
        ("Grade Acc.", f"{clf_acc*100:.1f}%" if clf_acc else "N/A", "Classifier Accuracy"),
    ]
    for col, (icon_val, val, lbl) in zip([c1,c2,c3,c4,c5], metric_data):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-value" style="font-size:1.3rem">{val}</div><div class="metric-label">{lbl}</div></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        # Feature importance
        if fi is not None:
            fi_display = fi.copy()
            fi_display["Feature_Name"] = fi_display["Feature"].map(
                lambda x: SUBJECT_DISPLAY.get(x, x.replace("_Score","").replace("_"," ")))
            fig = px.bar(fi_display.head(10), x="Importance", y="Feature_Name",
                         orientation="h", color="Importance",
                         color_continuous_scale="Viridis",
                         title="Top Feature Importances", template=PLOTLY_TEMPLATE)
            fig.update_layout(height=380, margin=dict(t=40,b=20,l=20,r=20), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Actual vs Predicted scatter (approx using full data)
        reg_model = st.session_state.reg_model
        reg_scaler = st.session_state.reg_scaler
        avail_feats = reg_metrics["Features"]
        df_proc = preprocess_data(df)
        X_all = df_proc[[c for c in avail_feats if c in df_proc.columns]].fillna(0)
        X_s = reg_scaler.transform(X_all)
        preds_all = reg_model.predict(X_s)
        actuals = df["Final_Score"].values[:len(preds_all)]

        fig = px.scatter(x=actuals, y=preds_all,
                         labels={"x":"Actual Score","y":"Predicted Score"},
                         title="Actual vs Predicted Scores",
                         template=PLOTLY_TEMPLATE, opacity=0.6,
                         color_discrete_sequence=["#6366f1"])
        fig.add_shape(type="line", x0=min(actuals), y0=min(actuals),
                      x1=max(actuals), y1=max(actuals),
                      line=dict(color="#f59e0b", dash="dash", width=2))
        fig.update_layout(height=380, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    # Residuals distribution
    residuals = actuals - preds_all
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(x=residuals, nbins=30, color_discrete_sequence=["#38bdf8"],
                           title="Prediction Residuals Distribution", template=PLOTLY_TEMPLATE)
        fig.add_vline(x=0, line_dash="dash", line_color="#f59e0b")
        fig.update_layout(height=300, margin=dict(t=40,b=20,l=20,r=20),
                          xaxis_title="Residual (Actual - Predicted)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.scatter(x=preds_all, y=residuals,
                         labels={"x":"Predicted Score","y":"Residual"},
                         title="Residuals vs Predicted", template=PLOTLY_TEMPLATE,
                         opacity=0.6, color_discrete_sequence=["#34d399"])
        fig.add_hline(y=0, line_dash="dash", line_color="#f59e0b")
        fig.update_layout(height=300, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    # ── Live Prediction Form ──────────────────────────────────────────────
    st.markdown('<div class="section-header">🔮 Live Score Prediction</div>', unsafe_allow_html=True)
    st.markdown("Enter student details below to predict final score in real time.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            att = st.slider("Attendance (%)", 30.0, 100.0, 80.0, 0.5)
            study = st.slider("Study Hours/Day", 0.5, 12.0, 4.0, 0.5)
            assignment = st.slider("Assignment Completion (%)", 20.0, 100.0, 80.0, 1.0)
            participation = st.slider("Participation Level (1-10)", 1.0, 10.0, 6.0, 0.5)
        with c2:
            prev_gpa = st.slider("Previous GPA (0-10)", 3.0, 10.0, 7.0, 0.1)
            project = st.slider("Project Score (0-100)", 20.0, 100.0, 70.0, 1.0)
            math_sc = st.slider("Mathematics Score", 20.0, 100.0, 70.0, 1.0)
            phy_sc = st.slider("Physics Score", 20.0, 100.0, 70.0, 1.0)
        with c3:
            chem_sc = st.slider("Chemistry Score", 20.0, 100.0, 70.0, 1.0)
            prog_sc = st.slider("Programming Score", 20.0, 100.0, 70.0, 1.0)
            eng_sc = st.slider("English Score", 20.0, 100.0, 70.0, 1.0)
            stat_sc = st.slider("Statistics Score", 20.0, 100.0, 70.0, 1.0)

        submitted = st.form_submit_button("🎯 Predict Score", type="primary", use_container_width=True)

    if submitted:
        feat_vals = [att, study, assignment, participation, prev_gpa, project,
                     math_sc, phy_sc, chem_sc, prog_sc, eng_sc, stat_sc]
        feat_names = ["Attendance_Percentage","Study_Hours_Per_Day","Assignment_Completion_Rate",
                      "Participation_Level","Previous_GPA","Project_Score",
                      "Mathematics_Score","Physics_Score","Chemistry_Score",
                      "Programming_Score","English_Score","Statistics_Score"]
        avail = reg_metrics["Features"]
        fv = [v for v, n in zip(feat_vals, feat_names) if n in avail]
        fn = [n for n in feat_names if n in avail]
        pred = predict_for_student(st.session_state.reg_model, st.session_state.reg_scaler, fv, fn)

        # Grade estimate
        if pred >= 90: pred_grade = "A+"
        elif pred >= 80: pred_grade = "A"
        elif pred >= 70: pred_grade = "B"
        elif pred >= 60: pred_grade = "C"
        elif pred >= 50: pred_grade = "D"
        else: pred_grade = "F"

        clr = score_color(pred)
        c1, c2, c3 = st.columns([1,1,2])
        with c1:
            st.markdown(f"""
            <div style="background:#1e2433;border:2px solid {clr};border-radius:16px;padding:28px;text-align:center;">
                <div style="color:#94a3b8;font-size:0.8rem;text-transform:uppercase;letter-spacing:0.08em;">Predicted Score</div>
                <div style="font-size:3.5rem;font-weight:700;color:{clr};line-height:1.1;">{pred}</div>
                <div style="color:#64748b;font-size:0.8rem;">out of 100</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div style="background:#1e2433;border:2px solid #818cf8;border-radius:16px;padding:28px;text-align:center;">
                <div style="color:#94a3b8;font-size:0.8rem;text-transform:uppercase;letter-spacing:0.08em;">Predicted Grade</div>
                <div style="font-size:3.5rem;font-weight:700;color:#818cf8;line-height:1.1;">{pred_grade}</div>
                <div style="color:#64748b;font-size:0.8rem;">Letter Grade</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred,
                delta={"reference": 60, "increasing": {"color":"#34d399"}, "decreasing":{"color":"#ef4444"}},
                gauge={
                    "axis": {"range":[0,100], "tickcolor":"#64748b"},
                    "bar": {"color": clr},
                    "bgcolor": "#1e2433",
                    "steps": [
                        {"range":[0,50],"color":"#1a0707"},
                        {"range":[50,70],"color":"#1c1206"},
                        {"range":[70,90],"color":"#052014"},
                        {"range":[90,100],"color":"#052e16"},
                    ],
                    "threshold": {"line":{"color":"#f59e0b","width":3},"thickness":0.75,"value":60}
                },
                title={"text":"Performance Score","font":{"color":"#94a3b8"}}
            ))
            fig.update_layout(height=220, template=PLOTLY_TEMPLATE,
                              margin=dict(t=20,b=10,l=20,r=20),
                              paper_bgcolor="#0f1117", font={"color":"#e2e8f0"})
            st.plotly_chart(fig, use_container_width=True)



# ═══════════════════════════════════════════════════════════════════════════
# TAB 4: STUDENT PROFILE & STUDY PLANNER
# ═══════════════════════════════════════════════════════════════════════════
def render_study_planner(df):
    st.markdown('<div class="hero-card"><div class="hero-title">AI-Powered Study Planner</div><div class="hero-subtitle">Personalized Schedules · Weak Topic Identification · Exam Strategies · Resource Recommendations</div></div>', unsafe_allow_html=True)

    # Student selector
    st.markdown('<div class="section-header">Select Student Profile</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2,1])
    with c1:
        if "Name" in df.columns:
            student_names = df["Name"].tolist()
            selected_name = st.selectbox("Select Student", student_names)
            student_row = df[df["Name"] == selected_name].iloc[0]
        else:
            idx = st.number_input("Student Row Index", 0, len(df)-1, 0)
            student_row = df.iloc[idx]
    with c2:
        exam_days = st.slider("Days Until Exam", 1, 120, 30)

    student_data = student_row.to_dict()
    plan = generate_study_plan(student_data, exam_days)
    analysis = plan["analysis"]

    # ── Student Profile Card ──────────────────────────────────────────────
    name = student_row.get("Name", "Student")
    dept = student_row.get("Department", "N/A")
    sem = student_row.get("Semester", "N/A")
    risk = student_row.get("Risk_Level", "Low")
    grade = student_row.get("Grade", "N/A")

    risk_color = {"High":"#ef4444","Medium":"#f59e0b","Low":"#34d399"}.get(risk, "#94a3b8")
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1a1f35,#0f1429);border:1px solid rgba(99,102,241,0.3);border-radius:14px;padding:20px 28px;margin:12px 0;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <div style="font-size:1.5rem;font-weight:700;color:#e2e8f0;">{name}</div>
                <div style="color:#64748b;font-size:0.85rem;">📚 {dept} · Semester {sem}</div>
            </div>
            <div style="display:flex;gap:20px;flex-wrap:wrap;">
                <div style="text-align:center;"><div style="font-size:1.8rem;font-weight:700;color:{score_color(analysis['avg_score'])};">{analysis['avg_score']}</div><div style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Avg Score</div></div>
                <div style="text-align:center;"><div style="font-size:1.8rem;font-weight:700;color:#818cf8;">{grade}</div><div style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Grade</div></div>
                <div style="text-align:center;"><div style="font-size:1.8rem;font-weight:700;color:{risk_color};">{risk}</div><div style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Risk</div></div>
                <div style="text-align:center;"><div style="font-size:1.8rem;font-weight:700;color:#38bdf8;">{analysis['attendance']:.0f}%</div><div style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Attendance</div></div>
                <div style="text-align:center;"><div style="font-size:1.8rem;font-weight:700;color:#34d399;">{analysis['study_hours']:.1f}h</div><div style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Study/Day</div></div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Risk Alerts ──────────────────────────────────────────────────────
    if analysis["risks"]:
        st.markdown('<div class="section-header">⚠️ Performance Risk Alerts</div>', unsafe_allow_html=True)
        for r in analysis["risks"]:
            box_cls = "danger-box" if r["level"] == "CRITICAL" else "warning-box"
            icon = "🚨" if r["level"] == "CRITICAL" else "⚠️"
            st.markdown(f'<div class="{box_cls}">{icon} <b>[{r["level"]}]</b> {r["message"]}</div>', unsafe_allow_html=True)

    if analysis["strengths"]:
        st.markdown('<div class="section-header">✅ Strengths & Positives</div>', unsafe_allow_html=True)
        for s in analysis["strengths"]:
            st.markdown(f'<div class="success-box">✅ {s}</div>', unsafe_allow_html=True)

    # ── Subject Performance Radar ─────────────────────────────────────────
    st.markdown('<div class="section-header">Subject Performance Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        subj_scores = analysis["subject_scores"]
        if subj_scores:
            cats = list(subj_scores.keys())
            vals = list(subj_scores.values())
            fig = go.Figure(go.Scatterpolar(
                r=vals + [vals[0]], theta=cats + [cats[0]],
                fill="toself", line_color="#6366f1",
                fillcolor="rgba(99,102,241,0.2)"
            ))
            fig.add_trace(go.Scatterpolar(
                r=[75]*len(cats)+[75], theta=cats+[cats[0]],
                mode="lines", line=dict(color="#f59e0b", dash="dash", width=1.5),
                name="Target (75)"
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0,100])),
                title="Subject Performance Radar", template=PLOTLY_TEMPLATE,
                height=380, margin=dict(t=50,b=20,l=20,r=20), showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if subj_scores:
            subj_df = pd.DataFrame(list(subj_scores.items()), columns=["Subject","Score"])
            subj_df["Color"] = subj_df["Score"].apply(score_color)
            subj_df["Status"] = subj_df["Score"].apply(
                lambda s: "Critical" if s<50 else ("Needs Work" if s<65 else ("Good" if s<80 else "Excellent")))
            fig = px.bar(subj_df.sort_values("Score"), x="Score", y="Subject",
                         orientation="h", color="Score",
                         color_continuous_scale=["#ef4444","#f59e0b","#38bdf8","#34d399"],
                         title="Score by Subject", template=PLOTLY_TEMPLATE,
                         text="Score", range_color=[20,100])
            fig.add_vline(x=60, line_dash="dash", line_color="#ef4444",
                          annotation_text="Pass Mark", annotation_position="top right")
            fig.add_vline(x=75, line_dash="dash", line_color="#f59e0b",
                          annotation_text="Target", annotation_position="top right")
            fig.update_layout(height=380, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    # ── Daily Study Allocation ─────────────────────────────────────────────
    st.markdown('<div class="section-header">📅 Recommended Daily Study Schedule</div>', unsafe_allow_html=True)
    daily = plan["daily_schedule"]
    total_hrs = plan["total_daily_hours"]

    alloc_df = pd.DataFrame(list(daily.items()), columns=["Subject","Hours"])
    c1, c2 = st.columns([1,1])
    with c1:
        fig = px.pie(alloc_df, values="Hours", names="Subject",
                     color_discrete_sequence=ACCENT_COLORS,
                     title=f"Daily Time Allocation ({total_hrs:.1f} hrs/day)",
                     template=PLOTLY_TEMPLATE, hole=0.4)
        fig.update_layout(height=340, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(f"**📊 Recommended: {total_hrs:.1f} hours/day** (currently {analysis['study_hours']:.1f} hrs/day)")
        for subj, hrs in sorted(daily.items(), key=lambda x: -x[1]):
            score = subj_scores.get(subj, 70)
            clr = score_color(score)
            bar_pct = int(hrs/total_hrs*100)
            st.markdown(f"""
            <div style="margin:6px 0;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                    <span style="color:#e2e8f0;font-size:0.85rem;font-weight:500;">{subj}</span>
                    <span style="color:{clr};font-size:0.82rem;font-weight:600;">{hrs}h · Score: {score:.0f}</span>
                </div>
                <div style="background:#1e2433;border-radius:4px;height:8px;">
                    <div style="background:{clr};width:{bar_pct}%;height:100%;border-radius:4px;"></div>
                </div>
            </div>""", unsafe_allow_html=True)

    # ── Weekly Plan ───────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📆 Personalized Weekly Study Plan</div>', unsafe_allow_html=True)
    weekly = plan["weekly_plan"]
    cols = st.columns(4)
    day_list = list(weekly.items())
    for i, (day, info) in enumerate(day_list):
        with cols[i % 4]:
            acts = "\n".join([f"• {a}" for a in info["activities"]])
            st.markdown(f"""
            <div class="plan-card">
                <div class="plan-day">{day}</div>
                <div class="plan-focus">Focus: {info['focus']}</div>
                <div style="margin-top:10px;font-size:0.78rem;color:#94a3b8;line-height:1.7;">{acts}</div>
            </div>""", unsafe_allow_html=True)

    # ── Subject Recommendations ───────────────────────────────────────────
    st.markdown('<div class="section-header">📘 Subject-Wise Improvement Recommendations</div>', unsafe_allow_html=True)
    subject_recs = plan["subject_recommendations"]
    for subj, rec in subject_recs.items():
        with st.expander(f"{rec['priority']} — {subj} (Score: {rec['score']:.0f} | {rec['daily_hours']}h/day)", expanded=(rec['score'] < 65)):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**🎯 Strategy**")
                st.markdown(f'<div class="insight-box">{rec["strategy"]}</div>', unsafe_allow_html=True)
                st.markdown("**🔑 Key Topics to Cover**")
                for t in rec["key_topics"]:
                    st.markdown(f"- {t}")
            with c2:
                st.markdown("**🌐 Free Resources**")
                for r in rec["resources"]:
                    st.markdown(f"- 🔗 {r}")
            with c3:
                st.markdown("**💡 Study Tips**")
                for tip in rec["study_tips"]:
                    st.markdown(f'<div class="insight-box" style="margin:4px 0;padding:8px 12px;">💡 {tip}</div>', unsafe_allow_html=True)

    # ── Exam Strategy ─────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🎓 Exam Preparation Strategy</div>', unsafe_allow_html=True)
    exam_strat = plan["exam_strategy"]
    c1, c2 = st.columns([1,2])
    with c1:
        days_color = "#ef4444" if exam_days <= 7 else ("#f59e0b" if exam_days <= 14 else "#38bdf8")
        st.markdown(f"""
        <div style="background:#1e2433;border:2px solid {days_color};border-radius:12px;padding:24px;text-align:center;">
            <div style="font-size:3rem;font-weight:700;color:{days_color};">{exam_days}</div>
            <div style="color:#64748b;font-size:0.8rem;text-transform:uppercase;letter-spacing:0.06em;">Days Until Exam</div>
            <div style="color:#e2e8f0;font-size:1rem;font-weight:600;margin-top:10px;">{exam_strat['phase']}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"**Phase: {exam_strat['phase']}**")
        for point in exam_strat["plan"]:
            st.markdown(f'<div class="insight-box" style="margin:4px 0;">📌 {point}</div>', unsafe_allow_html=True)

    # ── Improvement Tips ──────────────────────────────────────────────────
    st.markdown('<div class="section-header">🚀 Performance Improvement Tips</div>', unsafe_allow_html=True)
    for tip in plan["improvement_tips"]:
        st.markdown(f'<div class="insight-box">{tip}</div>', unsafe_allow_html=True)

    # ── Predicted score if model available ───────────────────────────────
    if st.session_state.model_trained and st.session_state.reg_model:
        st.markdown('<div class="section-header">🔮 Score Prediction for This Student</div>', unsafe_allow_html=True)
        reg_metrics = st.session_state.reg_metrics
        avail = reg_metrics["Features"]
        feat_vals = [student_data.get(f, 0) for f in avail]
        pred = predict_for_student(st.session_state.reg_model, st.session_state.reg_scaler, feat_vals, avail)
        actual = student_data.get("Final_Score", None)
        clr = score_color(pred)
        c1, c2 = st.columns([1,3])
        with c1:
            st.markdown(f"""
            <div style="background:#1e2433;border:2px solid {clr};border-radius:14px;padding:24px;text-align:center;">
                <div style="color:#94a3b8;font-size:0.75rem;text-transform:uppercase;">ML Predicted Score</div>
                <div style="font-size:3rem;font-weight:700;color:{clr};">{pred}</div>
                {f'<div style="color:#64748b;font-size:0.8rem;">Actual: {actual:.1f}</div>' if actual else ''}
            </div>""", unsafe_allow_html=True)
        with c2:
            if pred < 50:
                st.markdown('<div class="danger-box">🚨 <b>High Failure Risk.</b> Immediate intervention required. Follow the critical study plan above and seek teacher guidance without delay.</div>', unsafe_allow_html=True)
            elif pred < 65:
                st.markdown('<div class="warning-box">⚠️ <b>Below Target Performance.</b> Consistent effort over the next weeks using the recommended plan can significantly improve this score.</div>', unsafe_allow_html=True)
            elif pred < 80:
                st.markdown('<div class="insight-box">📈 <b>On Track.</b> With the personalized study schedule above, achieving a higher grade is well within reach.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">🏆 <b>Excellent Performance.</b> Keep up this level of commitment. Focus on maintaining scores and stretching for top marks.</div>', unsafe_allow_html=True)



# ═══════════════════════════════════════════════════════════════════════════
# TAB 5: AT-RISK STUDENT DETECTION
# ═══════════════════════════════════════════════════════════════════════════
def render_at_risk(df):
    st.markdown('<div class="hero-card"><div class="hero-title">At-Risk Student Detection</div><div class="hero-subtitle">Early Warning System · Performance Monitoring · Intervention Prioritization</div></div>', unsafe_allow_html=True)

    if "Risk_Level" not in df.columns:
        st.warning("Risk level data not available in the dataset.")
        return

    risk_df = df[df["Risk_Level"] == "High"].copy()
    med_df = df[df["Risk_Level"] == "Medium"].copy()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#ef4444;">{len(risk_df)}</div><div class="metric-label">High Risk Students</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#f59e0b;">{len(med_df)}</div><div class="metric-label">Medium Risk Students</div></div>', unsafe_allow_html=True)
    with c3:
        low_count = (df["Risk_Level"] == "Low").sum()
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#34d399;">{low_count}</div><div class="metric-label">Low Risk Students</div></div>', unsafe_allow_html=True)
    with c4:
        risk_pct = (len(risk_df) / len(df) * 100)
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#ef4444;">{risk_pct:.1f}%</div><div class="metric-label">High Risk Rate</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">High-Risk Student List (Immediate Attention Required)</div>', unsafe_allow_html=True)
    if len(risk_df) > 0:
        show_cols = [c for c in ["Name","Student_ID","Department","Semester","Final_Score","Grade",
                                  "Attendance_Percentage","Study_Hours_Per_Day","Assignment_Completion_Rate"] if c in risk_df.columns]
        st.dataframe(risk_df[show_cols].sort_values("Final_Score").reset_index(drop=True),
                     use_container_width=True, height=320)
    else:
        st.markdown('<div class="success-box">✅ No high-risk students detected.</div>', unsafe_allow_html=True)

    # Risk factor breakdown
    st.markdown('<div class="section-header">Risk Factor Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        # Low attendance students
        if "Attendance_Percentage" in df.columns:
            att_bins = pd.cut(df["Attendance_Percentage"], bins=[0,50,60,75,85,100],
                              labels=["<50%","50-60%","60-75%","75-85%","85%+"])
            att_risk = df.groupby([att_bins, "Risk_Level"], observed=True).size().reset_index(name="Count")
            att_risk.columns = ["Attendance_Range","Risk_Level","Count"]
            fig = px.bar(att_risk, x="Attendance_Range", y="Count", color="Risk_Level",
                         color_discrete_map=RISK_COLORS,
                         title="Risk Distribution by Attendance Range",
                         template=PLOTLY_TEMPLATE, barmode="stack")
            fig.update_layout(height=330, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if "Department" in df.columns:
            dept_risk = df.groupby(["Department","Risk_Level"]).size().reset_index(name="Count")
            dept_risk_pct = dept_risk.copy()
            dept_totals = dept_risk.groupby("Department")["Count"].transform("sum")
            dept_risk_pct["Pct"] = dept_risk["Count"] / dept_totals * 100
            high_risk_dept = dept_risk_pct[dept_risk_pct["Risk_Level"]=="High"].sort_values("Pct", ascending=False)
            fig = px.bar(high_risk_dept, x="Pct", y="Department", orientation="h",
                         color="Pct", color_continuous_scale="Reds",
                         title="High-Risk % by Department", template=PLOTLY_TEMPLATE,
                         text=high_risk_dept["Pct"].round(1))
            fig.update_layout(height=330, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if "Study_Hours_Per_Day" in df.columns and "Risk_Level" in df.columns:
            fig = px.violin(df, y="Study_Hours_Per_Day", x="Risk_Level", color="Risk_Level",
                            color_discrete_map=RISK_COLORS,
                            title="Study Hours Distribution by Risk Level",
                            template=PLOTLY_TEMPLATE, box=True)
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if "Assignment_Completion_Rate" in df.columns:
            fig = px.violin(df, y="Assignment_Completion_Rate", x="Risk_Level", color="Risk_Level",
                            color_discrete_map=RISK_COLORS,
                            title="Assignment Completion by Risk Level",
                            template=PLOTLY_TEMPLATE, box=True)
            fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    # Intervention recommendations
    st.markdown('<div class="section-header">📋 Recommended Interventions</div>', unsafe_allow_html=True)
    interventions = [
        ("🚨 Immediate Counseling", "Schedule one-on-one meetings with high-risk students to understand barriers and create support plans."),
        ("📞 Parent/Guardian Communication", "Notify families of students with attendance below 60% or scores below 50."),
        ("📚 Remedial Classes", "Organize extra tutoring sessions for students failing 3+ subjects."),
        ("🧑‍🏫 Mentor Assignment", "Pair each at-risk student with a peer mentor or faculty advisor."),
        ("📋 Progress Monitoring", "Set weekly check-ins to track improvement and adjust study plans."),
        ("🏆 Incentive Programs", "Recognize improvement milestones to boost motivation in at-risk students."),
    ]
    c1, c2 = st.columns(2)
    for i, (title, desc) in enumerate(interventions):
        col = c1 if i % 2 == 0 else c2
        with col:
            st.markdown(f'<div class="insight-box"><b>{title}</b><br><span style="font-size:0.85rem;">{desc}</span></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6: PROGRESS REPORT
# ═══════════════════════════════════════════════════════════════════════════
def render_progress_report(df):
    st.markdown('<div class="hero-card"><div class="hero-title">Academic Progress Reports</div><div class="hero-subtitle">Performance Summaries · Semester Comparisons · Trend Analysis</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Department & Semester Performance Overview</div>', unsafe_allow_html=True)

    if "Semester" in df.columns and "Final_Score" in df.columns:
        c1, c2 = st.columns(2)
        with c1:
            sem_stats = df.groupby("Semester")["Final_Score"].agg(["mean","min","max","std"]).reset_index()
            sem_stats.columns = ["Semester","Mean","Min","Max","Std"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sem_stats["Semester"], y=sem_stats["Mean"],
                                     mode="lines+markers", name="Mean Score",
                                     line=dict(color="#6366f1", width=2),
                                     marker=dict(size=8)))
            fig.add_trace(go.Scatter(x=sem_stats["Semester"], y=sem_stats["Max"],
                                     mode="lines", name="Max Score",
                                     line=dict(color="#34d399", dash="dot")))
            fig.add_trace(go.Scatter(x=sem_stats["Semester"], y=sem_stats["Min"],
                                     mode="lines", name="Min Score",
                                     line=dict(color="#ef4444", dash="dot")))
            fig.update_layout(title="Score Trends by Semester", template=PLOTLY_TEMPLATE,
                              height=340, margin=dict(t=40,b=20,l=20,r=20),
                              xaxis_title="Semester", yaxis_title="Score")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            if "Department" in df.columns:
                dept_sem = df.groupby(["Department","Semester"])["Final_Score"].mean().reset_index()
                fig = px.line(dept_sem, x="Semester", y="Final_Score", color="Department",
                              color_discrete_sequence=ACCENT_COLORS,
                              title="Performance Trends by Department",
                              template=PLOTLY_TEMPLATE, markers=True)
                fig.update_layout(height=340, margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)

    # Top and bottom performers
    st.markdown('<div class="section-header">🏆 Top Performers vs Struggling Students</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    show_cols = [c for c in ["Name","Department","Semester","Final_Score","Grade","Attendance_Percentage"] if c in df.columns]

    with c1:
        st.markdown("**🏆 Top 10 Performers**")
        top10 = df.nlargest(10, "Final_Score")[show_cols].reset_index(drop=True)
        st.dataframe(top10, use_container_width=True, height=300)

    with c2:
        st.markdown("**⚠️ Bottom 10 — Need Support**")
        bot10 = df.nsmallest(10, "Final_Score")[show_cols].reset_index(drop=True)
        st.dataframe(bot10, use_container_width=True, height=300)

    # Comprehensive stats table
    st.markdown('<div class="section-header">📊 Comprehensive Statistical Summary</div>', unsafe_allow_html=True)
    num_df = df.select_dtypes(include=np.number)
    key_stats_cols = [c for c in ["Final_Score","Attendance_Percentage","Study_Hours_Per_Day",
                                   "Assignment_Completion_Rate","Project_Score","Previous_GPA"] if c in num_df.columns]
    if key_stats_cols:
        stats_df = num_df[key_stats_cols].describe().round(2)
        stats_df.index.name = "Statistic"
        st.dataframe(stats_df, use_container_width=True)

    # Download button
    st.markdown('<div class="section-header">📥 Export Data</div>', unsafe_allow_html=True)
    csv = df.to_csv(index=False)
    st.download_button("⬇️ Download Full Dataset as CSV", csv, "student_performance_data.csv",
                       "text/csv", use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════
def main():
    model_choice, n_clusters = render_sidebar()

    if st.session_state.df is None:
        st.markdown('<div class="hero-card"><div class="hero-title">🎓 EduPredict AI</div><div class="hero-subtitle">Student Performance Prediction & Guidance System · Academic Analytics · ML Score Prediction · AI Study Planner</div></div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        features = [
            ("📊", "Academic Analytics", "EDA, subject analysis, attendance impact, learning behavior assessment"),
            ("🤖", "ML Score Prediction", "Random Forest, Gradient Boosting & XGBoost models for performance forecasting"),
            ("📅", "AI Study Planner", "Personalized schedules, weak-topic detection, exam strategies, free resources"),
            ("🔍", "Student Segmentation", "K-Means clustering to identify performance groups and patterns"),
            ("⚠️", "At-Risk Detection", "Early warning system with intervention recommendations"),
            ("📈", "Progress Reports", "Semester trends, comparative analysis, top/bottom performer tracking"),
        ]
        for i, (icon, title, desc) in enumerate(features):
            col = [c1, c2, c3][i % 3]
            with col:
                st.markdown(f"""
                <div style="background:#1e2433;border:1px solid rgba(99,102,241,0.2);border-radius:12px;padding:22px;margin:8px 0;text-align:center;">
                    <div style="font-size:2rem;">{icon}</div>
                    <div style="font-weight:600;color:#e2e8f0;margin:8px 0 6px;">{title}</div>
                    <div style="font-size:0.8rem;color:#64748b;">{desc}</div>
                </div>""", unsafe_allow_html=True)
        st.info("👈 Click **Load Data & Train Models** in the sidebar to get started with the sample dataset or upload your own CSV.")
        return

    df = st.session_state.df

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Dashboard",
        "🔍 Segmentation",
        "🤖 ML Prediction",
        "📅 Study Planner",
        "⚠️ At-Risk",
        "📈 Reports",
    ])

    with tab1:
        render_dashboard(df)
    with tab2:
        render_clustering(df)
    with tab3:
        render_prediction(df)
    with tab4:
        render_study_planner(df)
    with tab5:
        render_at_risk(df)
    with tab6:
        render_progress_report(df)


if __name__ == "__main__":
    main()