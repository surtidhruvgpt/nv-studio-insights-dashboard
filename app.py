"""
Natural Velocity Studio Analytics Dashboard
Internal Analytics
Author: DHRUV | Senior Data Scientist Role

Dashboard for strategic program planning and optimization
Based on synthetic pre-launch session data
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="NV Studio Analytics",
    page_icon="NV",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# LUMIX-STYLE: DARK + ORANGE GLOW + GLASSMORPHISM (PROFESSIONAL / NO EMOJIS)
# ============================================================================

LUMIX_BG = "#0D0D0D"
LUMIX_CARD = "rgba(26,26,26,0.55)"
LUMIX_STROKE = "rgba(255,69,0,0.35)"
LUMIX_ORANGE = "#FF4500"
LUMIX_AMBER = "#FFB000"
LUMIX_TEXT = "#EDEDED"
LUMIX_MUTED = "rgba(237,237,237,0.70)"
LUMIX_GRID = "rgba(237,237,237,0.08)"

st.markdown(f"""
<style>
.stApp {{
    background:
      radial-gradient(1200px 600px at 20% 10%, rgba(255,69,0,0.14), transparent 55%),
      radial-gradient(1000px 500px at 85% 20%, rgba(255,176,0,0.10), transparent 55%),
      radial-gradient(800px 500px at 55% 95%, rgba(255,69,0,0.08), transparent 60%),
      {LUMIX_BG};
    color: {LUMIX_TEXT};
}}

#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header {{visibility: hidden;}}

h1, h2, h3, h4, h5, h6 {{
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
    letter-spacing: -0.02em;
}}
h1 {{
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}}
.subhead {{
    color: {LUMIX_MUTED};
    font-size: 1.05rem;
    margin-top: 0.1rem;
}}
.section-title {{
    margin-top: 1.6rem;
    margin-bottom: 0.6rem;
    font-size: 1.25rem;
    font-weight: 700;
}}
.hr {{
    height: 1px;
    background: rgba(255,255,255,0.08);
    margin: 1.2rem 0 1.0rem 0;
    border: 0;
}}

[data-testid="stSidebar"] {{
    background: rgba(18,18,18,0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-right: 1px solid rgba(255,255,255,0.08);
}}
[data-testid="stSidebar"] * {{
    color: {LUMIX_TEXT};
}}
.sidebar-badge {{
    padding: 14px 14px;
    border-radius: 14px;
    background: linear-gradient(180deg, rgba(255,69,0,0.10), rgba(255,69,0,0.02));
    border: 1px solid rgba(255,69,0,0.20);
    box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}}
.nav-pill {{
    padding: 10px 12px;
    border-radius: 12px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.06);
    margin-top: 10px;
}}
.nav-pill b {{
    color: {LUMIX_AMBER};
}}

.glow-stroke {{
    border-radius: 18px;
    padding: 14px 16px;
    background: rgba(255,255,255,0.03);
    border: 1px solid {LUMIX_STROKE};
    box-shadow:
        0 0 0 1px rgba(255,69,0,0.10) inset,
        0 12px 40px rgba(0,0,0,0.55);
}}
.glow-stroke:hover {{
    border: 1px solid rgba(255,69,0,0.55);
}}
.glass-card {{
    border-radius: 18px;
    padding: 16px 16px;
    background: {LUMIX_CARD};
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 18px 60px rgba(0,0,0,0.40);
}}
.card-topline {{
    height: 3px;
    width: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(255,69,0,0.95), rgba(255,176,0,0.65), transparent);
    margin-bottom: 10px;
}}
.kpi-wrap {{
    border-radius: 16px;
    padding: 10px 12px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
}}
.kpi-label {{
    color: {LUMIX_MUTED};
    font-size: 0.85rem;
}}
.kpi-value {{
    font-size: 1.75rem;
    font-weight: 800;
    background: linear-gradient(90deg, {LUMIX_AMBER}, {LUMIX_ORANGE});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}

[data-testid="stDataFrame"] {{
    background: rgba(255,255,255,0.02);
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.06);
    overflow: hidden;
}}

.stButton>button {{
    border-radius: 14px;
    border: 1px solid rgba(255,69,0,0.35);
    background: rgba(255,69,0,0.10);
    color: {LUMIX_TEXT};
    box-shadow: 0 10px 24px rgba(0,0,0,0.35);
}}
.stButton>button:hover {{
    border: 1px solid rgba(255,69,0,0.60);
    background: rgba(255,69,0,0.16);
}}

.block-container {{
    padding-top: 1.2rem;
    padding-bottom: 2.2rem;
}}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

@st.cache_data
def load_and_process_data(filepath):
    df = pd.read_csv('/Users/dhruvsurti/Desktop/nv-dashboard/nv_studio_synthetic_data.csv')

    df['completed_binary'] = (df['completed'] == 'Yes').astype(int)
    df['efficiency'] = df['engagement_score'] / df['session_duration_min']
    df['in_flow'] = ((df['engagement_score'] >= 4) & (df['help_requests'] <= 2)).astype(int)

    df['support_pressure'] = pd.cut(
        df['help_requests'],
        bins=[0, 2, 3, 10],
        labels=['Low', 'Medium', 'High'],
        include_lowest=True
    )

    difficulty_order = {'Beginner': 1, 'Intermediate': 2, 'Advanced': 3}
    df['difficulty_rank'] = df['difficulty'].map(difficulty_order)
    return df

# ============================================================================
# ANALYTICS FUNCTIONS
# ============================================================================

def calculate_kpis(df):
    return {
        'total_sessions': len(df),
        'completion_rate': df['completed_binary'].mean() * 100,
        'avg_engagement': df['engagement_score'].mean(),
        'flow_rate': df['in_flow'].mean() * 100,
        'avg_support': df['help_requests'].mean(),
        'high_support_pct': (df['help_requests'] >= 3).mean() * 100
    }

def calculate_activity_effectiveness(df):
    activity_metrics = df.groupby('activity_type').agg({
        'engagement_score': 'mean',
        'completed_binary': 'mean',
        'efficiency': 'mean',
        'in_flow': 'mean',
        'help_requests': 'mean'
    }).round(3)

    activity_metrics['eng_norm'] = (activity_metrics['engagement_score'] - 2) / 3
    activity_metrics['comp_norm'] = activity_metrics['completed_binary']
    activity_metrics['eff_norm'] = (activity_metrics['efficiency'] - activity_metrics['efficiency'].min()) / \
                                   (activity_metrics['efficiency'].max() - activity_metrics['efficiency'].min())
    activity_metrics['flow_norm'] = activity_metrics['in_flow']
    activity_metrics['support_norm'] = 1 - ((activity_metrics['help_requests'] - 1) / 4)

    activity_metrics['effectiveness_score'] = (
        activity_metrics['eng_norm'] * 0.25 +
        activity_metrics['comp_norm'] * 0.25 +
        activity_metrics['eff_norm'] * 0.20 +
        activity_metrics['flow_norm'] * 0.20 +
        activity_metrics['support_norm'] * 0.10
    ) * 100

    return activity_metrics.sort_values('effectiveness_score', ascending=False)

def mentor_load_analysis(df):
    support_by_activity = df.groupby('activity_type').agg({
        'help_requests': ['mean', 'std', 'max'],
        'session_id': 'count'
    }).round(2)

    support_by_activity.columns = ['avg_requests', 'std_requests', 'max_requests', 'session_count']
    support_by_activity['mentor_minutes_per_session'] = support_by_activity['avg_requests'] * 5
    support_by_activity['total_mentor_hours'] = (support_by_activity['mentor_minutes_per_session'] *
                                                 support_by_activity['session_count']) / 60
    return support_by_activity.sort_values('avg_requests', ascending=False)

# ============================================================================
# PLOTLY THEME HELPERS
# ============================================================================

def apply_lumix_layout(fig, title=None, height=None):
    fig.update_layout(
        title=title,
        height=height,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=LUMIX_TEXT, size=12, family="Inter, ui-sans-serif, system-ui"),
        margin=dict(l=40, r=40, t=60, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=LUMIX_GRID, zerolinecolor="rgba(255,255,255,0.10)"),
        yaxis=dict(gridcolor=LUMIX_GRID, zerolinecolor="rgba(255,255,255,0.10)")
    )
    return fig

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_difficulty_engagement_heatmap(df):
    heatmap_data = df.groupby(['difficulty', 'engagement_score']).size().reset_index(name='count')
    pivot_data = heatmap_data.pivot(index='difficulty', columns='engagement_score', values='count').fillna(0)
    pivot_data = pivot_data.reindex(['Beginner', 'Intermediate', 'Advanced'])

    fig = go.Figure(data=go.Heatmap(
        z=pivot_data.values,
        x=[f"Score {col}" for col in pivot_data.columns],
        y=pivot_data.index,
        colorscale=[
            [0.0, "rgba(255,255,255,0.06)"],
            [0.35, "rgba(255,176,0,0.35)"],
            [0.70, "rgba(255,69,0,0.55)"],
            [1.0, "rgba(255,69,0,0.95)"]
        ],
        text=pivot_data.values,
        texttemplate='%{text}',
        textfont={"size": 12},
        hovertemplate='Difficulty: %{y}<br>Engagement: %{x}<br>Sessions: %{z}<extra></extra>'
    ))

    apply_lumix_layout(fig, title="Engagement Distribution by Difficulty Level", height=360)
    fig.update_xaxes(title="Engagement Score")
    fig.update_yaxes(title="Difficulty Level")
    return fig

def create_flow_quadrant(df):
    activity_data = df.groupby('activity_type').agg({
        'engagement_score': 'mean',
        'help_requests': 'mean',
        'completed_binary': 'mean',
        'session_id': 'count'
    }).reset_index()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=activity_data['help_requests'],
        y=activity_data['engagement_score'],
        mode='markers+text',
        text=activity_data['activity_type'],
        textposition='top center',
        marker=dict(
            size=np.clip(activity_data['session_id'] * 0.55, 14, 48),
            color=activity_data['completed_binary'] * 100,
            colorscale="Turbo",
            showscale=True,
            colorbar=dict(title="Completion %", x=1.08),
            line=dict(width=2, color="rgba(255,176,0,0.9)")
        ),
        hovertemplate='<b>%{text}</b><br>Avg Support: %{x:.2f}<br>Avg Engagement: %{y:.2f}<extra></extra>'
    ))

    avg_support = activity_data['help_requests'].mean()
    avg_engagement = activity_data['engagement_score'].mean()

    fig.add_hline(y=avg_engagement, line_dash="dash", line_color="rgba(255,255,255,0.25)")
    fig.add_vline(x=avg_support, line_dash="dash", line_color="rgba(255,255,255,0.25)")

    apply_lumix_layout(fig, title="Activity Flow Zones: Engagement vs Support Needs", height=460)
    fig.update_xaxes(title="Average Help Requests")
    fig.update_yaxes(title="Average Engagement Score", range=[2.5, 5.2])
    fig.update_layout(showlegend=False, margin=dict(l=40, r=90, t=60, b=45))
    return fig

def create_effectiveness_ranking(effectiveness_df):
    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=effectiveness_df.index,
        x=effectiveness_df['effectiveness_score'],
        orientation='h',
        marker=dict(
            color=effectiveness_df['effectiveness_score'],
            colorscale=[
                [0.0, "rgba(255,255,255,0.10)"],
                [0.4, "rgba(255,176,0,0.45)"],
                [1.0, "rgba(255,69,0,0.95)"]
            ],
            line=dict(color="rgba(255,255,255,0.10)", width=1)
        ),
        text=effectiveness_df['effectiveness_score'].round(1),
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}<extra></extra>'
    ))

    apply_lumix_layout(fig, title="Activity Effectiveness Ranking (Composite Score)", height=360)
    fig.update_xaxes(title="Effectiveness Score (0-100)", range=[0, 105])
    fig.update_yaxes(title="")
    fig.update_layout(margin=dict(l=120, r=40, t=60, b=45))
    return fig

def create_completion_by_support(df):
    support_completion = df.groupby(['support_pressure', 'activity_type'])['completed_binary'].mean().reset_index()
    support_completion['completion_pct'] = support_completion['completed_binary'] * 100

    fig = px.bar(
        support_completion,
        x='activity_type',
        y='completion_pct',
        color='support_pressure',
        barmode='group',
        color_discrete_map={'Low': LUMIX_AMBER, 'Medium': LUMIX_ORANGE, 'High': "#FF2D2D"},
        labels={'completion_pct': 'Completion Rate (%)', 'activity_type': 'Activity'}
    )

    apply_lumix_layout(fig, title="Completion Rates by Support Pressure Level", height=420)
    fig.update_layout(legend=dict(title="Support Level"))
    return fig

def create_mentor_load_chart(mentor_df):
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=mentor_df.index,
        y=mentor_df['avg_requests'],
        name='Average Requests',
        marker_color="rgba(255,176,0,0.75)",
        error_y=dict(type='data', array=mentor_df['std_requests'], color="rgba(255,255,255,0.25)")
    ))

    fig.add_trace(go.Scatter(
        x=mentor_df.index,
        y=mentor_df['max_requests'],
        name='Maximum Requests',
        mode='markers',
        marker=dict(size=12, color=LUMIX_ORANGE, symbol='diamond', line=dict(width=2, color="rgba(0,0,0,0.4)"))
    ))

    apply_lumix_layout(fig, title="Mentor Support Load by Activity (with variability)", height=420)
    fig.update_xaxes(title="Activity Type")
    fig.update_yaxes(title="Help Requests per Session")
    return fig

# ============================================================================
# UI COMPONENTS
# ============================================================================

def hero_header():
    st.markdown("""
    <div class="glow-stroke">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:16px;">
            <div>
                <div style="font-size:0.85rem; color: rgba(237,237,237,0.65); letter-spacing:0.08em; text-transform:uppercase;">
                    Natural Velocity • Studio Intelligence
                </div>
                <h1 style="margin-top:6px;">Studio Analytics Dashboard</h1>
                <div class="subhead">Strategic program insights from synthetic pre-launch session data.</div>
            </div>
            <div style="text-align:right;">
                <div style="color: rgba(237,237,237,0.55); font-size:0.9rem;">Internal Analytics</div>
                <div style="font-weight:700; color: rgba(255,176,0,0.92);">Program Strategy</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

def kpi_row(kpis):
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_items = [
        ("Total Sessions", f"{kpis['total_sessions']}"),
        ("Completion Rate", f"{kpis['completion_rate']:.1f}%"),
        ("Average Engagement", f"{kpis['avg_engagement']:.2f}/5"),
        ("Flow Rate", f"{kpis['flow_rate']:.1f}%"),
        ("High Support", f"{kpis['high_support_pct']:.1f}%"),
    ]
    for col, (label, value) in zip([c1, c2, c3, c4, c5], kpi_items):
        with col:
            st.markdown(f"""
            <div class="kpi-wrap">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

def feature_cards():
    a, b, c = st.columns(3)
    cards = [
        ("Flow Zones", "Identify engagement sweet spots where learners are challenged but not overloaded."),
        ("Mentor Load", "Forecast support pressure and protect delivery capacity as programs scale."),
        ("Program Strategy", "Translate patterns into decisions: pathways, sequencing, and readiness gates.")
    ]
    for col, (title, desc) in zip([a, b, c], cards):
        with col:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-topline"></div>
                <div style="font-weight:800; font-size:1.05rem; margin-bottom:6px;">{title}</div>
                <div style="color:{LUMIX_MUTED}; line-height:1.55;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# MAIN DASHBOARD
# ============================================================================

def main():
    with st.sidebar:
        st.markdown(f"""
        <div class="sidebar-badge">
            <div style="font-size:0.85rem; color:{LUMIX_MUTED}; letter-spacing:0.08em; text-transform:uppercase;">
                Navigation
            </div>
            <div style="font-size:1.05rem; font-weight:800; margin-top:6px;">
                NV Studio Analytics
            </div>
            <div style="color:{LUMIX_MUTED}; margin-top:6px; font-size:0.9rem;">
                Select a view.
            </div>
        </div>
        """, unsafe_allow_html=True)

        view = st.radio(
            " ",
            ["Overview", "Flow Analysis", "Effectiveness", "Mentor Load", "Recommendations", "Risks"],
            label_visibility="collapsed"
        )

        st.markdown("""
        <div class="nav-pill">
            <div><b>Note:</b> Treat “Intermediate” as the default challenge zone while refining entry and advanced pathways.</div>
        </div>
        """, unsafe_allow_html=True)

    # Update the path to your CSV as needed
    df = load_and_process_data("/Users/dhruvsurti/Desktop/NV_Dashboard/nv_studio_synthetic_data.csv")
    kpis = calculate_kpis(df)

    hero_header()
    feature_cards()
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    if view == "Overview":
        st.markdown('<div class="section-title">Executive Overview</div>', unsafe_allow_html=True)
        kpi_row(kpis)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="glass-card">
            <div class="card-topline"></div>
            <div style="font-weight:800; font-size:1.1rem; margin-bottom:8px;">Executive Summary</div>
            <div style="color:{LUMIX_MUTED}; line-height:1.65;">
                The dataset indicates strong completion performance and a meaningful flow-state signal. The main
                strategic opportunity is alignment: Intermediate difficulty behaves like the “optimal challenge zone,”
                creative activities deliver higher engagement-per-minute with lower support pressure, and technical
                activities cluster around a support escalation threshold that can be addressed through sequencing and scaffolding design.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Key Visuals</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(create_difficulty_engagement_heatmap(df), use_container_width=True)
        with c2:
            st.plotly_chart(create_flow_quadrant(df), use_container_width=True)

    elif view == "Flow Analysis":
        st.markdown('<div class="section-title">Flow State Analysis</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(create_difficulty_engagement_heatmap(df), use_container_width=True)
        with c2:
            st.plotly_chart(create_flow_quadrant(df), use_container_width=True)

    elif view == "Effectiveness":
        st.markdown('<div class="section-title">Activity Effectiveness</div>', unsafe_allow_html=True)
        effectiveness_df = calculate_activity_effectiveness(df)

        c1, c2 = st.columns([2, 1])
        with c1:
            st.plotly_chart(create_effectiveness_ranking(effectiveness_df), use_container_width=True)
        with c2:
            st.markdown(
                '<div class="glass-card"><div class="card-topline"></div>'
                '<div style="font-weight:800; font-size:1.05rem; margin-bottom:10px;">Effectiveness Components</div>',
                unsafe_allow_html=True
            )
            display_metrics = effectiveness_df[['engagement_score', 'completed_binary', 'efficiency', 'in_flow']].copy()
            display_metrics.columns = ['Engagement', 'Completion', 'Efficiency', 'Flow Rate']
            st.dataframe(display_metrics.round(3), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    elif view == "Mentor Load":
        st.markdown('<div class="section-title">Mentor Load & Support Pressure</div>', unsafe_allow_html=True)
        mentor_df = mentor_load_analysis(df)

        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(create_mentor_load_chart(mentor_df), use_container_width=True)
        with c2:
            st.markdown(
                '<div class="glass-card"><div class="card-topline"></div>'
                '<div style="font-weight:800; font-size:1.05rem; margin-bottom:10px;">Projected Mentor Hours</div>',
                unsafe_allow_html=True
            )
            display_mentor = mentor_df[['avg_requests', 'session_count', 'total_mentor_hours']].copy()
            display_mentor.columns = ['Avg Requests', 'Sessions', 'Mentor Hours']
            st.dataframe(display_mentor.round(1), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.plotly_chart(create_completion_by_support(df), use_container_width=True)

    elif view == "Recommendations":
        st.markdown('<div class="section-title">Strategic Recommendations</div>', unsafe_allow_html=True)

        recommendations = [
            ("Restructure difficulty as flow pathways", "Replace tier labels with Exploration, Challenge, and Mastery based on engagement-support profiles."),
            ("Age-gate advanced access with readiness bridges", "Require sustained intermediate performance before advanced entry for younger cohorts."),
            ("Deploy a three-request early warning system", "Flag sessions hitting three requests early and trigger a defined intervention protocol."),
            ("Redesign beginner as rapid creation experiences", "Prioritize fast, meaningful outputs with agency to increase early flow and retention."),
            ("Sequence creative to technical", "Use high-efficiency creative activities as primers to reduce downstream support needs in technical work.")
        ]

        for t, c in recommendations:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-topline"></div>
                <div style="font-weight:800; font-size:1.05rem; margin-bottom:6px;">{t}</div>
                <div style="color:{LUMIX_MUTED}; line-height:1.65;">{c}</div>
            </div>
            """, unsafe_allow_html=True)

    elif view == "Risks":
        st.markdown('<div class="section-title">Scale Risks</div>', unsafe_allow_html=True)

        risks = [
            ("Mentor availability becomes a growth constraint", "Support spikes in technical activities can break unit economics without content redesign and sequencing changes."),
            ("Early experience quality determines retention", "Beginner disengagement can leak trials before learners reach the optimal challenge zone.")
        ]

        for t, c in risks:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-topline"></div>
                <div style="font-weight:800; font-size:1.05rem; margin-bottom:6px;">{t}</div>
                <div style="color:{LUMIX_MUTED}; line-height:1.65;">{c}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="text-align:center; color: rgba(237,237,237,0.55); padding: 1.4rem 0 0.2rem 0;">
        <div style="font-weight:800; color: rgba(255,176,0,0.90);">Natural Velocity Studio Analytics</div>
        <div style="margin-top:6px; font-size:0.9rem;">Internal Analytics Dashboard</div>
        <div style="margin-top:6px; font-size:0.85rem;">Synthetic pre-launch dataset • Streamlit + Plotly</div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
