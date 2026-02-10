import torch
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
from streamlit_option_menu import option_menu
from pathlib import Path

# Import custom modules
from models.stress_classifier import StressClassifier
from models.digital_twin_encoder import DigitalTwinEncoder
from models.trajectory_predictor import TrajectoryPredictor
from models.whatif_simulator import WhatIfSimulator
from utils.visualizations import *
from utils.alert_system import AlertSystem
from utils.data_processor import DataProcessor

# ─── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title="Cognitive Digital Twin — Mental Health AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Load CSS ───────────────────────────────────────────────
def load_css():
    css_file = Path("assets/custom.css")
    if css_file.exists():
        with open(css_file) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ─── Session State ──────────────────────────────────────────
def init_session_state():
    if "twin_encoder" not in st.session_state:
        st.session_state.twin_encoder = DigitalTwinEncoder()
        # Pre-populate twin memory with synthetic history
        for i in range(15):
            level = np.random.choice([0, 0, 1, 1, 2, 3])
            signal = {0: [1,0,0,0], 1: [0,1,0,0], 2: [0,0,1,0], 3: [0,0,0,1]}[level]
            st.session_state.twin_encoder.add_signal({
                "stress_intensity": int(level),
                "signal": signal,
                "confidence": round(0.7 + np.random.random() * 0.25, 2),
            })
    if "stress_classifier" not in st.session_state:
        st.session_state.stress_classifier = StressClassifier()
    if "trajectory_predictor" not in st.session_state:
        st.session_state.trajectory_predictor = TrajectoryPredictor()
    if "history" not in st.session_state:
        dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]
        st.session_state.history = pd.DataFrame({
            "date": dates,
            "mental_health_score": np.round(np.random.uniform(4.5, 8.5, 7), 2),
        })
    if "alert_settings" not in st.session_state:
        st.session_state.alert_settings = {
            "enabled": True,
            "email": "",
            "threshold": "Medium"
        }

init_session_state()

# ─── Header ─────────────────────────────────────────────────
def display_header():
    st.markdown("""
    <div style='text-align:center;padding:24px 0 10px'>
        <h1 style='font-size:2.8em;
            background:linear-gradient(135deg,#667eea 0%,#764ba2 50%,#f093fb 100%);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
            font-weight:900;margin-bottom:6px;animation:fadeInDown .8s ease-out'>
            🧠 Cognitive Digital Twin
        </h1>
        <p style='font-size:1.05em;color:#a7a9be;font-weight:400;
            animation:fadeInUp .8s ease-out .2s both;letter-spacing:.3px'>
            AI-Powered Mental Health Prediction · Simulation · Alert System
        </p>
    </div>
    """, unsafe_allow_html=True)

display_header()

# ─── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:18px 0 8px'>
        <div style='font-size:3em;animation:float 3s ease-in-out infinite'>🧠</div>
        <h2 style='color:#fffffe;margin-top:8px;font-size:1.3em'>Digital Twin</h2>
        <p style='color:#72748a;font-size:12px;margin-top:2px'>v2.0 — Professional Edition</p>
    </div>
    """, unsafe_allow_html=True)

    selected = option_menu(
        menu_title="Navigation",
        options=["Dashboard", "Prediction", "What-If Simulator", "History", "Settings"],
        icons=["speedometer2", "graph-up-arrow", "shuffle", "clock-history", "gear"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "5px", "background-color": "rgba(255,255,255,0.02)"},
            "icon": {"color": "#667eea", "font-size": "18px"},
            "nav-link": {
                "font-size": "14px", "text-align": "left", "margin": "4px",
                "color": "#a7a9be", "border-radius": "10px",
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg,#667eea 0%,#764ba2 100%)",
                "color": "white",
            },
        },
    )

    st.markdown("---")
    st.markdown("<h3 style='color:#fffffe;font-size:15px'>📊 Today's Health Data</h3>", unsafe_allow_html=True)

    heart_rate = st.number_input("💓 Heart Rate (bpm)", min_value=60, max_value=120, value=75, step=1)
    c1, c2 = st.columns(2)
    with c1:
        bp_sys = st.number_input("BP Sys", min_value=90, max_value=180, value=120, step=1)
    with c2:
        bp_dia = st.number_input("BP Dia", min_value=60, max_value=120, value=80, step=1)
    sleep_hours = st.slider("😴 Sleep Hours", 0.0, 12.0, 7.0, 0.5)
    step_count = st.number_input("🚶 Step Count", min_value=0, max_value=30000, value=5000, step=500)

    user_inputs = {
        "heart_rate": heart_rate,
        "bp_systolic": bp_sys,
        "bp_diastolic": bp_dia,
        "sleep_hours": sleep_hours,
        "step_count": step_count,
    }

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center;color:#72748a;font-size:11px;padding:8px'>
        <p>© 2026 Cognitive Digital Twin</p>
        <p>Powered by AI & Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  DASHBOARD
# ═══════════════════════════════════════════════════════════
if selected == "Dashboard":

    # ── KPI Cards Row ───────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    kpi_data = [
        ("💓", "Heart Rate", str(heart_rate), "bpm", "heart"),
        ("😴", "Sleep", str(sleep_hours), "hours", "sleep"),
        ("🚶", "Steps", f"{step_count // 1000}K", "today", "steps"),
        ("🩸", "Blood Pressure", f"{bp_sys}/{bp_dia}", "mmHg", "bp"),
    ]
    for col, (icon, label, value, unit, cls) in zip([k1, k2, k3, k4], kpi_data):
        with col:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-icon {cls}'>{icon}</div>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{value}</div>
                <div class='kpi-unit'>{unit}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── System Architecture Pipeline ────────────────────────
    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box purple'>🏗️</div>
            <div><h3 style='margin:0'>System Architecture Pipeline</h3>
            <p style='margin:0;color:#72748a;font-size:13px'>5-stage AI processing pipeline</p></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    p1, a1, p2, a2, p3, a3, p4, a4, p5 = st.columns([2, 0.5, 2, 0.5, 2, 0.5, 2, 0.5, 2])
    pipeline = [
        (p1, "1", "WESAD Classifier", "Learns stress patterns from physiological data"),
        (p2, "2", "Twin Encoder", "Converts stress intensity to digital twin signals"),
        (p3, "3", "Twin Memory", "Stores temporal stress signal history"),
        (p4, "4", "Trajectory Predictor", "Predicts tomorrow's mental health"),
        (p5, "5", "What-If Engine", "Simulates hypothetical scenarios"),
    ]
    arrows = [a1, a2, a3, a4]

    for col, (num, title, desc) in [(c, d) for c, d in [(p[0], p[1:]) for p in pipeline]]:
        with col:
            st.markdown(f"""
            <div class='pipeline-step'>
                <div class='step-number'>{num}</div>
                <div class='step-title'>{title}</div>
                <div class='step-desc'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    for acol in arrows:
        with acol:
            st.markdown("<div class='pipeline-arrow'>→</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Stress Classification + Twin Memory Status ──────────
    sc1, sc2 = st.columns(2)

    with sc1:
        # Current stress intensity
        stress_result = st.session_state.stress_classifier.predict_stress_intensity(user_inputs=user_inputs)
        level = stress_result["stress_intensity"]
        label = StressClassifier.get_intensity_label(level)
        color = StressClassifier.get_intensity_color(level)
        icon = StressClassifier.get_intensity_icon(level)
        conf = stress_result["confidence"]

        # Feed signal into twin memory
        st.session_state.twin_encoder.add_signal(stress_result)

        st.markdown(f"""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box purple'>⚡</div>
                <div><h3 style='margin:0'>Current Stress Level</h3>
                <p style='margin:0'>WESAD-based classification</p></div>
            </div>
            <div style='text-align:center;padding:16px 0'>
                <div style='font-size:52px;margin-bottom:8px'>{icon}</div>
                <div style='font-size:28px;font-weight:800;color:{color}'>{label}</div>
                <div style='margin-top:10px'>
                    <span class='status-pill {"low" if level <= 1 else ("moderate" if level == 2 else "high")}'>
                        <span class='status-dot {"green" if level <= 1 else ("amber" if level == 2 else "red")}'></span>
                        Intensity: {level}/3
                    </span>
                </div>
                <div style='margin-top:12px;color:#72748a;font-size:13px'>
                    Confidence: {conf:.0%} · Signal: {stress_result["signal"]}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with sc2:
        mem = st.session_state.twin_encoder.get_memory_summary()
        st.markdown(f"""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box blue'>🧬</div>
                <div><h3 style='margin:0'>Twin Memory Status</h3>
                <p style='margin:0'>Digital twin signal storage</p></div>
            </div>
            <div style='display:flex;justify-content:space-around;padding:16px 0;text-align:center'>
                <div>
                    <div class='kpi-label'>Entries</div>
                    <div style='font-size:28px;font-weight:800;color:#667eea'>{mem['entries']}/{mem['capacity']}</div>
                    <div class='kpi-unit'>signals stored</div>
                </div>
                <div>
                    <div class='kpi-label'>Avg Stress</div>
                    <div style='font-size:28px;font-weight:800;color:#f093fb'>{mem['avg_stress']}</div>
                    <div class='kpi-unit'>intensity</div>
                </div>
                <div>
                    <div class='kpi-label'>Trend</div>
                    <div style='font-size:28px'>{mem['trend_icon']}</div>
                    <div class='kpi-unit' style='color:{mem["trend_color"]}'>{mem['trend'].title()}</div>
                </div>
            </div>
            <div style='margin-top:8px'>
                <div style='background:rgba(255,255,255,0.04);border-radius:8px;height:8px;overflow:hidden'>
                    <div style='width:{mem["utilization"]}%;height:100%;
                        background:linear-gradient(90deg,#667eea,#764ba2);border-radius:8px;
                        transition:width .5s ease'></div>
                </div>
                <div style='font-size:11px;color:#72748a;margin-top:4px;text-align:right'>
                    {mem['utilization']}% capacity used
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row ──────────────────────────────────────────
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(create_vitals_radar_chart(user_inputs), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with ch2:
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(create_trend_chart(st.session_state.history.to_dict("records")), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Stress Heatmap + Memory Timeline ────────────────────
    hm1, hm2 = st.columns(2)
    with hm1:
        st.markdown("""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box orange'>🔥</div>
                <div><h3 style='margin:0'>Weekly Stress Heatmap</h3></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        scores = [np.random.choice([0, 1, 1, 2, 2, 3]) for _ in range(7)]
        st.plotly_chart(create_stress_heatmap(scores), use_container_width=True)

    with hm2:
        memory_state = st.session_state.twin_encoder.get_memory_state()
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(create_twin_memory_timeline(memory_state["recent_signals"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Quick Actions ───────────────────────────────────────
    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box green'>⚡</div>
            <div><h3 style='margin:0'>Quick Actions</h3></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        st.button("🔮 Predict Tomorrow", use_container_width=True, key="dash_predict")
    with qa2:
        st.button("🎲 Run Simulation", use_container_width=True, key="dash_simulate")
    with qa3:
        st.button("📊 View History", use_container_width=True, key="dash_history")


# ═══════════════════════════════════════════════════════════
#  PREDICTION
# ═══════════════════════════════════════════════════════════
elif selected == "Prediction":

    # Section header
    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box blue'>📈</div>
            <div><h3 style='margin:0'>Tomorrow's Mental Health Prediction</h3>
            <p style='margin:0'>Get AI-powered insights about your mental state for tomorrow</p></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Input Summary Table ─────────────────────────────────
    vitals_data = DataProcessor.format_vitals_table(user_inputs)
    table_rows = ""
    for v in vitals_data:
        status_cls = "low" if v["status"] in ("Normal", "Good") else "high"
        table_rows += f"""
        <tr>
            <td>{v['icon']} {v['metric']}</td>
            <td style='font-weight:600;color:#fffffe'>{v['value']} <span style='color:#72748a'>{v['unit']}</span></td>
            <td style='color:#72748a'>{v['normal_range']}</td>
            <td><span class='status-pill {status_cls}'>{v['status']}</span></td>
        </tr>"""

    st.markdown(f"""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box green'>📋</div>
            <div><h3 style='margin:0'>Current Vitals Summary</h3></div>
        </div>
        <table class='styled-table'>
            <thead><tr><th>Metric</th><th>Value</th><th>Normal Range</th><th>Status</th></tr></thead>
            <tbody>{table_rows}</tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Generate Prediction ─────────────────────────────────
    col_btn = st.columns([1, 2, 1])
    with col_btn[1]:
        predict_btn = st.button("🚀 Generate Prediction", use_container_width=True, type="primary")

    if predict_btn:
        with st.spinner(""):
            progress_bar = st.progress(0)
            status_text = st.empty()
            steps = [
                (20, "🔍 Analyzing current vitals..."),
                (45, "🧬 Reading twin memory encoding..."),
                (70, "🤖 Running trajectory model..."),
                (90, "📊 Generating risk assessment..."),
                (100, "✅ Complete!"),
            ]
            for pct, msg in steps:
                progress_bar.progress(pct)
                status_text.markdown(f"<p style='text-align:center;color:#a7a9be'>{msg}</p>", unsafe_allow_html=True)
                time.sleep(0.5)
            progress_bar.empty()
            status_text.empty()

        # Get prediction
        memory_encoding = st.session_state.twin_encoder.encode_memory_for_prediction()
        prediction = st.session_state.trajectory_predictor.predict_tomorrow(memory_encoding, user_inputs)
        stress_result = st.session_state.stress_classifier.predict_stress_intensity(user_inputs=user_inputs)

        # Trigger alert if enabled
        if st.session_state.alert_settings["enabled"] and st.session_state.alert_settings["email"]:
            alert_sys = AlertSystem()
            should_alert, level, msg = alert_sys.check_alert_conditions(
                prediction["mental_health_score"],
                stress_result["stress_intensity"]
            )
            if should_alert:
                # Basic recommendation mapping for alerts
                recs = ["Practice deep breathing", "Limit caffeine", "Prioritize sleep"]
                alert_sys.send_alert(st.session_state.alert_settings["email"], level, msg, recs)

        st.markdown(create_animated_success_icon(), unsafe_allow_html=True)
        st.success("✅ Prediction generated successfully!")
        st.markdown("<br>", unsafe_allow_html=True)

        # ── Results Row ─────────────────────────────────────
        r1, r2, r3 = st.columns(3)

        with r1:
            st.markdown("<div class='chart-container glow-metric'>", unsafe_allow_html=True)
            st.plotly_chart(create_mental_health_gauge(prediction["mental_health_score"]), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with r2:
            st.markdown("<div class='chart-container glow-metric'>", unsafe_allow_html=True)
            st.plotly_chart(create_stress_probability_chart(prediction["stress_probability"]), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with r3:
            st.markdown("<div class='chart-container glow-metric'>", unsafe_allow_html=True)
            st.plotly_chart(create_risk_donut_chart(prediction["stress_probability"]), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Risk Level Badge ────────────────────────────────
        risk = prediction["risk_level"]
        health_status = DataProcessor.get_health_status(prediction["mental_health_score"])

        if "Low Risk" in risk:
            msg_cls, msg_icon, msg_text = "success-message", "✅", "Your mental health outlook is positive. Keep up your healthy habits!"
        elif "Moderate Risk" in risk:
            msg_cls, msg_icon, msg_text = "warning-message", "⚠️", "Be mindful of your stress levels. Consider relaxation techniques."
        else:
            msg_cls, msg_icon, msg_text = "danger-message", "🚨", "Your mental health needs attention. Please prioritize self-care."

        st.markdown(f"""
        <div class='{msg_cls}' style='display:flex;align-items:center;gap:16px'>
            <div style='font-size:36px'>{msg_icon}</div>
            <div>
                <h3 style='margin:0;color:{"#fffffe" if "High" in risk else "#2d3748"}'>{risk}</h3>
                <p style='margin:6px 0 0;color:{"#a7a9be" if "High" in risk else "#4a5568"};font-size:14px'>{msg_text}</p>
            </div>
            <div style='margin-left:auto'>
                <span class='status-pill {health_status["css_class"]}'>{health_status["icon"]} {health_status["label"]}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Factor Breakdown Chart ──────────────────────────
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(create_prediction_breakdown_chart(user_inputs), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Prediction Data Table ───────────────────────────
        st.markdown(f"""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box blue'>📊</div>
                <div><h3 style='margin:0'>Detailed Prediction Data</h3></div>
            </div>
            <table class='styled-table'>
                <thead><tr><th>Parameter</th><th>Value</th><th>Status</th></tr></thead>
                <tbody>
                    <tr><td>Mental Health Score</td>
                        <td style='font-weight:700;color:#fffffe'>{prediction['mental_health_score']}/10</td>
                        <td><span class='status-pill {health_status["css_class"]}'>{health_status["label"]}</span></td></tr>
                    <tr><td>Stress Probability</td>
                        <td style='font-weight:700;color:#fffffe'>{prediction['stress_probability']:.0%}</td>
                        <td><span class='status-pill {"low" if prediction["stress_probability"] < 0.3 else ("moderate" if prediction["stress_probability"] < 0.6 else "high")}'>
                            {"Low" if prediction["stress_probability"] < 0.3 else ("Medium" if prediction["stress_probability"] < 0.6 else "High")}</span></td></tr>
                    <tr><td>Risk Level</td>
                        <td style='color:#fffffe'>{risk}</td>
                        <td>{msg_icon}</td></tr>
                    <tr><td>Prediction Date</td>
                        <td style='color:#fffffe'>{(datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')}</td>
                        <td><span class='status-pill normal'>Tomorrow</span></td></tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Recommendations ─────────────────────────────────
        icons_list = ["🧘", "😴", "🏃", "☕", "👥", "📱", "🥗", "💧"]
        recommendations = [
            "Practice mindfulness meditation for 10 minutes daily",
            "Maintain consistent sleep schedule (7-8 hours)",
            "Engage in light exercise or walking for 30 minutes",
            "Limit caffeine intake, especially after 2 PM",
            "Connect with friends or loved ones regularly",
        ]

        st.markdown("""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box green'>💡</div>
                <div><h3 style='margin:0'>Personalized Recommendations</h3></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        for i, rec in enumerate(recommendations):
            ic = icons_list[i % len(icons_list)]
            st.markdown(f"""
            <div class='recommendation-card' style='animation:slideIn .4s ease-out {i*0.08}s both'>
                <span style='font-size:20px;margin-right:10px'>{ic}</span>
                <strong style='color:#667eea'>#{i+1}</strong>&nbsp; {rec}
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════
elif selected == "What-If Simulator":

    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box purple'>🔮</div>
            <div><h3 style='margin:0'>What-If Scenario Simulation</h3>
            <p style='margin:0'>Explore how different scenarios might affect your mental health</p></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Scenario Cards ──────────────────────────────────────
    scenarios_info = {
        "stress_increase": ("😰", "Stress Increases", "Simulates elevated heart rate & reduced sleep quality"),
        "sleep_deprivation": ("😴", "Sleep Deprivation", "What happens if you miss proper sleep for multiple days"),
        "increased_exercise": ("🏃", "More Exercise", "Impact of increasing daily physical activity"),
        "reduced_screen_time": ("📱", "Less Screen Time", "Benefits of reducing screen time before bed"),
        "improved_diet": ("🥗", "Better Diet", "How dietary improvements affect your vitals"),
    }

    s1, s2, s3, s4, s5 = st.columns(5)
    scenario_cols = [s1, s2, s3, s4, s5]
    scenario_keys = list(scenarios_info.keys())
    for col, key in zip(scenario_cols, scenario_keys):
        ic, title, desc = scenarios_info[key]
        with col:
            st.markdown(f"""
            <div class='scenario-card'>
                <div class='sc-icon'>{ic}</div>
                <div class='sc-title'>{title}</div>
                <div class='sc-desc'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Scenario Selection ──────────────────────────────────
    col_sel, col_param = st.columns([2, 1])

    with col_sel:
        scenario = st.selectbox(
            "🎯 Select Scenario to Simulate",
            list(scenarios_info.keys()),
            format_func=lambda x: f"{scenarios_info[x][0]} {scenarios_info[x][1]}",
        )

    params = {}
    with col_param:
        if scenario == "sleep_deprivation":
            days = st.slider("Days without proper sleep", 1, 5, 2)
            params = {"days": days}
        elif scenario == "increased_exercise":
            extra_steps = st.slider("Additional steps per day", 1000, 10000, 5000, 500)
            params = {"extra_steps": extra_steps}

    st.markdown("<br>", unsafe_allow_html=True)

    col_run = st.columns([1, 2, 1])
    with col_run[1]:
        run_sim = st.button("🎲 Run Simulation", use_container_width=True, type="primary")

    if run_sim:
        with st.spinner(""):
            progress_bar = st.progress(0)
            status_text = st.empty()
            sim_steps = [
                (25, "🔍 Computing baseline prediction..."),
                (50, "🔮 Modifying scenario parameters..."),
                (75, "📊 Running simulation engine..."),
                (100, "✅ Simulation complete!"),
            ]
            for pct, msg in sim_steps:
                progress_bar.progress(pct)
                status_text.markdown(f"<p style='text-align:center;color:#a7a9be'>{msg}</p>", unsafe_allow_html=True)
                time.sleep(0.4)
            progress_bar.empty()
            status_text.empty()

        # Run simulation
        simulator = WhatIfSimulator(st.session_state.trajectory_predictor)
        memory_encoding = st.session_state.twin_encoder.encode_memory_for_prediction()
        result = simulator.simulate_scenario(user_inputs, memory_encoding, scenario, params)

        st.markdown(create_animated_success_icon(), unsafe_allow_html=True)
        st.success("✅ Simulation complete!")
        st.markdown("<br>", unsafe_allow_html=True)

        # ── Comparison Chart ────────────────────────────────
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(create_comparison_chart(result["baseline"], result["scenario"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Impact Analysis ─────────────────────────────────
        impact = result["impact"]
        i1, i2, i3 = st.columns([1, 2, 1])

        with i2:
            if impact < -1:
                val_cls, arrow, lbl = "negative", "⬇️", "Negative Impact"
            elif impact > 1:
                val_cls, arrow, lbl = "positive", "⬆️", "Positive Impact"
            else:
                val_cls, arrow, lbl = "neutral", "➡️", "Minimal Impact"

            st.markdown(f"""
            <div class='impact-card'>
                <div style='font-size:40px'>{arrow}</div>
                <div class='impact-value {val_cls}'>{impact:+.2f}</div>
                <div class='impact-label'>{lbl}</div>
                <div style='margin-top:12px'>
                    <span class='status-pill {"low" if impact > 1 else ("moderate" if impact > -1 else "high")}'>
                        Score Change: {impact:+.2f}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Timeline Projection ─────────────────────────────
        projection = simulator.generate_timeline_projection(user_inputs, memory_encoding, scenario, params)
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        st.plotly_chart(create_timeline_projection_chart(projection), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Simulation Results Table ────────────────────────
        b = result["baseline"]
        s = result["scenario"]
        st.markdown(f"""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box blue'>📋</div>
                <div><h3 style='margin:0'>Simulation Results Summary</h3></div>
            </div>
            <table class='styled-table'>
                <thead><tr><th>Metric</th><th>Baseline</th><th>Scenario</th><th>Change</th></tr></thead>
                <tbody>
                    <tr><td>Mental Health Score</td>
                        <td style='color:#fffffe'>{b['mental_health_score']:.2f}</td>
                        <td style='color:#fffffe'>{s['mental_health_score']:.2f}</td>
                        <td><span class='kpi-delta {"up" if impact > 0 else "down"}'>{impact:+.2f}</span></td></tr>
                    <tr><td>Stress Probability</td>
                        <td style='color:#fffffe'>{b['stress_probability']:.0%}</td>
                        <td style='color:#fffffe'>{s['stress_probability']:.0%}</td>
                        <td><span class='kpi-delta {"down" if s["stress_probability"] < b["stress_probability"] else "up"}'>
                            {(s["stress_probability"] - b["stress_probability"])*100:+.0f}%</span></td></tr>
                    <tr><td>Risk Level</td>
                        <td style='color:#a7a9be'>{b['risk_level'].split(' - ')[0]}</td>
                        <td style='color:#a7a9be'>{s['risk_level'].split(' - ')[0]}</td>
                        <td>—</td></tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Recommendations ─────────────────────────────────
        cat_icons = ["🩹", "📋", "🎯", "💡", "🏆"]
        st.markdown("""
        <div class='metric-card'>
            <div class='section-header'>
                <div class='icon-box green'>💡</div>
                <div><h3 style='margin:0'>Recommendations Based on Simulation</h3></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        for i, rec in enumerate(result["recommendations"]):
            ci = cat_icons[i % len(cat_icons)]
            st.markdown(f"""
            <div class='recommendation-card' style='animation:slideIn .4s ease-out {i*0.08}s both'>
                <span style='font-size:20px;margin-right:10px'>{ci}</span>
                <strong style='color:#667eea'>#{i+1}</strong>&nbsp; {rec}
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  HISTORY
# ═══════════════════════════════════════════════════════════
elif selected == "History":

    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box orange'>📊</div>
            <div><h3 style='margin:0'>Mental Health History</h3>
            <p style='margin:0'>Track your progress and trends over time</p></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Statistics Cards ────────────────────────────────────
    avg_score = st.session_state.history["mental_health_score"].mean()
    max_score = st.session_state.history["mental_health_score"].max()
    min_score = st.session_state.history["mental_health_score"].min()
    std_score = st.session_state.history["mental_health_score"].std()


    h1, h2, h3, h4 = st.columns(4)
    hist_kpis = [
        (h1, "📊", "Average", f"{avg_score:.1f}", "Last 7 days", "score"),
        (h2, "🏆", "Best Day", f"{max_score:.1f}", "Peak performance", "steps"),
        (h3, "📉", "Lowest", f"{min_score:.1f}", "Room for growth", "heart"),
        (h4, "📏", "Std Dev", f"{std_score:.2f}", "Variability", "bp"),
    ]
    for col, icon, label, value, sub, cls in hist_kpis:
        with col:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-icon {cls}'>{icon}</div>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{value}</div>
                <div class='kpi-unit'>{sub}</div>

            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Trend Chart ─────────────────────────────────────────
    st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
    st.plotly_chart(create_trend_chart(st.session_state.history.to_dict("records")),
                    use_container_width=True, key="history_trend_main")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Detailed History Table ──────────────────────────────
    table_rows_h = ""
    for _, row in st.session_state.history.iterrows():
        sc = row["mental_health_score"]
        status = DataProcessor.get_health_status(sc)
        table_rows_h += f"""
        <tr>
            <td style='color:#fffffe'>{row['date']}</td>
            <td style='font-weight:700;color:#fffffe'>{sc:.2f}</td>
            <td><span class='status-pill {status["css_class"]}'>{status["icon"]} {status["label"]}</span></td>
            <td>
                <div style='background:rgba(255,255,255,0.04);border-radius:6px;height:6px;width:100%;overflow:hidden'>
                    <div style='width:{sc*10}%;height:100%;background:{status["color"]};border-radius:6px'></div>
                </div>
            </td>
        </tr>"""

    st.markdown(f"""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box blue'>📋</div>
            <div><h3 style='margin:0'>Detailed History</h3></div>
        </div>
        <table class='styled-table'>
            <thead><tr><th>Date</th><th>Score</th><th>Status</th><th>Progress</th></tr></thead>
            <tbody>{table_rows_h}</tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Export ──────────────────────────────────────────────
    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box green'>📥</div>
            <div><h3 style='margin:0'>Export Data</h3></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    ex1, ex2 = st.columns(2)
    with ex1:
        csv = st.session_state.history.to_csv(index=False)
        st.download_button("⬇️ Download CSV", data=csv, file_name="mental_health_history.csv",
                           mime="text/csv", use_container_width=True)
    with ex2:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = pd.DataFrame(columns=["date", "mental_health_score"])
            st.success("✅ History cleared!")


# ═══════════════════════════════════════════════════════════
#  SETTINGS
# ═══════════════════════════════════════════════════════════
elif selected == "Settings":

    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box purple'>⚙️</div>
            <div><h3 style='margin:0'>Settings & Configuration</h3></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Alert Settings ──────────────────────────────────────
    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box orange'>🔔</div>
            <div><h3 style='margin:0'>Email Alert Configuration</h3>
            <p style='margin:0'>Get notified when stress levels peak</p></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    enable_alerts = st.toggle("Enable Email Alerts", value=st.session_state.alert_settings["enabled"])

    if enable_alerts:
        ac1, ac2 = st.columns(2)
        with ac1:
            email = st.text_input("📧 Recipient Email", value=st.session_state.alert_settings["email"], placeholder="your.email@example.com")
        with ac2:
            alert_threshold = st.select_slider(
                "Alert Threshold",
                options=["Low", "Medium", "High", "Critical"],
                value="Medium",
            )

        # Threshold visual
        thresh_colors = {"Low": "#4299e1", "Medium": "#ed8936", "High": "#f56565", "Critical": "#e53e3e"}
        thresh_pct = {"Low": 25, "Medium": 50, "High": 75, "Critical": 95}

        st.markdown(f"""
        <div style='margin:16px 0'>
            <div style='display:flex;justify-content:space-between;font-size:12px;color:#72748a;margin-bottom:6px'>
                <span>Low</span><span>Medium</span><span>High</span><span>Critical</span>
            </div>
            <div style='background:rgba(255,255,255,0.04);border-radius:8px;height:10px;overflow:hidden'>
                <div style='width:{thresh_pct[alert_threshold]}%;height:100%;
                    background:linear-gradient(90deg,#4299e1,{thresh_colors[alert_threshold]});
                    border-radius:8px;transition:width .5s ease'></div>
            </div>
            <p style='font-size:12px;color:#72748a;margin-top:6px'>
                Alerts will fire when risk exceeds <strong style='color:{thresh_colors[alert_threshold]}'>{alert_threshold}</strong> level
            </p>
        </div>
        """, unsafe_allow_html=True)

        sc1, sc2 = st.columns(2)
        with sc1:
            if st.button("💾 Save Settings", use_container_width=True):
                st.session_state.alert_settings["enabled"] = enable_alerts
                st.session_state.alert_settings["email"] = email
                st.session_state.alert_settings["threshold"] = alert_threshold
                st.success("✅ Alert settings saved!")
        with sc2:
            if st.button("📧 Send Test Email", use_container_width=True):
                if email:
                    alert_sys = AlertSystem()
                    alert_sys.send_alert(email, "TEST", "This is a test alert from Cognitive Digital Twin.",
                                         ["System is working correctly"])
                    st.info("📧 Test email would be sent to: " + email)
                else:
                    st.warning("⚠️ Please enter an email address first.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── System Information ──────────────────────────────────
    st.markdown("""
    <div class='metric-card'>
        <div class='section-header'>
            <div class='icon-box blue'>ℹ️</div>
            <div><h3 style='margin:0'>System Information</h3></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    info_rows = [
        ("Application", "Cognitive Digital Twin", "v2.0"),
        ("Stress Classifier", "PyTorch 1D-CNN (StressCNN)", "WESAD-trained"),
        ("Trajectory Model", "PyTorch LSTM (TrajectoryLSTM)", "Deep Learning"),
        ("Twin Memory", "LSTM Autoencoder Latent Space", "TwinAutoencoder"),
        ("Simulator", "Model-Driven (LSTM-based)", "Deep Projection"),
        ("Alert System", "SMTP Email (Gmail)", "Active Monitoring"),
    ]

    info_html = ""
    for name, detail, badge in info_rows:
        info_html += f"""
        <tr>
            <td style='font-weight:600;color:#fffffe'>{name}</td>
            <td style='color:#a7a9be'>{detail}</td>
            <td><span class='status-pill normal'>{badge}</span></td>
        </tr>"""

    st.markdown(f"""
    <table class='styled-table'>
        <thead><tr><th>Component</th><th>Details</th><th>Type</th></tr></thead>
        <tbody>{info_html}</tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Disclaimer ──────────────────────────────────────────
    st.markdown("""
    <div class='info-box'>
        <strong>⚠️ Disclaimer:</strong> This application is for <strong>educational and research purposes only</strong>.
        It should not replace professional medical advice, diagnosis, or treatment.
        Always seek the advice of your physician or other qualified health provider with any questions
        regarding a medical condition.
    </div>
    """, unsafe_allow_html=True)


# ─── Footer ─────────────────────────────────────────────────
st.markdown("""
<div class='footer'>
    <p style='margin:0'>Made with ❤️ using Streamlit & AI</p>
    <p style='margin:4px 0 0'>🧠 Cognitive Digital Twin — AI-Powered Mental Health Companion</p>
    <p style='margin:4px 0 0;font-size:11px;color:#53556a'>
        WESAD Stress Classification · Digital Twin Memory · Trajectory Prediction · What-If Simulation · Email Alerts
    </p>
</div>
""", unsafe_allow_html=True)