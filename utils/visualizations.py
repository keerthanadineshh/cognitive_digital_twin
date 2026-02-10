import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from plotly.subplots import make_subplots

# ── Shared theme constants ──────────────────────────────────
_BG = "rgba(0,0,0,0)"
_PAPER = "rgba(0,0,0,0)"
_PLOT = "rgba(15,14,23,0.6)"
_GRID = "rgba(255,255,255,0.06)"
_TEXT = "#e2e8f0"
_MUTED = "#72748a"
_PRIMARY = "#667eea"
_SECONDARY = "#764ba2"
_ACCENT = "#f093fb"
_SUCCESS = "#48bb78"
_WARNING = "#ed8936"
_DANGER = "#f56565"
_FONT = "Inter, sans-serif"

def _base_layout(height=350, title=None, **extra):
    layout = dict(
        paper_bgcolor=_PAPER,
        plot_bgcolor=_PLOT,
        font=dict(family=_FONT, size=12, color=_TEXT),
        hovermode="x unified",
        height=height,
        margin=dict(l=20, r=20, t=60 if title else 20, b=20),
    )
    if title:
        layout["title"] = {"text": title, "font": {"size": 20, "color": _TEXT, "family": "Poppins, sans-serif"}}
    layout.update(extra)
    return layout


# ── 1. Mental Health Gauge ──────────────────────────────────
def create_mental_health_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Mental Health Score", "font": {"size": 18, "color": _TEXT}},
        delta={"reference": 5, "increasing": {"color": _SUCCESS}, "decreasing": {"color": _DANGER}},
        number={"font": {"size": 48, "color": _TEXT}},
        gauge={
            "axis": {"range": [0, 10], "tickwidth": 2, "tickcolor": _MUTED, "tickfont": {"color": _MUTED}},
            "bar": {"color": _PRIMARY, "thickness": 0.7},
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 3], "color": "rgba(245,101,101,0.2)"},
                {"range": [3, 5], "color": "rgba(237,137,54,0.15)"},
                {"range": [5, 7], "color": "rgba(66,153,225,0.12)"},
                {"range": [7, 10], "color": "rgba(72,187,120,0.15)"},
            ],
            "threshold": {"line": {"color": _ACCENT, "width": 3}, "thickness": 0.75, "value": 8},
        },
    ))
    fig.update_layout(**_base_layout(height=300))
    return fig


# ── 2. Stress Probability Ring ──────────────────────────────
def create_stress_probability_chart(probability):
    pct = probability * 100
    color = _SUCCESS if pct < 30 else (_WARNING if pct < 60 else _DANGER)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Stress Probability", "font": {"size": 18, "color": _TEXT}},
        number={"suffix": "%", "font": {"size": 48, "color": _TEXT}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 2, "tickcolor": _MUTED, "tickfont": {"color": _MUTED}},
            "bar": {"color": color, "thickness": 0.8},
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(72,187,120,0.12)"},
                {"range": [30, 60], "color": "rgba(237,137,54,0.12)"},
                {"range": [60, 100], "color": "rgba(245,101,101,0.15)"},
            ],
        },
    ))
    fig.update_layout(**_base_layout(height=300))
    return fig


# ── 3. 7-Day Mental Health Trend ────────────────────────────
def create_trend_chart(history_data):
    df = pd.DataFrame(history_data)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["mental_health_score"],
        mode="lines+markers",
        line=dict(color=_PRIMARY, width=3, shape="spline"),
        marker=dict(size=10, color=_PRIMARY, line=dict(color="#1a1a2e", width=2)),
        fill="tozeroy",
        fillcolor="rgba(102,126,234,0.08)",
        hovertemplate="<b>%{x}</b><br>Score: %{y:.1f}<extra></extra>",
    ))
    layout = _base_layout(height=350, title="7-Day Mental Health Trend")
    layout.update(
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor=_GRID, showline=True, linecolor=_GRID, tickfont=dict(color=_MUTED)),
        yaxis=dict(showgrid=True, gridcolor=_GRID, range=[0, 10], showline=True, linecolor=_GRID, tickfont=dict(color=_MUTED)),
    )
    fig.update_layout(**layout)
    return fig


# ── 4. Baseline vs Scenario Comparison Bar ──────────────────
def create_comparison_chart(baseline, scenario):
    categories = ["Mental Health<br>Score", "Stress<br>Probability (%)", "Wellness<br>Index"]
    risk_map = {
        "Low Risk - Good mental health expected": 80,
        "Moderate Risk - Some stress expected": 50,
        "High Risk - Elevated stress/anxiety expected": 20,
    }
    b_vals = [baseline["mental_health_score"], baseline["stress_probability"] * 100, risk_map.get(baseline["risk_level"], 50)]
    s_vals = [scenario["mental_health_score"], scenario["stress_probability"] * 100, risk_map.get(scenario["risk_level"], 50)]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Current Baseline", x=categories, y=b_vals, marker_color=_PRIMARY,
                         text=[f"{v:.1f}" for v in b_vals], textposition="outside", textfont=dict(color=_TEXT)))
    fig.add_trace(go.Bar(name="Simulated Scenario", x=categories, y=s_vals, marker_color=_SECONDARY,
                         text=[f"{v:.1f}" for v in s_vals], textposition="outside", textfont=dict(color=_TEXT)))
    layout = _base_layout(height=420, title="Baseline vs Scenario Comparison")
    layout.update(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=_TEXT)),
        yaxis=dict(showgrid=True, gridcolor=_GRID, range=[0, 110], tickfont=dict(color=_MUTED)),
        xaxis=dict(tickfont=dict(color=_MUTED)),
    )
    fig.update_layout(**layout)
    return fig


# ── 5. Vitals Radar Chart ───────────────────────────────────
def create_vitals_radar_chart(vitals):
    normalized = {
        "Heart Rate": min(vitals.get("heart_rate", 75) / 120 * 100, 100),
        "BP Systolic": min(vitals.get("bp_systolic", 120) / 180 * 100, 100),
        "BP Diastolic": min(vitals.get("bp_diastolic", 80) / 120 * 100, 100),
        "Sleep Hours": min(vitals.get("sleep_hours", 7) / 10 * 100, 100),
        "Step Count": min(vitals.get("step_count", 5000) / 15000 * 100, 100),
    }
    cats = list(normalized.keys())
    vals = list(normalized.values())
    ideal = [70, 65, 65, 80, 70]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals, theta=cats, fill="toself",
        fillcolor="rgba(102,126,234,0.2)", line=dict(color=_PRIMARY, width=2),
        marker=dict(size=7, color=_PRIMARY), name="Your Vitals",
    ))
    fig.add_trace(go.Scatterpolar(
        r=ideal, theta=cats, fill="toself",
        fillcolor="rgba(72,187,120,0.07)", line=dict(color=_SUCCESS, width=2, dash="dash"),
        marker=dict(size=5, color=_SUCCESS), name="Ideal Range",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor=_GRID),
            angularaxis=dict(gridcolor=_GRID, tickfont=dict(color=_MUTED)),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor=_PAPER, plot_bgcolor=_BG,
        font=dict(family=_FONT, size=12, color=_TEXT),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5, font=dict(color=_TEXT)),
        height=400, margin=dict(l=50, r=50, t=40, b=80),
    )
    return fig


# ── 6. Animated Success Icon HTML ───────────────────────────
def create_animated_success_icon():
    return """
    <div style="text-align:center;padding:20px">
        <div style="display:inline-block;width:80px;height:80px;border-radius:50%;
                    background:linear-gradient(135deg,#48bb78,#38a169);
                    box-shadow:0 8px 25px rgba(72,187,120,0.35);animation:successPop .5s ease-out">
            <svg style="width:44px;height:44px;margin-top:18px" viewBox="0 0 24 24">
                <path fill="white" d="M9,20.42L2.79,14.21L5.62,11.38L9,14.77L18.88,4.88L21.71,7.71L9,20.42Z"/>
            </svg>
        </div>
    </div>
    <style>
        @keyframes successPop{0%{transform:scale(0);opacity:0}50%{transform:scale(1.1)}100%{transform:scale(1);opacity:1}}
    </style>
    """


# ── 7. Stress Intensity Heatmap (7-day) ─────────────────────
def create_stress_heatmap(history_scores=None):
    """Create a 7-day heatmap of stress intensity levels."""
    if history_scores is None:
        history_scores = np.random.uniform(0, 3, 7).tolist()

    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    vals = history_scores[:7]
    while len(vals) < 7:
        vals.append(0)

    fig = go.Figure(go.Heatmap(
        z=[vals], x=days, y=["Stress"],
        colorscale=[[0, "rgba(72,187,120,0.6)"], [0.33, "rgba(66,153,225,0.6)"],
                     [0.66, "rgba(237,137,54,0.7)"], [1, "rgba(245,101,101,0.8)"]],
        zmin=0, zmax=3, showscale=False,
        hovertemplate="<b>%{x}</b><br>Level: %{z:.1f}<extra></extra>",
        xgap=4, ygap=4,
    ))
    layout = _base_layout(height=120, title=None)
    layout.update(
        yaxis=dict(showticklabels=False),
        xaxis=dict(tickfont=dict(color=_MUTED, size=13)),
        margin=dict(l=10, r=10, t=10, b=30),
    )
    fig.update_layout(**layout)
    return fig


# ── 8. Twin Memory Signal Timeline ──────────────────────────
def create_twin_memory_timeline(memory_entries):
    """Show recent twin memory entries as a signal timeline."""
    if not memory_entries or len(memory_entries) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No memory entries yet", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font=dict(color=_MUTED, size=14))
        fig.update_layout(**_base_layout(height=200))
        return fig

    intensities = [e.get("stress_intensity", 0) for e in memory_entries]
    timestamps = list(range(len(intensities)))
    colors = [_SUCCESS if v == 0 else ("#4299e1" if v == 1 else (_WARNING if v == 2 else _DANGER)) for v in intensities]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps, y=intensities, mode="lines+markers",
        line=dict(color=_PRIMARY, width=2, shape="spline"),
        marker=dict(size=10, color=colors, line=dict(color="#1a1a2e", width=2)),
        hovertemplate="Entry %{x}<br>Intensity: %{y}<extra></extra>",
    ))
    layout = _base_layout(height=220, title="Twin Memory — Signal Timeline")
    layout.update(
        showlegend=False,
        xaxis=dict(showgrid=False, title="Entry #", titlefont=dict(color=_MUTED), tickfont=dict(color=_MUTED)),
        yaxis=dict(showgrid=True, gridcolor=_GRID, range=[-0.5, 3.5],
                   tickvals=[0, 1, 2, 3], ticktext=["None", "Low", "Med", "High"],
                   tickfont=dict(color=_MUTED)),
    )
    fig.update_layout(**layout)
    return fig


# ── 9. Risk Distribution Donut ──────────────────────────────
def create_risk_donut_chart(stress_prob):
    """Animated donut chart for risk distribution."""
    safe = max(0, 1 - stress_prob)
    fig = go.Figure(go.Pie(
        values=[safe, stress_prob],
        labels=["Safe Zone", "At Risk"],
        hole=0.65,
        marker=dict(colors=[_SUCCESS, _DANGER], line=dict(color="#1a1a2e", width=2)),
        textinfo="percent+label", textfont=dict(color=_TEXT),
        hovertemplate="%{label}: %{percent}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=_PAPER, plot_bgcolor=_BG,
        font=dict(family=_FONT, color=_TEXT),
        showlegend=False, height=280,
        margin=dict(l=20, r=20, t=20, b=20),
        annotations=[dict(text="Risk", x=0.5, y=0.5, font_size=16, font_color=_MUTED, showarrow=False)],
    )
    return fig


# ── 10. Prediction Factor Breakdown ─────────────────────────
def create_prediction_breakdown_chart(user_inputs):
    """Horizontal bar showing how each factor contributes to prediction."""
    hr = user_inputs.get("heart_rate", 75)
    sleep = user_inputs.get("sleep_hours", 7)
    steps = user_inputs.get("step_count", 5000)
    bp = user_inputs.get("bp_systolic", 120)

    # Compute contribution (positive = good, negative = bad)
    contributions = {
        "Sleep Quality": round((sleep - 6) * 0.7, 2),
        "Heart Rate": round(-(hr - 75) * 0.03, 2),
        "Physical Activity": round((steps - 5000) / 2000, 2),
        "Blood Pressure": round(-abs(bp - 120) * 0.01, 2),
    }

    names = list(contributions.keys())
    vals = list(contributions.values())
    colors = [_SUCCESS if v >= 0 else _DANGER for v in vals]

    fig = go.Figure(go.Bar(
        y=names, x=vals, orientation="h",
        marker_color=colors,
        text=[f"{v:+.2f}" for v in vals], textposition="outside", textfont=dict(color=_TEXT),
        hovertemplate="<b>%{y}</b>: %{x:+.2f}<extra></extra>",
    ))
    layout = _base_layout(height=260, title="Factor Contribution Breakdown")
    layout.update(
        xaxis=dict(showgrid=True, gridcolor=_GRID, zeroline=True, zerolinecolor=_MUTED, tickfont=dict(color=_MUTED)),
        yaxis=dict(tickfont=dict(color=_TEXT)),
        margin=dict(l=130, r=50, t=60, b=20),
    )
    fig.update_layout(**layout)
    return fig


# ── 11. Timeline Projection Chart ───────────────────────────
def create_timeline_projection_chart(projection_data):
    """Show 5-day projected timeline for baseline vs scenario."""
    dates = projection_data["dates"]
    baseline = projection_data["baseline_scores"]
    scenario = projection_data["scenario_scores"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=baseline, mode="lines+markers", name="Baseline",
        line=dict(color=_PRIMARY, width=3, shape="spline"),
        marker=dict(size=8, color=_PRIMARY, line=dict(color="#1a1a2e", width=2)),
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=scenario, mode="lines+markers", name="Scenario",
        line=dict(color=_ACCENT, width=3, shape="spline", dash="dash"),
        marker=dict(size=8, color=_ACCENT, line=dict(color="#1a1a2e", width=2)),
        fill="tonexty", fillcolor="rgba(240,147,251,0.06)",
    ))
    layout = _base_layout(height=350, title="5-Day Projected Trajectory")
    layout.update(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=_TEXT)),
        xaxis=dict(showgrid=True, gridcolor=_GRID, tickfont=dict(color=_MUTED)),
        yaxis=dict(showgrid=True, gridcolor=_GRID, range=[0, 10], tickfont=dict(color=_MUTED),
                   title="Mental Health Score", titlefont=dict(color=_MUTED)),
    )
    fig.update_layout(**layout)
    return fig