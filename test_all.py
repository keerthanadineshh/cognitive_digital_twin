"""Quick integration test for all deep learning modules."""
import sys
sys.path.insert(0, ".")

print("=" * 60)
print("COGNITIVE DIGITAL TWIN — Deep Learning Integration Test")
print("=" * 60)

# 1. Imports
print("\n[1/8] Testing imports...")
from models.stress_classifier import StressClassifier, StressCNN, WESADDataGenerator
from models.digital_twin_encoder import DigitalTwinEncoder, TwinAutoencoder
from models.trajectory_predictor import TrajectoryPredictor, TrajectoryLSTM
from models.whatif_simulator import WhatIfSimulator
from utils.alert_system import AlertSystem
from utils.data_processor import DataProcessor
from utils.visualizations import (
    create_mental_health_gauge, create_stress_probability_chart,
    create_trend_chart, create_comparison_chart, create_vitals_radar_chart,
    create_animated_success_icon, create_stress_heatmap,
    create_twin_memory_timeline, create_risk_donut_chart,
    create_prediction_breakdown_chart, create_timeline_projection_chart,
)
import torch
print(f"  ✅ All imports successful (PyTorch {torch.__version__})")

# 2. WESAD Data Generator
print("\n[2/8] Testing WESADDataGenerator & StressClassifier (1D-CNN)...")
X_wesad, y_wesad = WESADDataGenerator.generate(n_samples=100, seq_length=64)
assert X_wesad.shape == (100, 4, 64), f"Expected (100, 4, 64), got {X_wesad.shape}"
assert len(y_wesad) == 100
print(f"  ✅ WESAD data generated: X={X_wesad.shape}, y={y_wesad.shape}")

sc = StressClassifier()
result = sc.predict_stress_intensity(user_inputs={"heart_rate": 85, "sleep_hours": 5})
assert "stress_intensity" in result
assert "signal" in result
assert "confidence" in result
label = sc.get_intensity_label(result["stress_intensity"])
color = sc.get_intensity_color(result["stress_intensity"])
icon = sc.get_intensity_icon(result["stress_intensity"])
print(f"  ✅ 1D-CNN Stress={result['stress_intensity']}, Label={label}, Conf={result['confidence']:.2f}")

# 3. Twin Encoder (LSTM Autoencoder)
print("\n[3/8] Testing DigitalTwinEncoder (LSTM Autoencoder)...")
enc = DigitalTwinEncoder()
for i in range(10):
    enc.add_signal({"stress_intensity": i % 4, "signal": [0, 0, 0, 0], "confidence": 0.8})
summary = enc.get_memory_summary()
assert summary["entries"] == 10
encoding = enc.encode_memory_for_prediction()
assert len(encoding) == 20, f"Expected 20-dim encoding, got {len(encoding)}"
print(f"  ✅ LSTM Autoencoder: entries={summary['entries']}, trend={summary['trend']}, latent_dim={len(encoding)}")

# 4. Trajectory Predictor (LSTM)
print("\n[4/8] Testing TrajectoryPredictor (LSTM)...")
tp = TrajectoryPredictor()
user_inputs = {"heart_rate": 85, "bp_systolic": 130, "bp_diastolic": 85, "sleep_hours": 5, "step_count": 3000}
pred = tp.predict_tomorrow(encoding, user_inputs)
assert "mental_health_score" in pred
assert "risk_level" in pred
assert "stress_probability" in pred
assert 0 <= pred["mental_health_score"] <= 10
print(f"  ✅ LSTM Score={pred['mental_health_score']}, Risk={pred['risk_level']}")

# 5. What-If Simulator (Model-Based)
print("\n[5/8] Testing WhatIfSimulator (Model-Based)...")
sim = WhatIfSimulator(tp)
sim_result = sim.simulate_scenario(user_inputs, encoding, "stress_increase", {})
assert "baseline" in sim_result
assert "scenario" in sim_result
assert "impact" in sim_result
assert "recommendations" in sim_result
projection = sim.generate_timeline_projection(user_inputs, encoding, "stress_increase", {}, 5)
assert len(projection["dates"]) == 5
print(f"  ✅ Impact={sim_result['impact']:.2f}, Timeline days={len(projection['dates'])}")

# 6. Alert System
print("\n[6/8] Testing AlertSystem...")
alert = AlertSystem()
should, level, msg = alert.check_alert_conditions(pred["mental_health_score"], result["stress_intensity"])
print(f"  ✅ Alert={should}, Level={level}")

# 7. Data Processor
print("\n[7/8] Testing DataProcessor...")
hs = DataProcessor.get_health_status(pred["mental_health_score"])
assert "label" in hs and "color" in hs and "css_class" in hs
vt = DataProcessor.format_vitals_table(user_inputs)
assert len(vt) == 5
print(f"  ✅ Health={hs['label']}, VitalsRows={len(vt)}")

# 8. Visualizations
print("\n[8/8] Testing Visualizations...")
create_mental_health_gauge(7.5)
create_stress_probability_chart(0.35)
create_trend_chart([{"date": "2026-01-01", "mental_health_score": 7.0}])
create_vitals_radar_chart(user_inputs)
create_animated_success_icon()
create_stress_heatmap([1, 2, 0, 3, 1, 2, 0])
create_twin_memory_timeline(enc.get_memory_state()["recent_signals"])
create_risk_donut_chart(0.4)
create_prediction_breakdown_chart(user_inputs)
create_timeline_projection_chart(projection)
b = tp.predict_tomorrow(encoding, user_inputs)
s = tp.predict_tomorrow(encoding, {**user_inputs, "heart_rate": 100})
create_comparison_chart(b, s)
print("  ✅ All 11 visualization functions OK")

print("\n" + "=" * 60)
print("🎉 ALL TESTS PASSED — Deep Learning System is fully functional!")
print("=" * 60)
