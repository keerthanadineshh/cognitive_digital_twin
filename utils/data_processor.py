import numpy as np
import pandas as pd

class DataProcessor:
    """Helper class for data processing"""

    @staticmethod
    def normalize_vitals(user_inputs):
        """Normalize vital signs to 0-1 range"""
        normalized = {}

        normalized['heart_rate'] = (user_inputs.get('heart_rate', 75) - 60) / 60
        normalized['bp_systolic'] = (user_inputs.get('bp_systolic', 120) - 90) / 90
        normalized['bp_diastolic'] = (user_inputs.get('bp_diastolic', 80) - 60) / 60
        normalized['sleep_hours'] = user_inputs.get('sleep_hours', 7) / 12
        normalized['step_count'] = user_inputs.get('step_count', 5000) / 20000

        return normalized

    @staticmethod
    def denormalize_vitals(normalized_inputs):
        """Convert normalized values back to original scale"""
        denormalized = {}

        denormalized['heart_rate'] = normalized_inputs.get('heart_rate', 0.25) * 60 + 60
        denormalized['bp_systolic'] = normalized_inputs.get('bp_systolic', 0.33) * 90 + 90
        denormalized['bp_diastolic'] = normalized_inputs.get('bp_diastolic', 0.33) * 60 + 60
        denormalized['sleep_hours'] = normalized_inputs.get('sleep_hours', 0.58) * 12
        denormalized['step_count'] = normalized_inputs.get('step_count', 0.25) * 20000

        return denormalized

    @staticmethod
    def get_health_status(score):
        """Returns status label, color, and icon based on mental health score"""
        if score >= 7:
            return {"label": "Good", "color": "#48bb78", "icon": "✅", "css_class": "low"}
        elif score >= 5:
            return {"label": "Moderate", "color": "#ed8936", "icon": "⚠️", "css_class": "moderate"}
        elif score >= 3:
            return {"label": "Concerning", "color": "#f56565", "icon": "🔴", "css_class": "high"}
        else:
            return {"label": "Critical", "color": "#e53e3e", "icon": "🚨", "css_class": "critical"}

    @staticmethod
    def format_vitals_table(user_inputs):
        """Return formatted vitals for table or card display"""
        return [
            {"metric": "Heart Rate", "value": user_inputs.get('heart_rate', 75), "unit": "bpm", "icon": "💓",
             "normal_range": "60-100", "status": "Normal" if 60 <= user_inputs.get('heart_rate', 75) <= 100 else "Elevated"},
            {"metric": "BP Systolic", "value": user_inputs.get('bp_systolic', 120), "unit": "mmHg", "icon": "🩸",
             "normal_range": "90-140", "status": "Normal" if 90 <= user_inputs.get('bp_systolic', 120) <= 140 else "Elevated"},
            {"metric": "BP Diastolic", "value": user_inputs.get('bp_diastolic', 80), "unit": "mmHg", "icon": "🩸",
             "normal_range": "60-90", "status": "Normal" if 60 <= user_inputs.get('bp_diastolic', 80) <= 90 else "Elevated"},
            {"metric": "Sleep Hours", "value": user_inputs.get('sleep_hours', 7), "unit": "hrs", "icon": "😴",
             "normal_range": "6-9", "status": "Good" if 6 <= user_inputs.get('sleep_hours', 7) <= 9 else "Low"},
            {"metric": "Step Count", "value": user_inputs.get('step_count', 5000), "unit": "steps", "icon": "🚶",
             "normal_range": "5000+", "status": "Good" if user_inputs.get('step_count', 5000) >= 5000 else "Low"},
        ]