import numpy as np


class WhatIfSimulator:
    """
    Model-based What-If Simulation Engine. Feeds modified scenario
    inputs through the LSTM trajectory predictor to generate
    predictions under hypothetical conditions.
    """
    def __init__(self, trajectory_predictor):
        self.predictor = trajectory_predictor

    def simulate_scenario(self, baseline_inputs, twin_memory, scenario_type, scenario_params):
        """
        Simulate different what-if scenarios by modifying user inputs
        and running them through the LSTM trajectory model.

        scenario_type: 'stress_increase', 'sleep_deprivation', 'increased_exercise', etc.
        scenario_params: dict with scenario-specific parameters
        """
        # Get baseline prediction from LSTM model
        baseline_pred = self.predictor.predict_tomorrow(twin_memory, baseline_inputs)

        # Modify inputs based on scenario
        modified_inputs = baseline_inputs.copy()

        if scenario_type == 'stress_increase':
            modified_inputs['heart_rate'] = min(modified_inputs['heart_rate'] + 15, 120)
            modified_inputs['sleep_hours'] = max(modified_inputs['sleep_hours'] - 1, 0)

        elif scenario_type == 'sleep_deprivation':
            days = scenario_params.get('days', 2)
            modified_inputs['sleep_hours'] = max(0, modified_inputs['sleep_hours'] - 3 * days / 2)
            modified_inputs['heart_rate'] = min(modified_inputs['heart_rate'] + 10, 120)

        elif scenario_type == 'increased_exercise':
            extra_steps = scenario_params.get('extra_steps', 5000)
            modified_inputs['step_count'] += extra_steps
            modified_inputs['sleep_hours'] = min(modified_inputs['sleep_hours'] + 0.5, 12)
            modified_inputs['heart_rate'] = max(modified_inputs['heart_rate'] - 5, 60)

        elif scenario_type == 'reduced_screen_time':
            modified_inputs['sleep_hours'] = min(modified_inputs['sleep_hours'] + 1, 12)
            modified_inputs['heart_rate'] = max(modified_inputs['heart_rate'] - 3, 60)

        elif scenario_type == 'improved_diet':
            modified_inputs['heart_rate'] = max(modified_inputs['heart_rate'] - 5, 60)
            modified_inputs['bp_systolic'] = max(modified_inputs['bp_systolic'] - 5, 90)

        elif scenario_type == 'custom':
            for key, value in scenario_params.items():
                if key in modified_inputs:
                    modified_inputs[key] = value

        # Get LSTM model prediction for modified scenario
        scenario_pred = self.predictor.predict_tomorrow(twin_memory, modified_inputs)

        # Generate curations / recommendations
        recommendations = self._generate_recommendations(baseline_pred, scenario_pred, scenario_type)

        return {
            'baseline': baseline_pred,
            'scenario': scenario_pred,
            'impact': scenario_pred['mental_health_score'] - baseline_pred['mental_health_score'],
            'recommendations': recommendations,
        }

    def _generate_recommendations(self, baseline, scenario, scenario_type):
        """Generate personalized recommendations based on simulation outcome"""
        recommendations = []

        impact = scenario['mental_health_score'] - baseline['mental_health_score']

        if impact < -2:  # Significant negative impact
            if scenario_type == 'stress_increase':
                recommendations = [
                    "Practice deep breathing exercises (5 min, 3x daily)",
                    "Take short breaks every hour during work",
                    "Consider meditation or mindfulness apps like Headspace",
                    "Limit caffeine intake, especially after 2 PM",
                    "Engage in light physical activity to reduce stress hormones",
                ]
            elif scenario_type == 'sleep_deprivation':
                recommendations = [
                    "Prioritize 7-8 hours of sleep tonight",
                    "Avoid screens 1 hour before bedtime",
                    "Create a consistent sleep schedule",
                    "Take power naps (15-20 min) if needed during the day",
                    "Avoid heavy meals and caffeine before bed",
                ]
            else:
                recommendations = [
                    "Monitor your stress levels closely",
                    "Practice self-care activities",
                    "Maintain regular sleep schedule",
                    "Stay hydrated and eat nutritious meals",
                ]
        elif impact > 1:  # Positive impact
            if scenario_type == 'increased_exercise':
                recommendations = [
                    "Great choice! Regular exercise improves mental health",
                    "Gradually increase intensity to avoid burnout",
                    "Mix cardio and strength training for best results",
                    "Stay hydrated during and after exercise",
                ]
            elif scenario_type == 'reduced_screen_time':
                recommendations = [
                    "Excellent! Less screen time improves sleep quality",
                    "Replace screen time with reading or hobbies",
                    "Use blue light filters on devices you must use",
                    "Spend more time in nature or with loved ones",
                ]
            else:
                recommendations = [
                    "Continue these positive changes!",
                    "Track your progress to stay motivated",
                    "Share your success with friends for accountability",
                ]
        else:  # Minimal impact
            recommendations = [
                "Continue current healthy habits",
                "Monitor stress levels regularly",
                "Make small incremental improvements",
                "Stay consistent with your routine",
            ]

        return recommendations

    def generate_timeline_projection(self, baseline_inputs, twin_memory, scenario_type, scenario_params, days=5):
        """
        Generate a multi-day projected timeline for both baseline and scenario,
        each day re-predicted through the LSTM trajectory model.
        """
        from datetime import datetime, timedelta

        baseline_scores = []
        scenario_scores = []
        dates = []

        for day in range(days):
            dates.append((datetime.now() + timedelta(days=day + 1)).strftime('%Y-%m-%d'))
            factor = 1 + day * 0.08

            # Baseline: predict through LSTM model
            b_pred = self.predictor.predict_tomorrow(twin_memory, baseline_inputs)
            baseline_scores.append(round(np.clip(b_pred['mental_health_score'], 0, 10), 2))

            # Scenario: modify inputs with escalating factor, predict through LSTM
            mod_inputs = baseline_inputs.copy()
            if scenario_type == 'stress_increase':
                mod_inputs['heart_rate'] = min(mod_inputs['heart_rate'] + 5 * factor, 120)
                mod_inputs['sleep_hours'] = max(mod_inputs['sleep_hours'] - 0.3 * factor, 0)
            elif scenario_type == 'sleep_deprivation':
                days_param = scenario_params.get('days', 2)
                mod_inputs['sleep_hours'] = max(0, mod_inputs['sleep_hours'] - 1.5 * factor * days_param / 2)
            elif scenario_type == 'increased_exercise':
                extra = scenario_params.get('extra_steps', 5000)
                mod_inputs['step_count'] += int(extra * factor * 0.5)
                mod_inputs['heart_rate'] = max(mod_inputs['heart_rate'] - 2 * factor, 60)
            elif scenario_type == 'reduced_screen_time':
                mod_inputs['sleep_hours'] = min(mod_inputs['sleep_hours'] + 0.3 * factor, 12)
            elif scenario_type == 'improved_diet':
                mod_inputs['heart_rate'] = max(mod_inputs['heart_rate'] - 2 * factor, 60)
                mod_inputs['bp_systolic'] = max(mod_inputs['bp_systolic'] - 2 * factor, 90)

            s_pred = self.predictor.predict_tomorrow(twin_memory, mod_inputs)
            scenario_scores.append(round(np.clip(s_pred['mental_health_score'], 0, 10), 2))

        return {
            'dates': dates,
            'baseline_scores': baseline_scores,
            'scenario_scores': scenario_scores,
        }