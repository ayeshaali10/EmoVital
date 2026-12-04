from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class FusionOutput:
    cpri_score: float
    triage_level: str
    triage_color: str
    alert_type: str
    action_recommendation: str
    suppressed_false_alarm: bool  # True when the shield fired (arousal without stress, capped at Level 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cpri_score": self.cpri_score,
            "triage_level": self.triage_level,
            "triage_color": self.triage_color,
            "alert_type": self.alert_type,
            "action_recommendation": self.action_recommendation,
            "suppressed_false_alarm": self.suppressed_false_alarm,
        }


class LateFusionEngine:
    """
    Late-fusion decision support engine for EmoVital.

    Fuses the physiological-arousal score and the stress score (uncalibrated
    model outputs, not probabilities) into the Composite Patient Risk Index
    (CPRI) with tiered triage. The weights and thresholds are hand-set design
    parameters, not tuned or clinically validated values.
    """

    def __init__(self, w_physio: float = 0.55, w_emotion: float = 0.45):
        assert abs((w_physio + w_emotion) - 1.0) < 1e-4, "Weights must sum to 1.0"
        self.w_physio = w_physio
        self.w_emotion = w_emotion

    def evaluate(self, p_physio: float, p_emotion: float) -> FusionOutput:
        # 1. Composite Patient Risk Index (CPRI)
        cpri = (self.w_physio * p_physio) + (self.w_emotion * p_emotion)

        # 2. Shield: high physiological arousal while the stress score is low
        arousal_without_stress = (p_physio >= 0.60) and (p_emotion < 0.45)

        # 3. Triage logic
        if (cpri >= 0.80) or (p_physio >= 0.75 and p_emotion >= 0.70):
            triage_level = "CRITICAL / LEVEL 4"
            triage_color = "RED"
            alert_type = "COMPOUND EMERGENCY"
            recommendation = (
                "Immediate clinical review: both the physiological arousal score "
                "and the stress score are high."
            )
            suppressed = False

        elif arousal_without_stress:
            triage_level = "MODERATE / LEVEL 2"
            triage_color = "YELLOW"
            alert_type = "AROUSAL WITHOUT STRESS"
            recommendation = (
                "High physiological arousal with a low stress score (for example "
                "exertion, talking or laughter). Capped at Level 2; continue monitoring."
            )
            suppressed = True

        elif cpri >= 0.65:
            triage_level = "ELEVATED / LEVEL 3"
            triage_color = "ORANGE"
            alert_type = "ELEVATED RISK"
            if p_emotion >= 0.65:
                recommendation = "Stress score is high. Consider a behavioural calming check-in."
            else:
                recommendation = (
                    "Physiological arousal score is high. Check the patient's activity, "
                    "position and sensor fit."
                )
            suppressed = False

        elif cpri >= 0.40:
            triage_level = "WATCHLIST / LEVEL 2"
            triage_color = "YELLOW"
            alert_type = "MODERATE RISK"
            recommendation = "Maintain routine remote continuous telemetry; no immediate intervention required."
            suppressed = False

        else:
            triage_level = "STABLE / LEVEL 1"
            triage_color = "GREEN"
            alert_type = "NORMAL STATUS"
            recommendation = "Patient signals within nominal physiological boundaries."
            suppressed = False

        return FusionOutput(
            cpri_score=round(float(cpri), 4),
            triage_level=triage_level,
            triage_color=triage_color,
            alert_type=alert_type,
            action_recommendation=recommendation,
            suppressed_false_alarm=suppressed,
        )


if __name__ == "__main__":
    engine = LateFusionEngine()

    print("=" * 65)
    print("        EMOVITAL LATE-FUSION ENGINE DEMONSTRATION")
    print("=" * 65)

    test_cases = [
        {"name": "Scenario A: Baseline calm", "p_physio": 0.12, "p_emotion": 0.08},
        {"name": "Scenario B: Arousal without stress (laughter / exertion)", "p_physio": 0.82, "p_emotion": 0.28},
        {"name": "Scenario C: Stress-dominant, low physiological score", "p_physio": 0.35, "p_emotion": 0.85},
        {"name": "Scenario D: Compound emergency", "p_physio": 0.88, "p_emotion": 0.82},
    ]

    for tc in test_cases:
        res = engine.evaluate(tc["p_physio"], tc["p_emotion"])
        print(f"\n[{tc['name']}]")
        print(f"  Inputs: physiological score={tc['p_physio']:.2f} | stress score={tc['p_emotion']:.2f}")
        print(f"  CPRI:          {res.cpri_score:.2f}")
        print(f"  Triage Level:  [{res.triage_color}] {res.triage_level}")
        print(f"  Alert Type:    {res.alert_type}")
        print(f"  Shield fired:  {res.suppressed_false_alarm}")
        print(f"  Guidance:      {res.action_recommendation}")

    print("\n" + "=" * 65)