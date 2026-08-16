"""Synthetic compliance events for local and hosted portfolio demos."""

import uuid

from config.policy_rules import CLASS_ID_TO_RULE, COMPLIANCE_RULES
from src.escalation.escalation_pipeline import escalate
from src.reports.database import init_db
from src.reports.report_generator import generate_report
from src.severity.severity_matrix import assign_severity_by_class_id

DEMO_EVENTS = [
    {"class_id": 0, "clip_id": "demo_walkway_01", "confidence": 0.87, "frame_number": 45, "zone": "Zone-1"},
    {"class_id": 0, "clip_id": "demo_walkway_02", "confidence": 0.72, "frame_number": 120, "zone": "Zone-2"},
    {"class_id": 1, "clip_id": "demo_intervention_01", "confidence": 0.68, "frame_number": 80, "zone": "Zone-2"},
    {"class_id": 1, "clip_id": "demo_intervention_02", "confidence": 0.55, "frame_number": 300, "zone": "Zone-1"},
    {"class_id": 2, "clip_id": "demo_panel_01", "confidence": 0.79, "frame_number": 15, "zone": "Zone-3"},
    {"class_id": 2, "clip_id": "demo_panel_02", "confidence": 0.82, "frame_number": 60, "zone": "Zone-3"},
    {"class_id": 3, "clip_id": "demo_forklift_01", "confidence": 0.61, "frame_number": 250, "zone": "Zone-2"},
    {"class_id": 3, "clip_id": "demo_forklift_02", "confidence": 0.74, "frame_number": 180, "zone": "Zone-2"},
]


def generate_demo_events() -> list[dict]:
    """Persist deterministic scenarios with generated event IDs and timestamps."""
    init_db()
    generated = []

    for demo in DEMO_EVENTS:
        class_id = demo["class_id"]
        rule = COMPLIANCE_RULES[CLASS_ID_TO_RULE[class_id]]
        severity = assign_severity_by_class_id(
            class_id,
            context={"confidence": demo["confidence"]},
        )
        event = {
            "event_id": str(uuid.uuid4()),
            "class_id": class_id,
            "behavior_class": rule["behavior_class"],
            "policy_rule_ref": rule["policy_section"],
            "event_description": (
                f"[SYNTHETIC DEMO] {rule['behavior_class']} scenario in "
                f"{demo['clip_id']}. {rule['observable_indicator']}."
            ),
            "severity": severity["severity"],
            "escalation_action": severity["escalation_action"],
            "clip_id": demo["clip_id"],
            "zone": demo["zone"],
            "confidence": demo["confidence"],
            "frame_number": demo["frame_number"],
            "frame_path": "",
        }
        report = generate_report(
            **{
                key: value
                for key, value in event.items()
                if key not in {"event_id", "class_id"}
            }
        )
        event["event_id"] = report["event_id"]
        escalate(event)
        generated.append(event)

    return generated
