from src import demo_data
from src.reports import database


def test_demo_data_uses_only_synthetic_scenarios(tmp_path, monkeypatch):
    engine = database.create_engine(
        f"sqlite:///{tmp_path / 'compliance.db'}",
        connect_args={"check_same_thread": False},
    )
    session_factory = database.sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(demo_data, "generate_report", lambda **values: {"event_id": "report-id", **values})
    monkeypatch.setattr(demo_data, "escalate", lambda event: database.log_event(
        clip_id=event["clip_id"],
        behavior_class=event["behavior_class"],
        policy_rule_ref=event["policy_rule_ref"],
        event_description=event["event_description"],
        severity=event["severity"],
        escalation_action=event["escalation_action"],
        zone=event["zone"],
        confidence=event["confidence"],
        frame_number=event["frame_number"],
    ))

    generated = demo_data.generate_demo_events()

    assert len(generated) == len(demo_data.DEMO_EVENTS)
    assert all("[SYNTHETIC DEMO]" in event["event_description"] for event in generated)
