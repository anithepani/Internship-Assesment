from src.reports import database


def test_high_risk_events_can_be_read_by_a_separate_process_boundary(tmp_path, monkeypatch):
    test_db = tmp_path / "compliance.db"
    engine = database.create_engine(
        f"sqlite:///{test_db}",
        connect_args={"check_same_thread": False},
    )
    session_factory = database.sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", session_factory)

    database.log_event(
        clip_id="demo-1",
        behavior_class="Unauthorized Intervention",
        policy_rule_ref="Section 4.3.2",
        event_description="Synthetic test event",
        severity="HIGH",
        escalation_action="Real-time alert triggered + DB log",
    )

    alerts = database.get_all_events(severity_filter=["HIGH", "CRITICAL"])

    assert len(alerts) == 1
    assert alerts[0]["clip_id"] == "demo-1"
