import json

from fastapi.testclient import TestClient

from pad.server import PadService, create_app
from test_server import make_client


def test_incident_journal_survives_restart_without_media(tmp_path):
    client, service = make_client(tmp_path)
    event = service._event("unknown", None, 0.2, snapshot=b"synthetic-jpeg")
    service._event("known", "P01", 0.8)
    alarm = service._event("pad", "P01", None, decision="attack", review="memory-only")
    assert client.get(f"/api/incidents/{event['id']}/snapshot.jpg").status_code == 200

    restarted = PadService(
        service.pipeline, service.manager, service.data_dir, monitoring={"max_events": 2}
    )
    reader = TestClient(create_app(restarted))
    restored = reader.get("/api/incidents").json()
    assert [row["id"] for row in restored] == [alarm["id"], event["id"] + 1]
    assert all(not row["snapshot"] and row["review"] is None for row in restored)
    assert reader.get(f"/api/incidents/{event['id']}/snapshot.jpg").status_code == 404
    assert restarted.day_counts[event["date"]] == {"unknown": 1, "known": 1, "pad_attack": 1}

    next_event = restarted._event("unknown", None, 0.15)
    assert next_event["id"] == alarm["id"] + 1

    lines = (service.data_dir / "incidents.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert all(
        "snapshot" not in json.loads(line) and "review" not in json.loads(line) for line in lines
    )
    assert "synthetic-jpeg" not in "".join(lines)


def test_incident_journal_recovers_after_torn_write(tmp_path):
    _, service = make_client(tmp_path)
    first = service._event("unknown", None, 0.2)
    journal = service.data_dir / "incidents.jsonl"
    with journal.open("ab") as file:
        file.write(b'{"id":')

    restarted = PadService(service.pipeline, service.manager, service.data_dir)
    second = restarted._event("known", "P01", 0.8)

    after_second_restart = PadService(service.pipeline, service.manager, service.data_dir)
    assert [row["id"] for row in after_second_restart.incidents()] == [second["id"], first["id"]]
    assert second["id"] == first["id"] + 1
