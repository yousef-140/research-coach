import datetime

import pytest

import scheduler
import tools.metadata_store as metadata_store_module
from tools.metadata_store import MetadataStore


@pytest.mark.parametrize(
    ("frequency", "days_ago", "is_due"),
    [
        ("daily", 1, True),
        ("daily", 0, False),
        ("weekly", 7, True),
        ("weekly", 6, False),
        ("monthly", 30, True),
        ("monthly", 29, False),
    ],
)
def test_subscription_due_dates(frequency, days_ago, is_due, monkeypatch, tmp_path):
    class FrozenDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 18, 12, 0, 0)

    monkeypatch.setattr(metadata_store_module.datetime, "datetime", FrozenDateTime)
    monkeypatch.setattr(metadata_store_module, "METADATA_DB_PATH", str(tmp_path / "metadata.db"))
    store = MetadataStore()
    last_run = FrozenDateTime.now() - datetime.timedelta(days=days_ago)
    store.cursor.execute(
        "INSERT INTO subscriptions (topic, frequency, last_run) VALUES (?, ?, ?)",
        ("test topic", frequency, last_run.strftime("%Y-%m-%d %H:%M:%S")),
    )
    store.conn.commit()

    assert (("test topic", frequency) in store.get_due_subscriptions()) is is_due


@pytest.mark.parametrize("succeeds", [True, False])
def test_scheduler_updates_last_run_only_after_success(monkeypatch, succeeds):
    class FakeStore:
        def __init__(self):
            self.updated = []

        def get_due_subscriptions(self):
            return [("test topic", "daily")]

        def add_subscription(self, topic, frequency):
            self.updated.append((topic, frequency))

    store = FakeStore()

    def fake_pipeline(topic):
        if not succeeds:
            raise RuntimeError("pipeline failed")
        return {"topic": topic}

    monkeypatch.setattr(scheduler, "MetadataStore", lambda: store)
    monkeypatch.setattr(scheduler, "run_pipeline", fake_pipeline)
    monkeypatch.setattr(scheduler, "build_and_save_digest", lambda result: None)
    monkeypatch.setattr(scheduler.time, "sleep", lambda seconds: None)

    scheduler.check_and_run_subscriptions()

    assert bool(store.updated) is succeeds


@pytest.mark.parametrize(("positions", "ntotal", "expected"), [( [], 0, True), ([0, 1], 2, True), ([0, 1], 3, False)])
def test_faiss_index_consistency_uses_max_position_plus_one(
    tmp_path, monkeypatch, positions, ntotal, expected
):
    monkeypatch.setattr(metadata_store_module, "METADATA_DB_PATH", str(tmp_path / "metadata.db"))
    store = MetadataStore()
    for position in positions:
        store.insert_chunk(
            f"chunk-{position}", "text", f"https://{position}.example",
            "Title", "topic", position,
        )
    fake_index = type("FakeIndex", (), {"ntotal": ntotal})()

    assert store.is_faiss_index_consistent(fake_index) is expected