"""Verify SQLite enrollment and decisions using controlled timing inputs."""
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.live import InputError, LiveStore

phrase = "studio demo!"
n = len(phrase)

def capture(typed, hold=70, gap=145):
    return {"typed": typed, "hold": [hold] * len(typed), "gap": [gap] * (len(typed) - 1)}

with TemporaryDirectory() as temp:
    path = Path(temp) / "test.sqlite3"
    store = LiveStore(path)
    samples = [capture(phrase, 70 + i % 3, 145 + i % 4) for i in range(8)]
    try:
        store.enroll({"name": "Owner", "phrase": phrase, "samples": samples[:7]})
    except InputError:
        pass
    else:
        raise AssertionError("Partial enrollment succeeded.")
    profile = store.enroll({"name": "Owner", "phrase": phrase, "samples": samples})
    assert profile["phrase_length"] == n
    store = LiveStore(path)
    assert store.profiles() == [profile]
    try:
        store.enroll({"name": "OWNER", "phrase": phrase, "samples": samples})
    except InputError:
        pass
    else:
        raise AssertionError("Duplicate profile succeeded.")
    cases = [
        (capture(phrase, 71, 146), ["Accept", "Accept", "Accept"], "Accept"),
        (capture(phrase, 70, 180), ["Accept", "Decline", "Accept"], "Accept"),
        (capture(phrase, 125, 320), ["Decline", "Decline", "Decline"], "Decline"),
        (capture("wrong phrase"), [], "Decline"),
    ]
    for attempt, expected_models, decision in cases:
        result = store.verify({"profile_id": profile["id"], **attempt})
        assert result["password_match"] == bool(expected_models)
        assert result["decision"] == decision
        assert ("distance" in result) == bool(expected_models)
        model_rows = result.get("models", [])
        assert [model["decision"] for model in model_rows] == expected_models
        if model_rows:
            neural, fuzzy, hybrid = model_rows
            assert abs(hybrid["score"] - (.60 * neural["score"] + .40 * fuzzy["score"])) < 1e-12
            assert hybrid["decision"] == result["decision"]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM enrollment_samples").fetchone()[0] == 8
        assert db.execute("SELECT COUNT(*) FROM profiles").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 4
        assert db.execute("SELECT COUNT(*) FROM attempt_analysis").fetchone()[0] == 3
        salt, verifier = db.execute("SELECT salt, verifier FROM profiles").fetchone()
        assert len(salt) == 16 and len(verifier) == 32
    assert phrase.encode() not in path.read_bytes()
    history = store.history(profile["id"])
    assert [row["decision"] for row in history] == ["Decline", "Decline", "Accept", "Accept"]
    assert history[0]["models"] == []
    assert [model["decision"] for model in history[2]["models"]] == ["Accept", "Decline", "Accept"]
print("SQLite persistence, enrollment validation, model agreement/disagreement, hybrid access decisions, and attempt history passed.")
