"""Local fixed-passphrase enrollment and verification, backed by SQLite."""
from contextlib import contextmanager
import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
from pathlib import Path

import numpy as np

from .live_models import analyze_rhythm

SAMPLE_COUNT = 8
PASS_RULE = re.compile(r"[ -~]{6,24}\Z")


class InputError(Exception):
    pass


def validate_phrase(value):
    if not isinstance(value, str) or not PASS_RULE.fullmatch(value) or not value.strip():
        raise InputError("Use a demo passphrase with 6–24 printable keyboard characters.")
    return value


def validate_name(value):
    if not isinstance(value, str) or not (1 <= len(value.strip()) <= 32):
        raise InputError("Enter a profile name of 1–32 characters.")
    value = value.strip()
    if not all(c.isprintable() for c in value):
        raise InputError("Profile names must use printable characters.")
    return value


def password_verifier(phrase, salt):
    return hashlib.scrypt(phrase.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)


def vector_from_capture(capture, length):
    if not isinstance(capture, dict):
        raise InputError("Type the complete passphrase in the timing field.")
    holds, gaps = capture.get("hold"), capture.get("gap")
    for values, expected in ((holds, length), (gaps, length - 1)):
        if not isinstance(values, list) or len(values) != expected:
            raise InputError("Capture is incomplete. Clear it and retype the phrase.")
        if any(type(x) not in (int, float) or not 0 <= x <= 3000 or not math.isfinite(x)
               for x in values):
            raise InputError("A timing is outside the demo range. Retype without a long pause.")
    return np.array(holds + gaps, dtype=float)


def robust_profile(rows, n):
    center = np.median(rows, axis=0)
    mad = np.median(np.abs(rows - center), axis=0)
    floor = np.r_[np.full(n, 14.0), np.full(n - 1, 27.0)]
    return center, np.maximum(1.4826 * mad, floor)


def deviation(vector, center, scale, n):
    z = np.abs(vector - center) / scale
    return float(.45 * z[:n].mean() + .55 * z[n:].mean())


def calibrate(rows, n):
    training = rows[:6]
    center, scale = robust_profile(training, n)
    held_out = [deviation(row, center, scale, n) for row in rows[6:]]
    cross_checks = []
    for index, row in enumerate(training):
        other = np.delete(training, index, axis=0)
        local_center, local_scale = robust_profile(other, n)
        cross_checks.append(deviation(row, local_center, local_scale, n))
    reference = max(float(np.quantile(cross_checks, .85)), max(held_out))
    if reference > 3:
        raise InputError("Enrollment timings vary too widely. Collect eight steadier samples on the same keyboard.")
    threshold = min(3.0, max(.80, reference * 1.15))
    return center, scale, threshold


class LiveStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Restrict a newly created local database to the current OS account.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS profiles (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    salt BLOB NOT NULL,
                    verifier BLOB NOT NULL,
                    phrase_length INTEGER NOT NULL,
                    timing_center TEXT NOT NULL,
                    timing_scale TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS enrollment_samples (
                    profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    sample_number INTEGER NOT NULL,
                    timings TEXT NOT NULL,
                    PRIMARY KEY (profile_id, sample_number)
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY,
                    profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    password_match INTEGER NOT NULL,
                    distance REAL,
                    decision TEXT NOT NULL CHECK(decision IN ('Accept','Decline')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS attempt_analysis (
                    attempt_id INTEGER PRIMARY KEY REFERENCES attempts(id) ON DELETE CASCADE,
                    models TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS attempts_profile ON attempts(profile_id, id DESC);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def profiles(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,name,phrase_length FROM profiles ORDER BY id DESC"
            )]

    def enroll(self, form):
        name = validate_name(form.get("name"))
        phrase = validate_phrase(form.get("phrase"))
        samples = form.get("samples")
        if not isinstance(samples, list) or len(samples) != SAMPLE_COUNT:
            raise InputError(f"Capture {SAMPLE_COUNT} matching repetitions.")
        rows = []
        for sample in samples:
            if not isinstance(sample, dict) or sample.get("typed") != phrase:
                raise InputError("Every enrollment repetition must match your chosen passphrase.")
            rows.append(vector_from_capture(sample, len(phrase)))
        center, scale, threshold = calibrate(np.stack(rows), len(phrase))
        salt = os.urandom(16)
        verifier = password_verifier(phrase, salt)
        try:
            with self.connect() as db:
                cursor = db.execute(
                    """INSERT INTO profiles
                       (name,salt,verifier,phrase_length,timing_center,timing_scale,threshold)
                       VALUES (?,?,?,?,?,?,?)""",
                    (name, salt, verifier, len(phrase), json.dumps(center.tolist()),
                     json.dumps(scale.tolist()), threshold),
                )
                profile_id = cursor.lastrowid
                db.executemany(
                    "INSERT INTO enrollment_samples(profile_id,sample_number,timings) VALUES (?,?,?)",
                    [(profile_id, index, json.dumps(row.tolist()))
                     for index, row in enumerate(rows, start=1)],
                )
        except sqlite3.IntegrityError as exc:
            raise InputError("That profile name is already used. Choose another.") from exc
        return {"id": profile_id, "name": name, "phrase_length": len(phrase)}

    def verify(self, form):
        profile_id = form.get("profile_id")
        if type(profile_id) is not int or not 0 < profile_id < 2**63:
            raise InputError("Select an enrolled profile.")
        phrase = validate_phrase(form.get("typed"))
        with self.connect() as db:
            profile = db.execute("SELECT * FROM profiles WHERE id=?", (profile_id,)).fetchone()
        if profile is None:
            raise InputError("Choose an enrolled profile.")

        match = hmac.compare_digest(password_verifier(phrase, profile["salt"]), profile["verifier"])
        n = profile["phrase_length"]
        threshold = profile["threshold"]
        result = {"decision": "Decline", "password_match": match,
                  "reason": "The passphrase did not match."}
        distance = None
        if match:
            vector = vector_from_capture(form, n)
            center = np.array(json.loads(profile["timing_center"]))
            scale = np.array(json.loads(profile["timing_scale"]))
            distance = deviation(vector, center, scale, n)
            models, features, fuzzy_rule = analyze_rhythm(vector, center, scale, n, threshold)
            accepted = models[-1]["decision"] == "Accept"
            result.update(models=models, features=features, fuzzy_rule=fuzzy_rule)
            result.update(
                decision="Accept" if accepted else "Decline",
                rhythm_match=accepted,
                reason="The typing rhythm matched the enrolled profile." if accepted else
                       "The passphrase matched, but the typing rhythm fell outside the enrolled range.",
                distance=round(distance, 4), threshold=round(threshold, 4),
                holds=vector[:n].round(1).tolist(), profile_holds=center[:n].round(1).tolist(),
                gaps=vector[n:].round(1).tolist(), profile_gaps=center[n:].round(1).tolist(),
            )
        with self.connect() as db:
            cursor = db.execute(
                "INSERT INTO attempts(profile_id,password_match,distance,decision) VALUES (?,?,?,?)",
                (profile_id, int(match), distance, result["decision"]),
            )
            if match:
                db.execute("INSERT INTO attempt_analysis(attempt_id,models) VALUES (?,?)",
                           (cursor.lastrowid, json.dumps(models)))
        return result

    def history(self, profile_id):
        with self.connect() as db:
            rows = db.execute(
                """SELECT a.id,a.password_match,a.distance,a.decision,a.created_at,x.models
                   FROM attempts a LEFT JOIN attempt_analysis x ON x.attempt_id=a.id
                   WHERE a.profile_id=? ORDER BY a.id DESC LIMIT 12""",
                (profile_id,),
            )
            return [dict(row) | {"models": json.loads(row["models"]) if row["models"] else []}
                    for row in rows]
