
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

# ==========================================================
# THREATLENS AI - DATABASE MANAGEMENT
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATABASE_PATH = PROJECT_DIR / "backend" / "threatlens.db"


def get_connection():

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS detections (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                timestamp TEXT NOT NULL,

                status TEXT NOT NULL,

                attack_type TEXT NOT NULL,

                random_forest_prediction TEXT NOT NULL,

                random_forest_attack_probability REAL NOT NULL,

                isolation_forest_anomaly INTEGER NOT NULL,

                isolation_forest_anomaly_score REAL NOT NULL,

                reason TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_detection_status
            ON detections(status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_detection_timestamp
            ON detections(timestamp)
        """)

        connection.commit()

        print("ThreatLens AI database initialized.")

    finally:
        connection.close()


def save_detection(result):

    timestamp = datetime.now(timezone.utc).isoformat()

    connection = get_connection()

    try:

        cursor = connection.execute("""
            INSERT INTO detections (
                timestamp,
                status,
                attack_type,
                random_forest_prediction,
                random_forest_attack_probability,
                isolation_forest_anomaly,
                isolation_forest_anomaly_score,
                reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            result["status"],
            result["attack_type"],
            result["random_forest_prediction"],
            result["random_forest_attack_probability"],
            int(result["isolation_forest_anomaly"]),
            result["isolation_forest_anomaly_score"],
            result["reason"]
        ))

        connection.commit()

        return {
            "id": cursor.lastrowid,
            "timestamp": timestamp
        }

    finally:
        connection.close()


def get_alerts(limit=50):

    connection = get_connection()

    try:

        rows = connection.execute("""
            SELECT *
            FROM detections
            WHERE status != 'BENIGN'
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


def get_statistics():

    connection = get_connection()

    try:

        total = connection.execute("""
            SELECT COUNT(*) FROM detections
        """).fetchone()[0]

        status_rows = connection.execute("""
            SELECT status, COUNT(*) AS count
            FROM detections
            GROUP BY status
        """).fetchall()

        attack_rows = connection.execute("""
            SELECT attack_type, COUNT(*) AS count
            FROM detections
            WHERE status = 'ATTACK_DETECTED'
            GROUP BY attack_type
            ORDER BY count DESC
        """).fetchall()

        status_counts = {
            row["status"]: row["count"]
            for row in status_rows
        }

        return {
            "total_records": total,
            "attack_detected": status_counts.get(
                "ATTACK_DETECTED", 0
            ),
            "anomaly_review": status_counts.get(
                "ANOMALY_REVIEW", 0
            ),
            "benign": status_counts.get(
                "BENIGN", 0
            ),
            "attack_types": [
                dict(row) for row in attack_rows
            ]
        }

    finally:
        connection.close()
