
import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

# ==========================================================
# THREATLENS AI - SQLITE + NEON POSTGRESQL
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_DIR / "backend" / "threatlens.db"

load_dotenv(PROJECT_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

IS_POSTGRES = DATABASE_URL.startswith(
    ("postgres://", "postgresql://")
)


def get_connection():
    if IS_POSTGRES:
        return psycopg.connect(
            DATABASE_URL,
            row_factory=dict_row,
            connect_timeout=10
        )

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    connection = get_connection()

    try:
        if IS_POSTGRES:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id BIGSERIAL PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attack_type TEXT NOT NULL,
                    random_forest_prediction TEXT NOT NULL,
                    random_forest_attack_probability DOUBLE PRECISION NOT NULL,
                    isolation_forest_anomaly INTEGER NOT NULL,
                    isolation_forest_anomaly_score DOUBLE PRECISION NOT NULL,
                    reason TEXT NOT NULL
                )
            """)
        else:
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


def execute(connection, query, params=()):
    if IS_POSTGRES:
        query = query.replace("?", "%s")

    return connection.execute(query, params)


def save_detection(result):
    timestamp = datetime.now(timezone.utc).isoformat()

    connection = get_connection()

    try:
        query = """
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
        """

        params = (
            timestamp,
            result["status"],
            result["attack_type"],
            result["random_forest_prediction"],
            result["random_forest_attack_probability"],
            int(result["isolation_forest_anomaly"]),
            result["isolation_forest_anomaly_score"],
            result["reason"]
        )

        if IS_POSTGRES:
            cursor = execute(
                connection,
                query + " RETURNING id",
                params
            )
            detection_id = cursor.fetchone()["id"]
        else:
            cursor = execute(connection, query, params)
            detection_id = cursor.lastrowid

        connection.commit()

        return {
            "id": detection_id,
            "timestamp": timestamp
        }

    finally:
        connection.close()


def get_alerts(limit=50):
    connection = get_connection()

    try:
        rows = execute(connection, """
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
        total_row = execute(connection, """
            SELECT COUNT(*) AS total
            FROM detections
        """).fetchone()

        status_rows = execute(connection, """
            SELECT status, COUNT(*) AS count
            FROM detections
            GROUP BY status
        """).fetchall()

        attack_rows = execute(connection, """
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
            "total_records": total_row["total"],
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
def check_database_connection():
    connection = None

    try:
        connection = get_connection()
        execute(connection, "SELECT 1")
        return True

    except Exception as error:
        print(f"Database health check failed: {error}")
        return False

    finally:
        if connection is not None:
            connection.close()