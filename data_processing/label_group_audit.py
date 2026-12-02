
import sqlite3
from pathlib import Path

import pandas as pd

DATA_PATH = Path("dataset/processed/model_dataset.csv")
DB_PATH = Path("dataset/processed/model_group_audit.sqlite")

CHUNK_SIZE = 50000

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

if DB_PATH.exists():
    DB_PATH.unlink()

connection = sqlite3.connect(DB_PATH)

connection.execute("""
    CREATE TABLE records (
        row_hash TEXT PRIMARY KEY,
        label TEXT NOT NULL
    )
""")

total_rows = 0

print("=" * 65)
print("THREATLENS AI - UNIQUE RECORDS PER ATTACK CLASS")
print("=" * 65)

try:
    reader = pd.read_csv(
        DATA_PATH,
        chunksize=CHUNK_SIZE,
        dtype=str,
        keep_default_na=False
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        print(f"Processing chunk {chunk_number}...")

        labels = chunk["Label"]

        hashes = pd.util.hash_pandas_object(
            chunk,
            index=False,
            categorize=True
        )

        records = [
            (format(int(row_hash), "016x"), label)
            for row_hash, label in zip(hashes, labels)
        ]

        connection.executemany("""
            INSERT OR IGNORE INTO records (row_hash, label)
            VALUES (?, ?)
        """, records)

        total_rows += len(chunk)
        connection.commit()

    results = connection.execute("""
        SELECT
            label,
            COUNT(*) AS unique_groups
        FROM records
        GROUP BY label
        ORDER BY unique_groups DESC
    """).fetchall()

    print("\n" + "=" * 65)
    print("UNIQUE RECORD GROUPS PER CLASS")
    print("=" * 65)

    print(f"Total rows processed: {total_rows:,}")
    print(f"Total unique groups: {len(results) and sum(r[1] for r in results):,}")

    print("\n{:<35} {:>15}".format("ATTACK CLASS", "UNIQUE GROUPS"))
    print("-" * 52)

    for label, count in results:
        print("{:<35} {:>15,}".format(label, count))

    print("\nDatabase saved:")
    print(DB_PATH)

    print("\nAUDIT COMPLETED!")

finally:
    connection.close()
