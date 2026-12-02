
import sqlite3
from pathlib import Path

DB_PATH = Path("dataset/processed/duplicate_audit.sqlite")

print("=" * 65)
print("THREATLENS AI - DUPLICATE DATABASE INSPECTION")
print("=" * 65)

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

connection = sqlite3.connect(DB_PATH)
cursor = connection.cursor()

# List all database tables
cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    ORDER BY name
""")

tables = cursor.fetchall()

print("\nDATABASE TABLES")
print("-" * 65)

for (table_name,) in tables:
    print(f"\nTable: {table_name}")

    cursor.execute(f'PRAGMA table_info("{table_name}")')
    columns = cursor.fetchall()

    print("Columns:")
    for column in columns:
        print(f"  {column[1]} ({column[2]})")

    cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"')
    count = cursor.fetchone()[0]

    print(f"Total records: {count:,}")

    cursor.execute(f'SELECT * FROM "{table_name}" LIMIT 3')
    samples = cursor.fetchall()

    print("Sample records:")
    for sample in samples:
        print(" ", sample)

connection.close()

print("\nDATABASE INSPECTION COMPLETED!")
