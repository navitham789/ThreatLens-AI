from pathlib import Path
import sqlite3

import pandas as pd

# --------------------------------------------------
# THREATLENS AI - GLOBAL DUPLICATE AUDIT
# --------------------------------------------------

PROCESSED_DIR = Path("dataset/processed")
DATABASE_FILE = PROCESSED_DIR / "duplicate_audit.sqlite"

CHUNK_SIZE = 50_000

csv_files = sorted(PROCESSED_DIR.glob("*_cleaned.csv"))

if not csv_files:
    raise FileNotFoundError("No cleaned CSV files found!")

# Start a fresh audit database.
if DATABASE_FILE.exists():
    DATABASE_FILE.unlink()

connection = sqlite3.connect(DATABASE_FILE)

connection.execute("""
    CREATE TABLE records (
        row_hash TEXT PRIMARY KEY,
        occurrences INTEGER NOT NULL,
        source_files TEXT NOT NULL
    )
""")

total_rows = 0

print("=" * 70)
print("THREATLENS AI - GLOBAL DUPLICATE AUDIT")
print("=" * 70)

try:
    for file_index, csv_file in enumerate(csv_files, start=1):

        print(
            f"\n[{file_index}/{len(csv_files)}] Auditing: "
            f"{csv_file.name}"
        )

        file_rows = 0

        # Read all values as strings for consistent hashing.
        reader = pd.read_csv(
            csv_file,
            chunksize=CHUNK_SIZE,
            dtype=str,
            keep_default_na=False
        )

        for chunk_number, chunk in enumerate(reader, start=1):

            # Generate a stable fingerprint for each complete row.
            hashes = pd.util.hash_pandas_object(
                chunk,
                index=False,
                categorize=True
            )

            records = [
                (format(int(value), "016x"), csv_file.name)
                for value in hashes
            ]

            connection.executemany("""
                INSERT INTO records (
                    row_hash,
                    occurrences,
                    source_files
                )
                VALUES (?, 1, ?)

                ON CONFLICT(row_hash)
                DO UPDATE SET
                    occurrences = occurrences + 1,
                    source_files =
                        CASE
                            WHEN instr(
                                '|' || source_files || '|',
                                '|' || excluded.source_files || '|'
                            ) = 0
                            THEN source_files || '|' || excluded.source_files
                            ELSE source_files
                        END
            """, records)

            file_rows += len(chunk)
            total_rows += len(chunk)

            # Commit after each chunk.
            connection.commit()

            if chunk_number % 10 == 0:
                print(
                    f"  Chunks processed: {chunk_number} | "
                    f"Rows audited: {file_rows:,}"
                )

        print(f"  Rows audited in this file: {file_rows:,}")


    # --------------------------------------------------
    # DUPLICATE SUMMARY
    # --------------------------------------------------

    result = connection.execute("""
        SELECT
            COUNT(*) AS unique_records,
            COALESCE(SUM(occurrences - 1), 0) AS extra_duplicates,
            COALESCE(
                SUM(CASE WHEN occurrences > 1 THEN 1 ELSE 0 END),
                0
            ) AS duplicate_groups,
            COALESCE(
                SUM(
                    CASE
                        WHEN instr(source_files, '|') > 0 THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS cross_file_duplicate_groups
        FROM records
    """).fetchone()

    unique_records = result[0]
    extra_duplicates = result[1]
    duplicate_groups = result[2]
    cross_file_groups = result[3]

    print("\n" + "=" * 70)
    print("GLOBAL DUPLICATE AUDIT RESULTS")
    print("=" * 70)

    print(f"Files audited: {len(csv_files)}")
    print(f"Total rows audited: {total_rows:,}")
    print(f"Unique row fingerprints: {unique_records:,}")
    print(f"Additional repeated records: {extra_duplicates:,}")
    print(f"Duplicate groups: {duplicate_groups:,}")
    print(f"Groups repeated across multiple files: {cross_file_groups:,}")

    print("\nNOTE:")
    print("This audit does not delete or modify any cleaned CSV.")
    print("Row fingerprints are used to compare complete records.")

    print("\nDUPLICATE AUDIT COMPLETED!")
    print("=" * 70)

finally:
    connection.close()