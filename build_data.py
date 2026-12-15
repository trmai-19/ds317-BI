"""Build the deployable OULAD overview snapshot from the seven source CSV files."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

ROOT = Path(__file__).resolve().parent
SOURCES = (
    "courses", "studentInfo", "studentRegistration", "vle", "studentVle",
    "assessments", "studentAssessment",
)
TABLES = (
    "dim_student", "dim_course_offering", "dim_learner_profile", "dim_outcome",
    "dim_relative_day", "fact_enrollment",
)


def sql_path(path):
    return "'" + path.resolve().as_posix().replace("'", "''") + "'"


def assert_unique(connection, table, columns):
    duplicate = connection.execute(f"""
        SELECT 1 FROM {table} GROUP BY {columns} HAVING count(*) > 1 LIMIT 1
    """).fetchone()
    if duplicate:
        raise ValueError(f"Trùng khóa {columns} trong {table}.")


def build(source, output):
    missing = [f"{name}.csv" for name in SOURCES if not (source / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu tệp OULAD tại {source}: {', '.join(missing)}")

    snapshots = output / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".build-") as temporary:
        staging = Path(temporary) / "snapshot"
        staging.mkdir()
        with duckdb.connect(config={"threads": "4"}) as connection:
            for name in SOURCES:
                connection.execute(f"""
                    CREATE TEMP VIEW raw_{name} AS
                    SELECT * FROM read_csv({sql_path(source / f'{name}.csv')},
                        header = true, all_varchar = true, nullstr = ['', '?'])
                """)
            for table, columns in (
                ("raw_studentInfo", "id_student, code_module, code_presentation"),
                ("raw_studentRegistration", "id_student, code_module, code_presentation"),
                ("raw_courses", "code_module, code_presentation"),
                ("raw_vle", "id_site, code_module, code_presentation"),
                ("raw_assessments", "id_assessment"),
                ("raw_studentAssessment", "id_assessment, id_student"),
            ):
                assert_unique(connection, table, columns)

            connection.execute((ROOT / "build_overview.sql").read_text(encoding="utf-8"))
            assert_unique(connection, "fact_enrollment", "student_key, offering_key")
            fact_count, source_count, registration_count = connection.execute("""
                SELECT (SELECT count(*) FROM fact_enrollment),
                       (SELECT count(*) FROM raw_studentInfo),
                       (SELECT count(*) FROM raw_studentRegistration)
            """).fetchone()
            if fact_count != source_count or fact_count != registration_count:
                raise ValueError("Số lượt học sau khi ghép lệch so với studentInfo hoặc studentRegistration.")

            for table in TABLES:
                frozen_file = sql_path(staging / f"{table}.parquet")
                connection.execute(f"COPY {table} TO {frozen_file} (FORMAT PARQUET, COMPRESSION ZSTD)")

        digest = hashlib.sha256()
        for table in TABLES:
            digest.update((staging / f"{table}.parquet").read_bytes())
        version = digest.hexdigest()[:16]
        published = snapshots / version
        try:
            staging.rename(published)
        except OSError:
            if not all((published / f"{table}.parquet").is_file() for table in TABLES):
                raise
        manifest = Path(temporary) / "current.json"
        manifest.write_text(json.dumps({"snapshot": version, "enrollments": fact_count}) + "\n", encoding="utf-8")
        manifest.replace(output / "current.json")
    print(f"OULAD overview {version} | {fact_count:,} enrollments | {published}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "DATA_OULAD")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    build(args.source, args.output)
