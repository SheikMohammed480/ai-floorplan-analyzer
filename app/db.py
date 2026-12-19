import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
SQLITE_PATH = BASE_DIR / "floorplan_analyzer.db"
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()


def _use_postgres() -> bool:
    return DATABASE_URL.startswith("postgres://") or DATABASE_URL.startswith("postgresql://")


def _get_pg_conn():
    import psycopg2  # type: ignore
    return psycopg2.connect(DATABASE_URL)


def init_db():
    if _use_postgres():
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS floorplan_analyses (
                        analysis_id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        rooms_count INTEGER NOT NULL,
                        walls_count INTEGER NOT NULL,
                        doors_count INTEGER NOT NULL,
                        windows_count INTEGER NOT NULL,
                        result_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                """)
            conn.commit()
    else:
        with sqlite3.connect(SQLITE_PATH) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS floorplan_analyses (
                    analysis_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    rooms_count INTEGER NOT NULL,
                    walls_count INTEGER NOT NULL,
                    doors_count INTEGER NOT NULL,
                    windows_count INTEGER NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()


def save_analysis(result: Dict):
    summary = result.get("summary", {})
    now = datetime.now(timezone.utc).isoformat()
    row_tuple = (
        result["analysis_id"],
        result["filename"],
        int(summary.get("rooms_count", 0)),
        int(summary.get("walls_count", 0)),
        int(summary.get("doors_count", 0)),
        int(summary.get("windows_count", 0)),
        json.dumps(result),
        now,
    )
    if _use_postgres():
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO floorplan_analyses
                    (analysis_id, filename, rooms_count, walls_count, doors_count, windows_count, result_json, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (analysis_id) DO UPDATE SET result_json = EXCLUDED.result_json
                """, row_tuple)
            conn.commit()
    else:
        with sqlite3.connect(SQLITE_PATH) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO floorplan_analyses
                (analysis_id, filename, rooms_count, walls_count, doors_count, windows_count, result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, row_tuple)
            conn.commit()


def list_analyses(limit: int = 20) -> List[Dict]:
    if _use_postgres():
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT analysis_id, filename, rooms_count, walls_count, doors_count, windows_count, created_at
                    FROM floorplan_analyses ORDER BY created_at DESC LIMIT %s
                """, (limit,))
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, r)) for r in cur.fetchall()]
    else:
        with sqlite3.connect(SQLITE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT analysis_id, filename, rooms_count, walls_count, doors_count, windows_count, created_at
                FROM floorplan_analyses ORDER BY created_at DESC LIMIT ?
            """, (limit,)).fetchall()
            return [dict(r) for r in rows]


def get_analysis(analysis_id: str) -> Optional[Dict]:
    if _use_postgres():
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT result_json FROM floorplan_analyses WHERE analysis_id = %s", (analysis_id,))
                row = cur.fetchone()
                return json.loads(row[0]) if row else None
    else:
        with sqlite3.connect(SQLITE_PATH) as conn:
            row = conn.execute("SELECT result_json FROM floorplan_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
            return json.loads(row[0]) if row else None


init_db()
