import sqlite3 
from config import DB_PATH 

SCHEMA = """
CREATE TABLE IF NOT EXISTS offers (
    id TEXT PRIMARY KEY,
    source TEXT,
    raw_text TEXT,
    offer_json TEXT,
    match_json TEXT,
    llm_score INTEGER,
    ml_score REAL,
    label INTEGER, -- 1 = interesting, 0 = not interesting, NULL = no rating
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn

def exists(conn, offer_id: str) -> bool:
    return conn.execute("SELECT 1 FROM offers WHERE id = ?", (offer_id,)).fetchone() is not None

def save(conn, raw, offer, match) -> None:
    conn.execute(
        "INSERT INTO offers (id, source, raw_text, offer_json, match_json, llm_score) " "VALUES (?, ?, ?, ?, ?, ?)",
        (raw.id, raw.source, raw.text, offer.model_dump_json(), match.model_dump_json(), match.score),
    )
    conn.commit()

def all_offers(conn):
    return conn.execute("SELECT * FROM offers ORDER BY llm_score DESC").fetchall()

def unrated(conn):
    return conn.execute("SELECT * FROM offers WHERE label IS NULL ORDER BY llm_score DESC").fetchall()

def labeled(conn):
    return conn.execute("SELECT * FROM offers WHERE label IS NOT NULL").fetchall()

def set_label(conn, offer_id: str, label: int) -> None:
    conn.execute("UPDATE offers SET label = ? WHERE id = ?", (label, offer_id))
    conn.commit()

def set_ml_score(conn, offer_id: str, score: float) -> None:
    conn.execute("UPDATE offers SET ml_score = ? WHERE id = ?", (score, offer_id))
    conn.commit()