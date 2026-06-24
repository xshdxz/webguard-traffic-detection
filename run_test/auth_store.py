import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "users.db"


def _get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                is_active INTEGER NOT NULL DEFAULT 1
            )
            """
        )


def get_user_by_username(username: str):
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, password_hash, created_at, is_active
            FROM users
            WHERE username = ?
            """,
            (username,),
        ).fetchone()
        return dict(row) if row else None


def username_exists(username: str) -> bool:
    return get_user_by_username(username) is not None


def create_user(username: str, password_hash: str):
    try:
        with _get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, is_active)
                VALUES (?, ?, 1)
                """,
                (username, password_hash),
            )
    except sqlite3.IntegrityError:
        return None

    return get_user_by_username(username)

