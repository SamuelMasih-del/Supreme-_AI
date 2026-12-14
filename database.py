
import os
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager


# -------------------------
# DATABASE CONFIGURATION
# -------------------------

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = Path(
    os.getenv(
        "SUPREME_DATABASE_PATH",
        str(BASE_DIR / "supreme_ai.db")
    )
).expanduser().resolve()


# -------------------------
# DATABASE CONNECTION
# -------------------------

@contextmanager
def get_connection():
    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def _dict(row):
    return dict(row) if row else None


# -------------------------
# DATABASE INITIALIZATION
# -------------------------

def initialize_database():

    with get_connection() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash BLOB NOT NULL,
                password_salt BLOB NOT NULL,
                password_iterations INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1
                    CHECK(is_active IN (0, 1)),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                revoked_at TEXT,
                FOREIGN KEY(user_id)
                    REFERENCES users(user_id)
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New Chat',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                user_id TEXT NOT NULL,
                FOREIGN KEY(user_id)
                    REFERENCES users(user_id)
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(session_id)
                    REFERENCES chat_sessions(session_id)
                    ON DELETE CASCADE
            )
        """)

        # Compatibility for an older database that lacks user_id.
        # This does NOT make an existing nullable column NOT NULL.
        columns = {
            row["name"]
            for row in db.execute(
                "PRAGMA table_info(chat_sessions)"
            ).fetchall()
        }

        if "user_id" not in columns:
            db.execute("""
                ALTER TABLE chat_sessions
                ADD COLUMN user_id TEXT
            """)

        # Application indexes
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_session
            ON chat_messages(session_id, id)
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_updated
            ON chat_sessions(updated_at)
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_user
            ON chat_sessions(user_id, updated_at)
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_auth_user
            ON auth_sessions(user_id)
        """)


# -------------------------
# USER ACCOUNT FUNCTIONS
# -------------------------

def create_user(
    email,
    password_hash,
    password_salt,
    password_iterations
):

    email = email.strip().lower()
    user_id = str(uuid.uuid4())

    with get_connection() as db:

        db.execute("""
            INSERT INTO users (
                user_id,
                email,
                password_hash,
                password_salt,
                password_iterations,
                is_active
            )
            VALUES (?, ?, ?, ?, ?, 1)
        """, (
            user_id,
            email,
            password_hash,
            password_salt,
            password_iterations
        ))

    return get_user_by_id(user_id)


def get_user_by_email(email):

    with get_connection() as db:

        row = db.execute("""
            SELECT *
            FROM users
            WHERE email = ?
            LIMIT 1
        """, (
            email.strip().lower(),
        )).fetchone()

    return _dict(row)


def get_user_by_id(user_id):

    with get_connection() as db:

        row = db.execute("""
            SELECT
                user_id,
                email,
                is_active,
                created_at
            FROM users
            WHERE user_id = ?
            LIMIT 1
        """, (
            user_id,
        )).fetchone()

    return _dict(row)


# -------------------------
# AUTHENTICATION SESSIONS
# -------------------------

def create_auth_session(
    token_hash,
    user_id,
    expires_at
):

    with get_connection() as db:

        db.execute("""
            INSERT INTO auth_sessions (
                token_hash,
                user_id,
                expires_at
            )
            VALUES (?, ?, ?)
        """, (
            token_hash,
            user_id,
            expires_at
        ))


def get_auth_session(
    token_hash,
    current_time
):

    with get_connection() as db:

        row = db.execute("""
            SELECT
                a.token_hash,
                a.user_id,
                a.expires_at,
                a.revoked_at,
                u.email,
                u.is_active
            FROM auth_sessions a
            JOIN users u
                ON u.user_id = a.user_id
            WHERE a.token_hash = ?
              AND a.revoked_at IS NULL
              AND a.expires_at > ?
              AND u.is_active = 1
            LIMIT 1
        """, (
            token_hash,
            current_time
        )).fetchone()

    return _dict(row)


def revoke_auth_session(token_hash):

    with get_connection() as db:

        cursor = db.execute("""
            UPDATE auth_sessions
            SET revoked_at = CURRENT_TIMESTAMP
            WHERE token_hash = ?
              AND revoked_at IS NULL
        """, (
            token_hash,
        ))

    return cursor.rowcount > 0


# -------------------------
# USER-OWNED CHAT FUNCTIONS
# -------------------------

def create_session(
    user_id,
    title="New Chat"
):

    session_id = str(uuid.uuid4())

    with get_connection() as db:

        db.execute("""
            INSERT INTO chat_sessions (
                session_id,
                title,
                user_id
            )
            VALUES (?, ?, ?)
        """, (
            session_id,
            title,
            user_id
        ))

    return session_id


def get_session(
    session_id,
    user_id
):

    with get_connection() as db:

        row = db.execute("""
            SELECT *
            FROM chat_sessions
            WHERE session_id = ?
              AND user_id = ?
            LIMIT 1
        """, (
            session_id,
            user_id
        )).fetchone()

    return _dict(row)


def list_sessions(user_id):

    with get_connection() as db:

        rows = db.execute("""
            SELECT
                session_id,
                title,
                created_at,
                updated_at
            FROM chat_sessions
            WHERE user_id = ?
            ORDER BY updated_at DESC
        """, (
            user_id,
        )).fetchall()

    return [dict(row) for row in rows]


def save_messages(
    session_id,
    user_id,
    messages
):

    with get_connection() as db:

        owned = db.execute("""
            SELECT 1
            FROM chat_sessions
            WHERE session_id = ?
              AND user_id = ?
        """, (
            session_id,
            user_id
        )).fetchone()

        if not owned:
            raise ValueError("Chat session not found.")

        for message in messages:

            role = message["role"]
            content = message["content"]

            if role not in ("user", "assistant"):
                raise ValueError("Invalid message role.")

            db.execute("""
                INSERT INTO chat_messages (
                    session_id,
                    role,
                    content
                )
                VALUES (?, ?, ?)
            """, (
                session_id,
                role,
                content
            ))

        db.execute("""
            UPDATE chat_sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
              AND user_id = ?
        """, (
            session_id,
            user_id
        ))


def get_chat_history(
    session_id,
    user_id,
    limit=20
):

    with get_connection() as db:

        owned = db.execute("""
            SELECT 1
            FROM chat_sessions
            WHERE session_id = ?
              AND user_id = ?
        """, (
            session_id,
            user_id
        )).fetchone()

        if not owned:
            return []

        rows = db.execute("""
            SELECT
                role,
                content,
                created_at
            FROM (
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
        """, (
            session_id,
            limit
        )).fetchall()

    return [dict(row) for row in rows]


def delete_chat_history(
    session_id,
    user_id
):

    with get_connection() as db:

        cursor = db.execute("""
            DELETE FROM chat_sessions
            WHERE session_id = ?
              AND user_id = ?
        """, (
            session_id,
            user_id
        ))

    return cursor.rowcount > 0


# -------------------------
# DATABASE STATUS
# -------------------------

def get_session_count():

    with get_connection() as db:

        row = db.execute("""
            SELECT COUNT(*) AS total
            FROM chat_sessions
        """).fetchone()

    return row["total"]


def get_user_session_count(user_id):

    with get_connection() as db:

        row = db.execute("""
            SELECT COUNT(*) AS total
            FROM chat_sessions
            WHERE user_id = ?
        """, (
            user_id,
        )).fetchone()

    return row["total"]


def get_message_count():

    with get_connection() as db:

        row = db.execute("""
            SELECT COUNT(*) AS total
            FROM chat_messages
        """).fetchone()

    return row["total"]

