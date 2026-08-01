"""SQLite persistence layer for Interview Sessions."""

import sqlite3

from competence_engine.schemas.interview import InterviewSession


class SQLiteSessionStore:
    """Lightweight SQLite persistence store for interview sessions."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = None
        if db_path == ":memory:":
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interview_sessions (
                    session_id TEXT PRIMARY KEY,
                    framework_id TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_turn INTEGER NOT NULL,
                    questions_asked INTEGER NOT NULL,
                    question_budget INTEGER NOT NULL,
                    completion_reason TEXT,
                    data JSON NOT NULL
                )
                """
            )
            conn.commit()

    def save_session(self, session: InterviewSession) -> None:
        session_json = session.model_dump_json()
        reason_val = session.completion_reason.value if session.completion_reason else None
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO interview_sessions (
                    session_id, framework_id, participant_id, status,
                    current_turn, questions_asked, question_budget, completion_reason, data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    status=excluded.status,
                    current_turn=excluded.current_turn,
                    questions_asked=excluded.questions_asked,
                    completion_reason=excluded.completion_reason,
                    data=excluded.data
                """,
                (
                    session.session_id,
                    session.framework_id,
                    session.participant_id,
                    session.status.value,
                    session.current_turn,
                    session.questions_asked,
                    session.question_budget,
                    reason_val,
                    session.session_json if hasattr(session, "session_json") else session_json,
                ),
            )
            conn.commit()

    def get_session(self, session_id: str) -> InterviewSession | None:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT data FROM interview_sessions WHERE session_id = ?",
                (session_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return InterviewSession.model_validate_json(row["data"])

    def delete_session(self, session_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM interview_sessions WHERE session_id = ?",
                (session_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def list_sessions(self) -> list[InterviewSession]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT data FROM interview_sessions")
            rows = cursor.fetchall()
            return [InterviewSession.model_validate_json(row["data"]) for row in rows]
