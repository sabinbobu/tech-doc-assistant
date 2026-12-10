"""
Daily question budget for a public deployment.

SQLite rather than a counter in memory or a JSON file: every browser session
runs in its own thread, and the increment has to be atomic across them (and
across processes) and survive a restart.
"""

import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def try_consume(path: Path, limit: int, day: str | None = None) -> bool:
    """
    Take one question from today's budget. False means do not call any API.

    limit <= 0 disables the budget. An unreadable counter refuses the question:
    this guards a bill, so it fails closed instead of degrading to unlimited.
    """
    if limit <= 0:
        return True
    day = day or datetime.now(UTC).date().isoformat()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=10)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, used INTEGER NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO usage VALUES (?, 0)", (day,))
            # Check and increment in one statement, so two sessions cannot
            # both take the last question.
            cursor = db.execute(
                "UPDATE usage SET used = used + 1 WHERE day = ? AND used < ?", (day, limit)
            )
            return cursor.rowcount == 1
    except (OSError, sqlite3.Error):
        logger.exception("Question budget unavailable; refusing the question")
        return False
