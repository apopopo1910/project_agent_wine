
import sqlite3
from pathlib import Path
from contextlib import closing

# Database configuration
DB_PATH = Path(__file__).resolve().parent / "restaurant.db"


def get_connection():
    """Create a connection to the SQLite database."""

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database not found. Run seed_database.py first."
        )

    conn = sqlite3.connect(DB_PATH, timeout=5)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def fetch_all(query: str, params: tuple = ()) -> list[dict]:
    """Execute a SELECT query and return all results."""

    with closing(get_connection()) as conn:

        cursor = conn.execute(query, params)

        return [dict(row) for row in cursor.fetchall()]


def fetch_one(query: str, params: tuple = ()) -> dict | None:
    """Execute a SELECT query and return one result."""

    with closing(get_connection()) as conn:

        cursor = conn.execute(query, params)
        row = cursor.fetchone()

        return dict(row) if row is not None else None


def execute_query(query: str, params: tuple = ()) -> int:
    """Execute an INSERT, UPDATE or DELETE query."""

    with closing(get_connection()) as conn:

        with conn:
            cursor = conn.execute(query, params)
            return cursor.rowcount


def test_connection():
    """Test database connectivity and display available tables."""

    try:
        tables = fetch_all("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
        """)

        print("Database connection successful!")
        print("\nAvailable tables:")

        for table in tables:
            print(f" - {table['name']}")

        wine_count = fetch_one("""
            SELECT COUNT(*) AS total
            FROM wines
        """)

        print(f"\nTotal wines: {wine_count['total']}")

    except (sqlite3.Error, FileNotFoundError) as error:
        print(f"Database connection failed: {error}")
        raise


if __name__ == "__main__":
    test_connection()
