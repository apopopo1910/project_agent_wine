
import sqlite3
import csv
from pathlib import Path

# Database configuration
DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "restaurant.db" # location of the database 

# Database schema
SCHEMA = """
CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT,
    delivery_days INTEGER CHECK (delivery_days >= 0)
);

CREATE TABLE IF NOT EXISTS wines (
    wine_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    producer TEXT,
    country TEXT,
    region TEXT,
    appellation TEXT,
    vintage INTEGER,
    color TEXT NOT NULL,
    grape_variety TEXT,
    body TEXT,
    acidity TEXT,
    tannins TEXT,
    sweetness TEXT,
    aromas TEXT,
    purchase_price REAL NOT NULL CHECK (purchase_price >= 0),
    selling_price REAL NOT NULL CHECK (selling_price >= 0),
    stock_quantity INTEGER NOT NULL CHECK (stock_quantity >= 0),
    min_stock INTEGER NOT NULL CHECK (min_stock >= 0),
    target_stock INTEGER NOT NULL CHECK (target_stock >= min_stock),
    drinking_window_start INTEGER,
    drinking_window_end INTEGER,
    supplier_id INTEGER NOT NULL REFERENCES suppliers(supplier_id),
    CHECK (drinking_window_end >= drinking_window_start)
);

CREATE TABLE IF NOT EXISTS dishes (
    dish_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    ingredients TEXT,
    sauce TEXT,
    flavor_profile TEXT
);

CREATE TABLE IF NOT EXISTS purchase_orders (
    order_id INTEGER PRIMARY KEY,
    supplier_id INTEGER NOT NULL REFERENCES suppliers(supplier_id),
    created_at TEXT NOT NULL,
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    status TEXT NOT NULL DEFAULT 'draft',
    approval_required INTEGER NOT NULL DEFAULT 0
        CHECK (approval_required IN (0, 1)),
    approved_by TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES purchase_orders(order_id),
    wine_id INTEGER NOT NULL REFERENCES wines(wine_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_cost REAL NOT NULL CHECK (unit_cost >= 0)
);

CREATE TABLE IF NOT EXISTS task_state (
    task_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    skill TEXT,
    status TEXT NOT NULL,
    request TEXT NOT NULL,
    context_json TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

# Import order respects foreign key dependencies
TABLES = [
    "suppliers",
    "wines",
    "dishes",
    "purchase_orders",
    "order_items",
    "task_state"
]


def import_csv(conn, table):
    file_path = DATA_DIR / f"{table}.csv"

    with file_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames

        # Validate CSV columns
        expected = [
            row[1]
            for row in conn.execute(f"PRAGMA table_info({table})")
        ]

        if columns != expected:
            raise ValueError(f"Unexpected columns in {file_path.name}")

        placeholders = ", ".join(["?"] * len(columns))

        query = f"""
            INSERT INTO {table} ({', '.join(columns)})
            VALUES ({placeholders})
        """

        rows = [
            tuple(
                row[col] if row[col] != "" else None
                for col in columns
            )
            for row in reader
        ]

        conn.executemany(query, rows)

        return len(rows)


def main():

    # Prevent accidental loss of existing data
    if DB_PATH.exists():
        print(f"Database already exists: {DB_PATH}")
        print("No data modified.")
        return

    conn = sqlite3.connect(DB_PATH)

    try:
        conn.execute("PRAGMA foreign_keys = ON")

        # Create tables
        conn.executescript(SCHEMA)

        # Import data
        with conn:
            for table in TABLES:
                count = import_csv(conn, table)
                print(f"{table}: {count} rows imported")

            # Check foreign key integrity
            if conn.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Foreign key integrity check failed")

        print(f"Database created: {DB_PATH}")

    except Exception:
        conn.close()
        DB_PATH.unlink(missing_ok=True)
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    main()
