import sqlite3
from contextlib import contextmanager


class InventoryDatabase:
    def __init__(self, path):
        self.path = str(path)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS products (
                    barcode TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    quantity INTEGER NOT NULL DEFAULT 0 CHECK (quantity >= 0),
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def add_product(self, barcode, name=""):
        barcode = barcode.strip()
        if not barcode:
            raise ValueError("Čiarový kód nesmie byť prázdny")
        name = name.strip()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO products (barcode, name, quantity)
                VALUES (?, ?, 1)
                ON CONFLICT(barcode) DO UPDATE SET
                    name = CASE
                        WHEN excluded.name <> '' THEN excluded.name
                        ELSE products.name
                    END,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (barcode, name),
            )

    def adjust_quantity(self, barcode, amount):
        barcode = barcode.strip()
        if amount == 0:
            return "missing" if not barcode else "unchanged"
        with self._connect() as connection:
            row = connection.execute(
                "SELECT quantity FROM products WHERE barcode = ?",
                (barcode,),
            ).fetchone()
            if row is None:
                return "missing"

            quantity = max(0, row[0] + amount)
            if quantity == 0:
                connection.execute(
                    "DELETE FROM products WHERE barcode = ?",
                    (barcode,),
                )
                return "deleted"
            connection.execute(
                """
                UPDATE products
                SET quantity = ?, updated_at = CURRENT_TIMESTAMP
                WHERE barcode = ?
                """,
                (quantity, barcode),
            )
            return "adjusted"

    def list_products(self):
        with self._connect() as connection:
            return connection.execute(
                """
                SELECT barcode, name, quantity, updated_at
                FROM products ORDER BY updated_at DESC, barcode
                """
            ).fetchall()
