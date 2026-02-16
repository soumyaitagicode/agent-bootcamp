"""SQLite database client for agent applications."""

import sqlite3
import os
from pathlib import Path
from typing import Any, List, Dict, Optional


class SQLiteClient:
    """Simple SQLite client for data persistence."""

    def __init__(self, db_path: str = "/data/agent.db"):
        """Initialize SQLite client.

        Args:
            db_path: Path to SQLite database file (default: /data/agent.db for e2b)
        """
        self.db_path = db_path
        # Create parent directory if it doesn't exist
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn: Optional[sqlite3.Connection] = None

    def connect(self) -> None:
        """Connect to the database."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        """Close the database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def execute(self, query: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute a query.

        Args:
            query: SQL query string
            params: Query parameters

        Returns:
            Cursor with query results
        """
        if not self.conn:
            self.connect()
        return self.conn.execute(query, params)

    def commit(self) -> None:
        """Commit pending transactions."""
        if self.conn:
            self.conn.commit()

    def create_table(self, table_name: str, schema: Dict[str, str]) -> None:
        """Create a table.

        Args:
            table_name: Name of table to create
            schema: Dict of {column_name: column_type} e.g., {"id": "INTEGER PRIMARY KEY", "name": "TEXT"}
        """
        columns = ", ".join([f"{k} {v}" for k, v in schema.items()])
        query = f"CREATE TABLE IF NOT EXISTS {table_name} ({columns})"
        self.execute(query)
        self.commit()

    def insert(self, table_name: str, data: Dict[str, Any]) -> None:
        """Insert a row.

        Args:
            table_name: Name of table
            data: Dict of {column: value}
        """
        cols = ", ".join(data.keys())
        placeholders = ", ".join(["?"] * len(data))
        query = f"INSERT INTO {table_name} ({cols}) VALUES ({placeholders})"
        self.execute(query, tuple(data.values()))
        self.commit()

    def select(self, table_name: str, where: str = "", params: tuple = ()) -> List[Dict]:
        """Select rows from a table.

        Args:
            table_name: Name of table
            where: Optional WHERE clause (e.g., "id = ?")
            params: Parameters for WHERE clause

        Returns:
            List of dicts
        """
        query = f"SELECT * FROM {table_name}"
        if where:
            query += f" WHERE {where}"
        cursor = self.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

    def update(self, table_name: str, data: Dict[str, Any], where: str, params: tuple) -> None:
        """Update rows.

        Args:
            table_name: Name of table
            data: Dict of {column: new_value}
            where: WHERE clause
            params: Parameters for WHERE clause
        """
        set_clause = ", ".join([f"{k} = ?" for k in data.keys()])
        query = f"UPDATE {table_name} SET {set_clause} WHERE {where}"
        all_params = tuple(data.values()) + params
        self.execute(query, all_params)
        self.commit()

    def delete(self, table_name: str, where: str, params: tuple = ()) -> None:
        """Delete rows.

        Args:
            table_name: Name of table
            where: WHERE clause
            params: Parameters for WHERE clause
        """
        query = f"DELETE FROM {table_name} WHERE {where}"
        self.execute(query, params)
        self.commit()

    def __enter__(self):
        """Context manager support."""
        self.connect()
        return self

    def __exit__(self, *args):
        """Context manager cleanup."""
        self.close()
