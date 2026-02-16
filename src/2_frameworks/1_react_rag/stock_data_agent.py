"""Stock data agent using SQLite for persistence."""

from twelvedata import TDClient
import sys
import os
# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))
from src.utils.sqlite_client import SQLiteClient
import pandas as pd
from typing import Optional


class StockDataAgent:
    """Agent to fetch and store stock market data using SQLite."""

    def __init__(self, api_key: str, db_path: str = "/data/stocks.db"):
        """Initialize the agent.

        Args:
            api_key: Twelvedata API key
            db_path: Path to SQLite database
        """
        self.client = TDClient(apikey=api_key)
        self.db = SQLiteClient(db_path=db_path)
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        self.db.create_table(
            "stock_prices",
            {
                "id": "INTEGER PRIMARY KEY AUTOINCREMENT",
                "symbol": "TEXT NOT NULL",
                "timestamp": "TIMESTAMP DEFAULT CURRENT_TIMESTAMP",
                "price": "REAL",
                "open": "REAL",
                "high": "REAL",
                "low": "REAL",
                "close": "REAL",
                "volume": "INTEGER",
            },
        )

    def fetch_and_store_timeseries(self, symbol: str, interval: str = "1day", outputsize: int = 100) -> None:
        """Fetch time series data and store in SQLite.

        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            interval: Time interval (e.g., '1day', '1hour')
            outputsize: Number of data points to fetch
        """
        try:
            ts_data = self.client.time_series(
                symbol=symbol,
                interval=interval,
                outputsize=outputsize,
            ).as_pandas()

            # Insert each row into the database
            for _, row in ts_data.iterrows():
                self.db.insert(
                    "stock_prices",
                    {
                        "symbol": symbol,
                        "price": float(row.get("close", 0)),
                        "open": float(row.get("open", 0)),
                        "high": float(row.get("high", 0)),
                        "low": float(row.get("low", 0)),
                        "close": float(row.get("close", 0)),
                        "volume": int(row.get("volume", 0)),
                    },
                )
            print(f"✓ Stored {len(ts_data)} records for {symbol}")
        except Exception as e:
            print(f"✗ Error fetching data for {symbol}: {e}")

    def fetch_and_store_price(self, symbol: str) -> Optional[dict]:
        """Fetch current price and store in SQLite.

        Args:
            symbol: Stock symbol

        Returns:
            Quote dict or None on error
        """
        try:
            quote = self.client.price(symbol=symbol).as_json()
            self.db.insert(
                "stock_prices",
                {
                    "symbol": symbol,
                    "price": float(quote.get("price", 0)),
                    "open": float(quote.get("open", 0)),
                    "high": float(quote.get("high", 0)),
                    "low": float(quote.get("low", 0)),
                    "close": float(quote.get("close", 0)),
                    "volume": int(quote.get("volume", 0)),
                },
            )
            print(f"✓ Stored price for {symbol}: ${quote.get('price')}")
            return quote
        except Exception as e:
            print(f"✗ Error fetching price for {symbol}: {e}")
            return None

    def get_historical_prices(self, symbol: str, limit: int = 10) -> pd.DataFrame:
        """Retrieve stored prices for a symbol.

        Args:
            symbol: Stock symbol
            limit: Max number of records to return

        Returns:
            DataFrame of stored prices
        """
        rows = self.db.select("stock_prices", where="symbol = ?", params=(symbol,))
        df = pd.DataFrame(rows)
        return df.tail(limit) if len(df) > 0 else df

    def get_all_stored_symbols(self) -> list:
        """Get unique symbols stored in database.

        Returns:
            List of symbols
        """
        cursor = self.db.execute("SELECT DISTINCT symbol FROM stock_prices ORDER BY symbol")
        return [row[0] for row in cursor.fetchall()]

    def close(self) -> None:
        """Close database connection."""
        self.db.close()
