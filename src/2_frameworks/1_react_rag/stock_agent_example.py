"""Example: Use the StockDataAgent to fetch and store stock data in SQLite."""

import os
import sys
sys.path.insert(0, '/home/coder/agent-bootcamp')
from stock_data_agent import StockDataAgent

# Get API key from environment
TD_API_KEY = "92839a2289e549f185cb5e5e89611587"

if not TD_API_KEY:
    print("Error: TD_API_KEY environment variable not set")
    exit(1)

# Create agent
agent = StockDataAgent(api_key=TD_API_KEY)

# Fetch and store data for multiple symbols
symbols = ["AAPL", "GOOGL", "MSFT"]
for symbol in symbols:
    print(f"\n📊 Fetching {symbol}...")
    agent.fetch_and_store_price(symbol)
    agent.fetch_and_store_timeseries(symbol, interval="1day", outputsize=10)

# Retrieve and display stored data
print("\n📈 Stored Symbols:")
for symbol in agent.get_all_stored_symbols():
    print(f"  - {symbol}")
    prices = agent.get_historical_prices(symbol, limit=3)
    if not prices.empty:
        print(f"    Latest prices: {prices[['price', 'open', 'close']].to_dict(orient='records')}")

# Cleanup
agent.close()
print("\n✓ Done!")
