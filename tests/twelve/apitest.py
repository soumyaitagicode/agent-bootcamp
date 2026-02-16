from twelvedata import TDClient
import pandas as pd

# Initialize client
td = TDClient(apikey="92839a2289e549f185cb5e5e89611587")
#E2B- API- 
# Get time series data
ts = td.time_series(
    symbol="AAPL",
    interval="1day",
    outputsize=100
).as_pandas()

# Get real-time quote
quote = td.price(symbol="AAPL").as_json()
print(quote)