import numpy as np
import pandas as pd

np.random.seed(42)
n_rows = 10000
close_prices = 100 + np.cumsum(np.random.randn(n_rows) * 0.5)
volume = np.random.randint(100000, 1000000, n_rows)

df = pd.DataFrame({
    'open': close_prices + np.random.randn(n_rows) * 0.1,
    'high': close_prices + np.abs(np.random.randn(n_rows) * 0.2),
    'low': close_prices - np.abs(np.random.randn(n_rows) * 0.2),
    'close': close_prices,
    'volume': volume
})
df.to_csv('data.csv', index=False)

print(f"Generated data.csv with {len(df)} rows and columns: {list(df.columns)}")
