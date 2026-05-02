"""Signal generator for the MLOps Batch Pipeline."""

import pandas as pd


def generate_signals(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compute rolling mean and generate binary trading signals.

    Args:
        df: DataFrame with a 'close' column.
        window: Rolling window size.

    Returns:
        DataFrame augmented with 'rolling_mean' and 'signal' columns.
        The first (window-1) rows will have NaN for both new columns.
    """
    df = df.copy()

    # Compute rolling mean; first (window-1) rows will be NaN
    df['rolling_mean'] = df['close'].rolling(window=window).mean()

    # Generate binary signal: 1 if close > rolling_mean, else 0
    df['signal'] = (df['close'] > df['rolling_mean']).astype(int)

    # Preserve NaN where rolling_mean is NaN (first window-1 rows)
    df.loc[df['rolling_mean'].isna(), 'signal'] = float('nan')

    return df
