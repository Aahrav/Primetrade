"""Data loader for the MLOps Batch Pipeline."""

import os

import pandas as pd


def load_data(input_path: str) -> pd.DataFrame:
    """Load and validate a CSV file for pipeline processing.

    Parameters
    ----------
    input_path : str
        Path to the CSV file to load.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame containing at least a "close" column.

    Raises
    ------
    FileNotFoundError
        If the file at *input_path* does not exist.
    ValueError
        If the file contains zero rows ("Empty data file") or if the
        required "close" column is absent ("Missing 'close' column").
    pd.errors.ParserError
        If the file cannot be parsed as valid CSV.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # pd.read_csv raises pd.errors.ParserError for corrupt/invalid CSV
    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Empty data file")

    if "close" not in df.columns:
        raise ValueError("Missing 'close' column")

    return df
