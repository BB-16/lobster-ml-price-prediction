"""Preprocessing functions for trading-hour filtering and event-to-snapshot resampling."""

from __future__ import annotations

import pandas as pd


def filter_trading_hours(
    frame: pd.DataFrame,
    time_column: str,
    start_seconds: float,
    end_seconds: float,
) -> pd.DataFrame:
    """Filter a DataFrame to only include trading hours."""
    mask = frame[time_column].between(start_seconds, end_seconds) # between()用来筛选出在[start_seconds, end_seconds]之间的数据
    return frame.loc[mask].reset_index(drop=True) # loc用来筛选出在[start_seconds, end_seconds]之间的数据；reset_index()用来重置索引


def resample_snapshots(frame:pd.DataFrame,time_column:str,frequency:str)->pd.DataFrame:
    indexed = frame.copy()
    indexed['timestamp']=pd.to_datetime(indexed[time_column],unit='s')
    indexed.set_index('timestamp',inplace=True)
    resample = indexed.resample(frequency).last().ffill().reset_index(drop=True)
    return resample