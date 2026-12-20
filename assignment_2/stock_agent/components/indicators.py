from typing import List, Tuple
import pandas as pd


def calculate_sma(closes: pd.Series, window: int) -> float:
    """Return the latest Simple Moving Average for the given window."""
    if window <= 0:
        raise ValueError("SMA window must be positive")
    if len(closes) < window:
        raise ValueError(f"Need at least {window} closing prices for SMA-{window}, got {len(closes)}")
    return float(closes.rolling(window=window).mean().iloc[-1])


def calculate_rsi(closes: pd.Series, period: int = 14) -> float:
    """Return the latest Wilder-smoothed Relative Strength Index (0-100)."""
    if period <= 0:
        raise ValueError("RSI period must be positive")
    if len(closes) < period + 1:
        raise ValueError(f"Need at least {period + 1} closing prices for RSI-{period}, got {len(closes)}")

    delta = closes.diff().dropna()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = float(gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().iloc[-1])
    avg_loss = float(losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().iloc[-1])

    if avg_loss == 0.0:
        return 50.0 if avg_gain == 0.0 else 100.0

    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def get_recommendation(
    price: float,
    sma_10: float,
    sma_20: float,
    rsi_14: float,
) -> Tuple[str, List[str]]:
    """Return (BUY|HOLD|SELL, rationale bullets) from SMA-10, SMA-20, and RSI-14."""
    # shortcut: standard RSI 30/70 + SMA10/20 trend rule; adjust thresholds here if your rubric differs.
    reasons: List[str] = []

    if rsi_14 >= 70.0:
        reasons.append(f"RSI-14 ({rsi_14:.1f}) is in overbought territory (>= 70)")
        if sma_10 < sma_20:
            reasons.append("SMA-10 is below SMA-20, reinforcing downward pressure")
        return "SELL", reasons

    if rsi_14 <= 30.0:
        reasons.append(f"RSI-14 ({rsi_14:.1f}) is in oversold territory (<= 30)")
        if sma_10 > sma_20:
            reasons.append("SMA-10 is above SMA-20, supporting a rebound")
        return "BUY", reasons

    if price > sma_10 > sma_20:
        reasons.append(f"Price ({price:.2f}) > SMA-10 ({sma_10:.2f}) > SMA-20 ({sma_20:.2f}) signals bullish trend")
        reasons.append(f"RSI-14 ({rsi_14:.1f}) is neutral with room to move higher")
        return "BUY", reasons

    if price < sma_10 < sma_20:
        reasons.append(f"Price ({price:.2f}) < SMA-10 ({sma_10:.2f}) < SMA-20 ({sma_20:.2f}) signals bearish trend")
        reasons.append(f"RSI-14 ({rsi_14:.1f}) is not yet oversold")
        return "SELL", reasons

    reasons.append(
        f"Mixed signals: Price ({price:.2f}), SMA-10 ({sma_10:.2f}), SMA-20 ({sma_20:.2f}) are not aligned"
    )
    reasons.append(f"RSI-14 ({rsi_14:.1f}) is in neutral range (30-70)")
    return "HOLD", reasons
