import pandas as pd
import yfinance as yf

from components.indicators import calculate_rsi, calculate_sma, get_recommendation
from components.state import StockAgentState

LOOKBACK_PERIOD = "60d"
MIN_TRADING_DAYS = 20


def fetch_stock_data(state: StockAgentState) -> StockAgentState:
    """Fetch 60 days of daily OHLCV history for the ticker via yfinance."""
    ticker = (state.get("ticker") or "").strip().upper()
    if not ticker:
        return {**state, "ticker": "", "error": "Ticker symbol cannot be empty."}

    try:
        # Single history call avoids flaky extra requests to ticker.info.
        history = yf.Ticker(ticker).history(period=LOOKBACK_PERIOD, interval="1d")
    except Exception as exc:
        return {**state, "ticker": ticker, "error": f"Network or API error fetching '{ticker}': {exc}"}

    if history is None or history.empty:
        return {
            **state,
            "ticker": ticker,
            "error": f"No historical data found for ticker '{ticker}'. Please verify the symbol.",
        }

    history = history.dropna(subset=["Close"])
    if len(history) < MIN_TRADING_DAYS:
        return {
            **state,
            "ticker": ticker,
            "error": f"Insufficient history for '{ticker}': need {MIN_TRADING_DAYS} trading days, got {len(history)}.",
        }

    stock_data = {
        "dates": [d.strftime("%Y-%m-%d") for d in history.index],
        "close": [float(v) for v in history["Close"].tolist()],
        "high": [float(v) for v in history["High"].tolist()],
        "low": [float(v) for v in history["Low"].tolist()],
        "volume": [int(v) for v in history["Volume"].fillna(0).tolist()],
    }
    return {**state, "ticker": ticker, "stock_data": stock_data, "error": None}


def calculate_indicators(state: StockAgentState) -> StockAgentState:
    """Compute SMA-10, SMA-20, RSI-14, and basic summary statistics."""
    data = state.get("stock_data")
    if not data:
        return {**state, "error": "No stock data available to calculate indicators."}

    try:
        closes = pd.Series(data["close"], dtype=float)
        current_price = float(closes.iloc[-1])
        prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else current_price
        daily_change_pct = ((current_price - prev_close) / prev_close * 100.0) if prev_close else 0.0

        indicators = {
            "current_price": current_price,
            "prev_close": prev_close,
            "daily_change_pct": daily_change_pct,
            "sma_10": calculate_sma(closes, 10),
            "sma_20": calculate_sma(closes, 20),
            "rsi_14": calculate_rsi(closes, 14),
            "period_high": max(data["high"]),
            "period_low": min(data["low"]),
            "latest_volume": float(data["volume"][-1]),
            "avg_volume": float(sum(data["volume"]) / len(data["volume"])),
            "trading_days": float(len(closes)),
        }
        return {**state, "indicators": indicators}
    except Exception as exc:
        return {**state, "error": f"Failed to calculate indicators: {exc}"}


def generate_recommendation(state: StockAgentState) -> StockAgentState:
    """Produce BUY/HOLD/SELL signal and rationale from computed indicators."""
    ind = state.get("indicators")
    if not ind:
        return {**state, "error": "Indicators not available for recommendation."}

    rec, rationale = get_recommendation(
        price=ind["current_price"],
        sma_10=ind["sma_10"],
        sma_20=ind["sma_20"],
        rsi_14=ind["rsi_14"],
    )
    return {**state, "recommendation": rec, "rationale": rationale}


def format_report(state: StockAgentState) -> StockAgentState:
    """Render the final formatted analysis or error report."""
    ticker = state.get("ticker") or "UNKNOWN"
    sep = "=" * 60

    if state.get("error"):
        report = "\n".join([
            sep,
            f"STOCK ANALYSIS REPORT - {ticker}",
            sep,
            f"Error: {state['error']}",
            sep,
        ])
        return {**state, "report": report}

    data = state["stock_data"]
    ind = state["indicators"]
    rec = state["recommendation"]
    rationale = state["rationale"] or []

    rsi_val = ind["rsi_14"]
    rsi_label = "Overbought" if rsi_val >= 70 else "Oversold" if rsi_val <= 30 else "Neutral"
    trend_label = "Bullish" if ind["sma_10"] > ind["sma_20"] else "Bearish" if ind["sma_10"] < ind["sma_20"] else "Flat"
    sign = "+" if ind["daily_change_pct"] >= 0 else ""

    lines = [
        sep,
        f"STOCK ANALYSIS REPORT - {ticker}",
        sep,
        f"Period:          {data['dates'][0]} to {data['dates'][-1]} ({int(ind['trading_days'])} trading days)",
        f"Current Price:   {ind['current_price']:.2f} ({sign}{ind['daily_change_pct']:.2f}% vs prev close)",
        f"60d High / Low:  {ind['period_high']:.2f} / {ind['period_low']:.2f}",
        f"Latest Volume:   {int(ind['latest_volume']):,} (Avg: {int(ind['avg_volume']):,})",
        "-" * 60,
        "TECHNICAL INDICATORS",
        f"  SMA-10:        {ind['sma_10']:.2f}",
        f"  SMA-20:        {ind['sma_20']:.2f}  (Trend: {trend_label})",
        f"  RSI-14:        {rsi_val:.2f}  ({rsi_label})",
        "-" * 60,
        f"RECOMMENDATION:  {rec}",
        "Rationale:",
        *[f"  - {r}" for r in rationale],
        sep,
        "Note: Educational technical analysis only; not financial advice.",
    ]
    return {**state, "report": "\n".join(lines)}
