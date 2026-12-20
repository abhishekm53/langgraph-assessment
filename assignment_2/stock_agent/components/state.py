from typing import Any, Dict, List, Optional, TypedDict


class StockAgentState(TypedDict):
    """State schema for the Stock Analysis Agent."""

    ticker: str
    stock_data: Optional[Dict[str, Any]]
    indicators: Optional[Dict[str, float]]
    recommendation: Optional[str]
    rationale: Optional[List[str]]
    report: Optional[str]
    error: Optional[str]
