from langgraph.graph import END, START, StateGraph

from components.nodes import (
    calculate_indicators,
    fetch_stock_data,
    format_report,
    generate_recommendation,
)
from components.state import StockAgentState


def _route_on_error(state: StockAgentState) -> str:
    """Short-circuit straight to report formatting when an error is recorded."""
    return "error" if state.get("error") else "ok"


builder = StateGraph(StockAgentState)

builder.add_node("fetch_stock_data", fetch_stock_data)
builder.add_node("calculate_indicators", calculate_indicators)
builder.add_node("generate_recommendation", generate_recommendation)
builder.add_node("format_report", format_report)

builder.add_edge(START, "fetch_stock_data")
builder.add_conditional_edges(
    "fetch_stock_data",
    _route_on_error,
    {"ok": "calculate_indicators", "error": "format_report"},
)
builder.add_conditional_edges(
    "calculate_indicators",
    _route_on_error,
    {"ok": "generate_recommendation", "error": "format_report"},
)
builder.add_edge("generate_recommendation", "format_report")
builder.add_edge("format_report", END)

stock_agent = builder.compile()
