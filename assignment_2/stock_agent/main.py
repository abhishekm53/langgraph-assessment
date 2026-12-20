from components.state import StockAgentState
from graph import stock_agent


def main() -> None:
    ticker = input("Enter stock ticker symbol (e.g., AAPL, MSFT): ").strip()
    if not ticker:
        ticker = "AAPL"

    initial_state = StockAgentState(
        ticker=ticker,
        stock_data=None,
        indicators=None,
        recommendation=None,
        rationale=None,
        report=None,
        error=None,
    )

    final_state = stock_agent.invoke(initial_state)
    print("\n" + final_state["report"])


if __name__ == "__main__":
    main()
