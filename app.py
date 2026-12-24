import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from pandas.tseries.offsets import BDay
from model import train_lstm_model

st.set_page_config(page_title="StockPredict AI", page_icon="📈", layout="wide")

st.title("📈 StockPredict AI")
st.write("LSTM-based educational stock price forecasting for Indian and US equities.")

with st.sidebar:
    st.header("Stock settings")
    market = st.selectbox("Market", ["Indian Market", "US Market"])
    default_symbol = "RELIANCE" if market == "Indian Market" else "AAPL"
    symbol = st.text_input("Ticker symbol", value=default_symbol).strip().upper()
    period = st.selectbox("Historical data", ["1y", "2y", "5y"], index=1)
    lookback = st.selectbox("Previous trading sessions", [30, 60, 90], index=1)
    epochs = st.slider("Training epochs", 5, 50, 20)
    run = st.button("Train model & predict", type="primary", use_container_width=True)

def resolve_ticker(symbol: str, market: str) -> str:
    if not symbol:
        raise ValueError("Enter a ticker symbol.")
    if market == "Indian Market" and not (symbol.endswith(".NS") or symbol.endswith(".BO")):
        return f"{symbol}.NS"
    return symbol

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices(ticker: str, period: str) -> pd.Series:
    data = yf.download(
        ticker, period=period, interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if data.empty or "Close" not in data:
        raise ValueError("No data returned. Check the ticker and try again.")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna().astype(float)
    close.name = "Close"
    return close

if run:
    try:
        ticker = resolve_ticker(symbol, market)
        with st.spinner(f"Downloading {ticker} historical prices..."):
            prices = fetch_prices(ticker, period)

        if len(prices) < max(150, lookback + 30):
            st.error("Not enough historical observations. Choose a longer period or another stock.")
            st.stop()

        currency = "₹" if market == "Indian Market" else "$"
        st.success(f"Loaded {len(prices)} observations for {ticker}.")

        st.subheader("Historical closing price")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=prices.index, y=prices.values, name="Close", mode="lines"))
        fig.update_layout(template="plotly_white", height=380, xaxis_title="Date",
                          yaxis_title=f"Price ({currency})", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        with st.spinner("Training LSTM model. This can take a few minutes..."):
            result = train_lstm_model(prices.values, lookback=lookback, epochs=epochs)

        last_close = float(prices.iloc[-1])
        predicted = result["next_prediction"]
        change_pct = ((predicted - last_close) / last_close) * 100
        next_weekday = pd.Timestamp(prices.index[-1]) + BDay(1)

        st.subheader("Next-session estimate")
        c1, c2, c3 = st.columns(3)
        c1.metric("Last closing price", f"{currency}{last_close:,.2f}")
        c2.metric("Model estimate", f"{currency}{predicted:,.2f}")
        c3.metric("Difference vs last close", f"{change_pct:+.2f}%")
        st.caption(
            f"Next weekday estimate date: {next_weekday.strftime('%d %b %Y')}. "
            "This is not an exchange-calendar calculation; holidays are not excluded."
        )

        st.subheader("Held-out test performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{currency}{result['mae']:,.2f}")
        m2.metric("RMSE", f"{currency}{result['rmse']:,.2f}")
        m3.metric("R²", f"{result['r2']:.3f}")

        test_dates = prices.index[-result["test_size"]:]
        comparison = pd.DataFrame({
            "Date": test_dates,
            "Actual": result["actual"],
            "LSTM prediction": result["predictions"],
        })

        chart = go.Figure()
        chart.add_trace(go.Scatter(x=test_dates, y=result["actual"], name="Actual", mode="lines"))
        chart.add_trace(go.Scatter(x=test_dates, y=result["predictions"], name="Predicted", mode="lines"))
        chart.update_layout(template="plotly_white", height=420, xaxis_title="Date",
                            yaxis_title=f"Price ({currency})", hovermode="x unified")
        st.subheader("Actual vs predicted prices")
        st.plotly_chart(chart, use_container_width=True)

        loss = go.Figure()
        loss.add_trace(go.Scatter(y=result["history"]["loss"], name="Training loss"))
        loss.add_trace(go.Scatter(y=result["history"]["val_loss"], name="Validation loss"))
        loss.update_layout(template="plotly_white", height=300, xaxis_title="Epoch", yaxis_title="Loss")
        st.subheader("Training history")
        st.plotly_chart(loss, use_container_width=True)

        st.download_button(
            "Download test predictions (CSV)",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name=f"{ticker.replace('.', '_')}_predictions.csv",
            mime="text/csv",
        )

        with st.expander("How to interpret these results"):
            st.write(
                "MAE and RMSE are errors in the stock's currency units; lower is better. "
                "R² describes fit on this chronological holdout and can be negative. "
                "Compare with a naive baseline (tomorrow equals today's close) before "
                "drawing conclusions. Historical performance does not guarantee future results."
            )

    except Exception as exc:
        st.error(f"Could not complete prediction: {exc}")
else:
    st.info("Choose a market and ticker in the sidebar, then select **Train model & predict**.")
    st.markdown(
        "**Examples**  \n"
        "- India: `RELIANCE`, `TCS`, `INFY`, `HDFCBANK`  \n"
        "- US: `AAPL`, `MSFT`, `AMZN`, `NVDA`"
    )

st.divider()
st.caption("Educational project only. Predictions are experimental estimates, not investment advice.")
