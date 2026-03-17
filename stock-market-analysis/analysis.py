import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

# Style
plt.style.use('seaborn-v0_8')

# -------------------------------
# 1. USER INPUT
# -------------------------------
stocks = ['AAPL', 'MSFT', 'TSLA', 'AMZN']
start_date = "2020-01-01"
end_date = "2024-01-01"

# -------------------------------
# 2. DOWNLOAD DATA
# -------------------------------
data = yf.download(stocks, start=start_date, end=end_date)['Close']

print("Stock Data:")
print(data.head())

# -------------------------------
# 3. DAILY RETURNS
# -------------------------------
returns = data.pct_change()

# -------------------------------
# 4. SINGLE STOCK ANALYSIS
# -------------------------------
stock = yf.download("AAPL", start=start_date, end=end_date)

stock['Daily Return'] = stock['Close'].pct_change()

# Moving Averages
stock['MA50'] = stock['Close'].rolling(window=50).mean()
stock['MA200'] = stock['Close'].rolling(window=200).mean()

# -------------------------------
# 5. PRICE + MOVING AVERAGE PLOT
# -------------------------------
plt.figure(figsize=(10,5))

plt.plot(stock['Close'], label="Close Price")
plt.plot(stock['MA50'], label="50-Day MA")
plt.plot(stock['MA200'], label="200-Day MA")

plt.legend()
plt.title("Stock Price with Moving Averages")
plt.grid(True)

plt.show()

# -------------------------------
# 6. DAILY RETURN DISTRIBUTION
# -------------------------------
plt.figure(figsize=(8,5))

stock['Daily Return'].hist(bins=50)

plt.title("Daily Return Distribution")
plt.grid(True)

plt.show()

# -------------------------------
# 7. VOLUME ANALYSIS
# -------------------------------
plt.figure(figsize=(10,5))

plt.plot(stock['Volume'], color='orange')

plt.title("Trading Volume")
plt.grid(True)

plt.show()

# -------------------------------
# 8. CORRELATION HEATMAP
# -------------------------------
plt.figure(figsize=(8,6))

sns.heatmap(returns.corr(), annot=True, cmap='coolwarm')

plt.title("Stock Correlation Heatmap")

plt.show()

# -------------------------------
# 9. CUMULATIVE RETURNS
# -------------------------------
cumulative_returns = (1 + returns).cumprod()

cumulative_returns.plot(figsize=(10,6))
plt.title("Cumulative Returns Growth")
plt.grid(True)

plt.show()

# -------------------------------
# 10. RISK & RETURN ANALYSIS
# -------------------------------
annual_return = returns.mean() * 252
annual_volatility = returns.std() * np.sqrt(252)

risk_return = pd.DataFrame({
    'Return': annual_return,
    'Risk': annual_volatility
})

print("\nRisk vs Return:")
print(risk_return)

# Plot Risk vs Return
plt.figure(figsize=(8,6))

plt.scatter(risk_return['Risk'], risk_return['Return'])

for i in risk_return.index:
    plt.text(risk_return['Risk'][i], risk_return['Return'][i], i)

plt.xlabel("Risk (Volatility)")
plt.ylabel("Expected Return")
plt.title("Risk vs Return Analysis")
plt.grid(True)

plt.show()

# -------------------------------
# 11. SHARPE RATIO
# -------------------------------
sharpe_ratio = annual_return / annual_volatility

print("\nSharpe Ratio:")
print(sharpe_ratio)

# -------------------------------
# 12. DRAWDOWN ANALYSIS
# -------------------------------
rolling_max = data.cummax()
drawdown = (data - rolling_max) / rolling_max

drawdown.plot(figsize=(10,6))
plt.title("Drawdown Analysis")
plt.grid(True)

plt.show()

# -------------------------------
# 13. VOLATILITY
# -------------------------------
volatility = returns.std()

print("\nVolatility:")
print(volatility)