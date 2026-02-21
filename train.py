import yfinance as yf
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

def train_model(ticker="AAPL"):
    print(f"Fetching data for {ticker}...")
    data = yf.download(ticker, start="2020-01-01")

    if data.empty:
        print(f"No data found for {ticker}")
        return

    # Flatten MultiIndex columns if necessary (common in newer yfinance versions)
    if data.columns.nlevels > 1:
        data.columns = data.columns.droplevel(1)

    # Feature Engineering
    data['SMA_10'] = data['Close'].rolling(10).mean()
    data['SMA_30'] = data['Close'].rolling(30).mean()
    data['Volatility'] = data['Close'].rolling(10).std()
    data['Next_Close'] = data['Close'].shift(-1)

    data = data.dropna()

    features = ['Open','High','Low','Volume','SMA_10','SMA_30','Volatility']

    X = data[features]
    y = data['Next_Close']

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    # Save within the same directory as this script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    joblib.dump(model, os.path.join(base_dir, "model.pkl"))
    joblib.dump(scaler, os.path.join(base_dir, "scaler.pkl"))

    print(f"Model retrained successfully for {ticker}!")

if __name__ == "__main__":
    train_model()
