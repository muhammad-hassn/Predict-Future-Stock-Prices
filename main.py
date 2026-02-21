from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import joblib
import yfinance as yf
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from apscheduler.schedulers.background import BackgroundScheduler
from train import train_model

app = FastAPI()

# Setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(base_dir, "static")), name="static")

# Initial training if model doesn't exist
if not os.path.exists(os.path.join(base_dir, "model.pkl")):
    print("Initial model training...")
    train_model()

def scheduled_training():
    print("Starting scheduled model retraining...")
    train_model()

scheduler = BackgroundScheduler()
scheduler.add_job(scheduled_training, 'interval', hours=24)
scheduler.start()

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/predict/{ticker}")
def predict(ticker: str):
    model_path = os.path.join(base_dir, "model.pkl")
    scaler_path = os.path.join(base_dir, "scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return {"error": "Model or Scaler not found. Please wait for initial training to complete."}

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    data = yf.download(ticker, start="2020-01-01")
    if data.empty:
        return {"error": f"No data found for ticker: {ticker}"}

    # Flatten MultiIndex columns if necessary
    if data.columns.nlevels > 1:
        data.columns = data.columns.droplevel(1)

    data['SMA_10'] = data['Close'].rolling(10).mean()
    data['SMA_30'] = data['Close'].rolling(30).mean()
    data['Volatility'] = data['Close'].rolling(10).std()
    data = data.dropna()

    latest = data.tail(1)

    features = ['Open','High','Low','Volume','SMA_10','SMA_30','Volatility']
    X_latest = latest[features]
    X_scaled = scaler.transform(X_latest)

    prediction = model.predict(X_scaled)

    # Use .item() or .iloc[0] safely for scalars
    predicted_val = prediction[0]
    last_close_val = latest['Close'].iloc[0]
    
    # In case they are still series-like due to some pandas quirk
    if hasattr(last_close_val, 'iloc'): last_close_val = last_close_val.iloc[0]
    if hasattr(predicted_val, 'iloc'): predicted_val = predicted_val.iloc[0]

    return {
        "ticker": ticker.upper(),
        "predicted_next_close": round(float(predicted_val), 2),
        "last_close": round(float(last_close_val), 2),
        "currency": "USD"
    }
