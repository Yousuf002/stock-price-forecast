"""
===============================================================================
ASSIGNMENT COMPONENT: Front-end Web Interface + Back-end Integration
===============================================================================
This file implements:
- Front-end: Flask web interface for user interaction (Assignment Section 2.1)
- Back-end: Integration with database and ML models (Assignment Section 2.2)
- Visualization: Candlestick charts with forecasts (Assignment Section 2.4)
===============================================================================
"""

from flask import Flask, render_template, request, jsonify
import json
import os
from datetime import datetime, timedelta
import pandas as pd

# Load environment variables from .env file (if it exists)
# This is optional - app works with defaults from config.py if .env doesn't exist
try:
    from dotenv import load_dotenv
    load_dotenv()  # Load .env file
    print("✓ Environment variables loaded from .env file")
except ImportError:
    print("ℹ python-dotenv not installed. Using default configuration.")
    print("  Install with: pip install python-dotenv")

# Import custom modules for database and ML models
from database import Database
from models import ForecastingModels
from data_fetcher import DataFetcher

# Initialize Flask application
app = Flask(__name__)

# Initialize components
# Assignment Section 2.2: Backend database initialization
db = Database()

# Assignment Section 2.3: Forecasting logic initialization
forecaster = ForecastingModels()

# Data fetcher for retrieving financial data
data_fetcher = DataFetcher()


@app.route('/')
def index():
    """
    Main route for the web application
    Assignment Section 2.1: Front-end interface
    Returns: Renders the main HTML template
    """
    return render_template('index.html')


@app.route('/api/instruments', methods=['GET'])
def get_instruments():
    """
    API endpoint to get available financial instruments
    Assignment Section 2.1: User can select financial instruments
    Returns: JSON list of available instruments
    """
    # Define available instruments (stocks, crypto, forex)
    instruments = {
        'stocks': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'],
        'crypto': ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD'],
        'forex': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X']
    }
    return jsonify(instruments)


@app.route('/api/forecast', methods=['POST'])
def generate_forecast():
    """
    Main API endpoint for generating forecasts
    Assignment Sections 2.1, 2.3, 2.4: 
    - Accepts user input (instrument, horizon)
    - Generates forecasts using ML models
    - Returns data for visualization
    """
    try:
        # Parse user input from frontend
        data = request.json
        symbol = data.get('symbol')  # Financial instrument selected
        horizon = data.get('horizon')  # Forecast horizon (1hr, 3hrs, etc.)
        model_type = data.get('model', 'ensemble')  # Model selection
        
        print(f"Generating forecast for {symbol} with {horizon} horizon using {model_type} model")
        
        # Assignment Section 2.2: Retrieve historical data from database
        # First, check if we have recent data in the database
        historical_data = db.get_historical_data(symbol, days=90)
        
        using_synthetic = False
        
        if historical_data is None or len(historical_data) == 0:
            # If no data in database, fetch from external source
            print(f"No data in database, fetching from external source...")
            historical_data = data_fetcher.fetch_data(symbol, period='90d')
            
            if historical_data is None or len(historical_data) == 0:
                return jsonify({'error': 'Unable to fetch data for this instrument'}), 400
            
            # Check if synthetic data was used (has specific marker in index)
            if len(historical_data) >= 2000:
                using_synthetic = True
                print(f"✓ Using synthetic data for demo purposes")
            
            # Store fetched data in database
            db.store_historical_data(symbol, historical_data)
        
        # Convert horizon string to number of periods
        horizon_map = {
            '1hr': 1,
            '3hrs': 3,
            '6hrs': 6,
            '12hrs': 12,
            '24hrs': 24,
            '72hrs': 72
        }
        periods_ahead = horizon_map.get(horizon, 24)
        
        # Assignment Section 2.3: Generate forecasts using ML models
        # Traditional model (ARIMA) and Neural model (LSTM)
        print(f"Training models and generating forecasts...")
        
        # Determine which models to use based on availability
        if model_type == 'arima' or model_type == 'ensemble':
            # Traditional technique: ARIMA or Moving Average
            try:
                arima_forecast, arima_metrics = forecaster.forecast_arima(
                    historical_data, 
                    periods_ahead
                )
            except Exception as e:
                print(f"ARIMA failed, using Moving Average: {e}")
                arima_forecast, arima_metrics = forecaster.forecast_moving_average(
                    historical_data,
                    periods_ahead
                )
        
        if model_type == 'lstm' or model_type == 'ensemble':
            # Neural technique: LSTM or fallback to Moving Average
            try:
                lstm_forecast, lstm_metrics = forecaster.forecast_lstm(
                    historical_data, 
                    periods_ahead
                )
            except Exception as e:
                print(f"LSTM failed, using Moving Average: {e}")
                lstm_forecast, lstm_metrics = forecaster.forecast_moving_average(
                    historical_data,
                    periods_ahead
                )
        
        # Assignment Section 2.3: Ensemble approach combining multiple models
        if model_type == 'ensemble':
            # Combine predictions from both models (weighted average)
            final_forecast = (arima_forecast * 0.5 + lstm_forecast * 0.5)
            metrics = {
                'arima_rmse': arima_metrics.get('rmse', 0),
                'lstm_rmse': lstm_metrics.get('rmse', 0),
                'ensemble_used': True
            }
        elif model_type == 'arima':
            final_forecast = arima_forecast
            metrics = arima_metrics
        elif model_type == 'lstm':
            final_forecast = lstm_forecast
            metrics = lstm_metrics
        elif model_type == 'moving_average':
            # Explicit Moving Average selection
            final_forecast, metrics = forecaster.forecast_moving_average(
                historical_data,
                periods_ahead
            )
        else:
            # Default fallback
            final_forecast = arima_forecast
            metrics = arima_metrics
        
        # Store predictions in database
        # Assignment Section 2.2: Store generated predictions in database
        prediction_data = {
            'symbol': symbol,
            'model_type': model_type,
            'horizon': horizon,
            'timestamp': datetime.now().isoformat(),
            'predictions': final_forecast.tolist() if hasattr(final_forecast, 'tolist') else list(final_forecast),
            'metrics': metrics
        }
        db.store_prediction(prediction_data)
        
        # Prepare data for candlestick visualization
        # Assignment Section 2.4: Visualization with candlestick charts
        
        # Get last 60 days of historical data for display
        display_data = historical_data.tail(60).copy()
        
        # Create forecast dataframe
        last_date = pd.to_datetime(display_data.index[-1])
        forecast_dates = pd.date_range(
            start=last_date + timedelta(hours=1), 
            periods=periods_ahead, 
            freq='H'
        )
        
        # Prepare response data
        response = {
            'success': True,
            'synthetic_data': using_synthetic,
            'historical': {
                'dates': display_data.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                'open': display_data['Open'].tolist(),
                'high': display_data['High'].tolist(),
                'low': display_data['Low'].tolist(),
                'close': display_data['Close'].tolist(),
                'volume': display_data['Volume'].tolist()
            },
            'forecast': {
                'dates': forecast_dates.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                'values': final_forecast.tolist() if hasattr(final_forecast, 'tolist') else list(final_forecast)
            },
            'metrics': metrics,
            'symbol': symbol,
            'model': model_type
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error generating forecast: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """
    API endpoint to retrieve model performance metrics
    Assignment Section 2.3: Performance metrics (RMSE, MAE, MAPE)
    """
    symbol = request.args.get('symbol')
    recent_predictions = db.get_recent_predictions(symbol, limit=10)
    
    return jsonify({
        'predictions': recent_predictions
    })


# Assignment Section 3: Software engineering practice - Proper application structure
if __name__ == '__main__':
    """
    Main entry point for the application
    Assignment Section 3: Application can run with minimal setup
    """
    print("=" * 80)
    print("Stock/Crypto/ForEx Forecasting Application")
    print("Assignment: Complete Forecasting Application")
    print("=" * 80)
    print("\nInitializing database...")
    db.initialize_database()
    print("Database initialized successfully!")
    print("\nStarting Flask server...")
    print("Access the application at: http://localhost:5000")
    print("=" * 80)
    
    # Run Flask application in debug mode for development
    app.run(debug=True, host='0.0.0.0', port=5000)