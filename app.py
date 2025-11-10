"""
===============================================================================
ASSIGNMENT 3: Enhanced Front-end + Adaptive Learning + Portfolio Management
===============================================================================
This file implements:
- Original forecasting functionality
- Adaptive and continuous learning (incremental updates, fine-tuning)
- Continuous evaluation and monitoring
- Portfolio management with automated trading
- Enhanced visualization with error overlays
===============================================================================
"""

from flask import Flask, render_template, request, jsonify
import json
import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Import original modules
from database import Database
from models import ForecastingModels
from data_fetcher import DataFetcher

# ASSIGNMENT 3: Import new modules
from adaptive_models import AdaptiveModelManager
from continuous_evaluation import ContinuousEvaluator, PerformanceMonitor
from portfolio_manager import PortfolioManager

# Initialize Flask application
app = Flask(__name__)

# Initialize original components
db = Database()
forecaster = ForecastingModels()
data_fetcher = DataFetcher()

# ASSIGNMENT 3: Initialize adaptive components
adaptive_manager = AdaptiveModelManager(models_dir='models')
evaluator = ContinuousEvaluator(evaluation_dir='evaluations')
performance_monitor = PerformanceMonitor()

# ASSIGNMENT 3: Initialize portfolio
portfolio = PortfolioManager(initial_capital=100000.0, portfolio_dir='portfolio_data')
# Try to load saved portfolio state
portfolio.load_portfolio_state()


@app.route('/')
def index():
    """
    Main route - render enhanced interface
    """
    return render_template('index.html')


@app.route('/api/instruments', methods=['GET'])
def get_instruments():
    """
    API endpoint to get available financial instruments
    """
    instruments = {
        'stocks': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'],
        'crypto': ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD'],
        'forex': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X']
    }
    return jsonify(instruments)


@app.route('/api/forecast_adaptive', methods=['POST'])
def generate_adaptive_forecast():
    """
    ASSIGNMENT 3: Generate forecast using adaptive learning
    Implements incremental updates and fine-tuning
    """
    try:
        data = request.json
        symbol = data.get('symbol')
        horizon = data.get('horizon')
        model_type = data.get('model', 'adaptive_ensemble')
        use_adaptive = data.get('use_adaptive', True)
        
        print(f"Generating adaptive forecast for {symbol} with {horizon} horizon")
        
        # Get or fetch historical data
        historical_data = db.get_historical_data(symbol, days=90)
        using_synthetic = False
        
        if historical_data is None or len(historical_data) == 0:
            print(f"Fetching data from external source...")
            historical_data = data_fetcher.fetch_data(symbol, period='90d')
            
            if historical_data is None or len(historical_data) == 0:
                return jsonify({'error': 'Unable to fetch data'}), 400
            
            if len(historical_data) >= 2000:
                using_synthetic = True
            
            db.store_historical_data(symbol, historical_data)
        
        # Convert horizon to periods
        horizon_map = {
            '1hr': 1, '3hrs': 3, '6hrs': 6,
            '12hrs': 12, '24hrs': 24, '72hrs': 72
        }
        periods_ahead = horizon_map.get(horizon, 24)
        
        # ASSIGNMENT 3: Use adaptive models if enabled
        if use_adaptive and model_type == 'adaptive_ensemble':
            print("Using adaptive ensemble with incremental learning...")
            forecast, metrics, weights = adaptive_manager.adaptive_ensemble(
                symbol, historical_data, periods_ahead
            )
            
            if forecast is None:
                return jsonify({'error': 'Adaptive ensemble failed'}), 500
            
            final_forecast = forecast
            
        elif use_adaptive and model_type == 'lstm':
            print("Using fine-tuned LSTM...")
            forecast, metrics, version = adaptive_manager.fine_tune_lstm(
                symbol, historical_data, periods_ahead
            )
            final_forecast = forecast
            
        elif use_adaptive and model_type == 'arima':
            print("Using incremental ARIMA...")
            forecast, metrics, version = adaptive_manager.incremental_arima_update(
                symbol, historical_data, periods_ahead
            )
            final_forecast = forecast
            
        else:
            # Use original models
            if model_type == 'ensemble':
                arima_forecast, arima_metrics = forecaster.forecast_arima(historical_data, periods_ahead)
                lstm_forecast, lstm_metrics = forecaster.forecast_lstm(historical_data, periods_ahead)
                final_forecast = (arima_forecast * 0.5 + lstm_forecast * 0.5)
                metrics = {
                    'arima_rmse': arima_metrics.get('rmse', 0),
                    'lstm_rmse': lstm_metrics.get('rmse', 0),
                    'ensemble_used': True
                }
            elif model_type == 'arima':
                final_forecast, metrics = forecaster.forecast_arima(historical_data, periods_ahead)
            elif model_type == 'lstm':
                final_forecast, metrics = forecaster.forecast_lstm(historical_data, periods_ahead)
            else:
                final_forecast, metrics = forecaster.forecast_moving_average(historical_data, periods_ahead)
        
        # Store prediction for continuous evaluation
        last_date = pd.to_datetime(historical_data.index[-1])
        forecast_dates = pd.date_range(
            start=last_date + timedelta(hours=1),
            periods=periods_ahead,
            freq='H'
        )
        
        prediction_data = {
            'timestamp': datetime.now().isoformat(),
            'forecast_timestamps': [d.isoformat() for d in forecast_dates],
            'predicted_values': final_forecast.tolist() if hasattr(final_forecast, 'tolist') else list(final_forecast),
            'model_type': model_type,
            'horizon': horizon
        }
        
        # ASSIGNMENT 3: Register prediction for evaluation
        evaluator.register_prediction(symbol, prediction_data)
        
        # Store in database
        db.store_prediction({
            'symbol': symbol,
            'model_type': model_type,
            'horizon': horizon,
            'timestamp': datetime.now().isoformat(),
            'predictions': prediction_data['predicted_values'],
            'metrics': metrics
        })
        
        # Prepare response
        display_data = historical_data.tail(60).copy()
        
        response = {
            'success': True,
            'synthetic_data': using_synthetic,
            'adaptive_used': use_adaptive,
            'historical': {
                'dates': display_data.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                'open': display_data['Open'].tolist(),
                'high': display_data['High'].tolist(),
                'low': display_data['Low'].tolist(),
                'close': display_data['Close'].tolist(),
                'volume': display_data['Volume'].tolist()
            },
            'forecast': {
                'dates': [d.strftime('%Y-%m-%d %H:%M:%S') for d in forecast_dates],
                'values': final_forecast.tolist() if hasattr(final_forecast, 'tolist') else list(final_forecast)
            },
            'metrics': metrics,
            'symbol': symbol,
            'model': model_type
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in adaptive forecast: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/evaluate', methods=['POST'])
def evaluate_predictions():
    """
    ASSIGNMENT 3: Evaluate predictions against actual data
    """
    try:
        data = request.json
        symbol = data.get('symbol')
        
        # Get recent actual data
        actual_data = db.get_historical_data(symbol, days=7)
        
        if actual_data is None:
            return jsonify({'error': 'No actual data available for evaluation'}), 400
        
        # Perform evaluation
        eval_results = evaluator.evaluate_predictions(symbol, actual_data)
        
        return jsonify({
            'success': True,
            'evaluations_performed': len(eval_results),
            'results': eval_results
        })
    
    except Exception as e:
        print(f"Error in evaluation: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/monitoring_dashboard', methods=['GET'])
def get_monitoring_dashboard():
    """
    ASSIGNMENT 3: Get monitoring dashboard data
    """
    try:
        symbol = request.args.get('symbol', 'AAPL')
        
        dashboard_data = evaluator.generate_monitoring_dashboard_data(symbol)
        
        return jsonify(dashboard_data)
    
    except Exception as e:
        print(f"Error generating dashboard: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/portfolio/summary', methods=['GET'])
def get_portfolio_summary():
    """
    ASSIGNMENT 3: Get portfolio summary
    """
    try:
        # Get current prices for all positions
        current_prices = {}
        
        for symbol in portfolio.positions.keys():
            # Try to get latest price from database
            data = db.get_historical_data(symbol, days=1)
            if data is not None and len(data) > 0:
                current_prices[symbol] = float(data['Close'].iloc[-1])
        
        # Calculate metrics
        metrics = portfolio.calculate_portfolio_metrics(current_prices)
        
        # Get positions details
        positions_detail = []
        for symbol, position in portfolio.positions.items():
            current_price = current_prices.get(symbol, position['avg_price'])
            cost_basis = position['shares'] * position['avg_price']
            current_value = position['shares'] * current_price
            pnl = current_value - cost_basis
            pnl_pct = (pnl / cost_basis * 100) if cost_basis > 0 else 0
            
            positions_detail.append({
                'symbol': symbol,
                'shares': position['shares'],
                'avg_price': position['avg_price'],
                'current_price': current_price,
                'current_value': current_value,
                'pnl': pnl,
                'pnl_percent': pnl_pct
            })
        
        return jsonify({
            'success': True,
            'metrics': metrics,
            'positions': positions_detail,
            'transaction_count': len(portfolio.transaction_history),
            'recent_transactions': portfolio.transaction_history[-10:]
        })
    
    except Exception as e:
        print(f"Error getting portfolio summary: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/portfolio/trade', methods=['POST'])
def execute_portfolio_trade():
    """
    ASSIGNMENT 3: Execute a trade based on forecast
    """
    try:
        data = request.json
        symbol = data.get('symbol')
        action = data.get('action')  # 'auto', 'buy', 'sell'
        
        # Get current price
        hist_data = db.get_historical_data(symbol, days=1)
        if hist_data is None or len(hist_data) == 0:
            return jsonify({'error': 'Cannot get current price'}), 400
        
        current_price = float(hist_data['Close'].iloc[-1])
        
        # Get current portfolio value
        current_prices = {symbol: current_price}
        for s in portfolio.positions.keys():
            if s != symbol:
                d = db.get_historical_data(s, days=1)
                if d is not None and len(d) > 0:
                    current_prices[s] = float(d['Close'].iloc[-1])
        
        current_value = portfolio.get_portfolio_value(current_prices)
        
        if action == 'auto':
            # Use latest forecast to generate signal
            recent_preds = db.get_recent_predictions(symbol, limit=1)
            if not recent_preds:
                return jsonify({'error': 'No recent forecast available'}), 400
            
            forecast_prices = recent_preds[0]['predictions']
            
            action_taken, details = portfolio.execute_trading_strategy(
                symbol, current_price, forecast_prices, current_value
            )
            
            portfolio.record_portfolio_snapshot(current_prices)
            
            return jsonify({
                'success': True,
                'action': action_taken,
                'details': details
            })
        
        else:
            # Manual trade
            shares = data.get('shares', 0)
            
            if shares <= 0:
                return jsonify({'error': 'Invalid shares amount'}), 400
            
            success = portfolio.execute_trade(
                symbol, action, shares, current_price,
                reason=f"Manual {action}"
            )
            
            if success:
                portfolio.record_portfolio_snapshot(current_prices)
                
                return jsonify({
                    'success': True,
                    'action': action,
                    'shares': shares,
                    'price': current_price
                })
            else:
                return jsonify({'error': 'Trade execution failed'}), 400
    
    except Exception as e:
        print(f"Error executing trade: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/portfolio/history', methods=['GET'])
def get_portfolio_history():
    """
    ASSIGNMENT 3: Get portfolio performance history
    """
    try:
        limit = int(request.args.get('limit', 100))
        
        history = portfolio.portfolio_history[-limit:] if len(portfolio.portfolio_history) > limit else portfolio.portfolio_history
        
        return jsonify({
            'success': True,
            'history': history
        })
    
    except Exception as e:
        print(f"Error getting portfolio history: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/model_comparison', methods=['GET'])
def get_model_comparison():
    """
    ASSIGNMENT 3: Compare model performance
    """
    try:
        symbol = request.args.get('symbol', 'AAPL')
        
        comparison_df = adaptive_manager.get_model_comparison(symbol)
        
        if comparison_df.empty:
            return jsonify({
                'success': False,
                'message': 'No model data available'
            })
        
        return jsonify({
            'success': True,
            'comparison': comparison_df.to_dict(orient='records')
        })
    
    except Exception as e:
        print(f"Error in model comparison: {str(e)}")
        return jsonify({'error': str(e)}), 500


# Original forecast endpoint (kept for compatibility)
@app.route('/api/forecast', methods=['POST'])
def generate_forecast():
    """
    Original forecast endpoint
    """
    # Redirect to adaptive forecast
    return generate_adaptive_forecast()


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """
    API endpoint to retrieve model performance metrics
    """
    symbol = request.args.get('symbol')
    recent_predictions = db.get_recent_predictions(symbol, limit=10)
    
    return jsonify({
        'predictions': recent_predictions
    })


if __name__ == '__main__':
    """
    Main entry point
    """
    print("=" * 80)
    print("Enhanced Forecasting Application with Adaptive Learning")
    print("Assignment 3: Adaptive Learning + Continuous Evaluation + Portfolio Management")
    print("=" * 80)
    print("\nInitializing database...")
    db.initialize_database()
    print("Database initialized!")
    print("\nStarting Flask server...")
    print("Access the application at: http://localhost:5000")
    print("=" * 80)
    
    # Run Flask application
    app.run(debug=True, host='0.0.0.0', port=5000)