"""
===============================================================================
ASSIGNMENT 3 COMPONENT: Adaptive and Continuous Learning
===============================================================================
This file implements:
- Online learning and incremental model updates
- Model versioning and performance tracking over time
- Rolling window retraining
- Adaptive ensemble weighting based on recent performance
- LSTM fine-tuning with new data
===============================================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import os
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Try to import neural network libraries
TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("⚠️  TensorFlow not available - Neural network features will be limited")

try:
    from statsmodels.tsa.arima.model import ARIMA
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False
    print("⚠️  ARIMA not available")


class AdaptiveModelManager:
    """
    Manages adaptive learning for forecasting models
    Implements continuous learning, model versioning, and performance tracking
    """
    
    def __init__(self, models_dir='models', lookback=60):
        """
        Initialize the adaptive model manager
        
        Args:
            models_dir: Directory to store model versions
            lookback: Lookback window for LSTM models
        """
        self.models_dir = models_dir
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Create models directory if it doesn't exist
        os.makedirs(models_dir, exist_ok=True)
        
        # Track model versions and performance
        self.version_history = {}
        self.performance_history = {}
        
        print(f"AdaptiveModelManager initialized - Models directory: {models_dir}")
    
    
    def get_model_path(self, symbol, model_type, version=None):
        """
        Get path for saving/loading model
        
        Args:
            symbol: Financial instrument symbol
            model_type: Type of model (lstm, arima, etc.)
            version: Model version (timestamp), if None uses latest
        
        Returns:
            Path to model file
        """
        if version is None:
            version = 'latest'
        
        filename = f"{symbol}_{model_type}_v{version}.pkl"
        return os.path.join(self.models_dir, filename)
    
    
    def save_model_version(self, symbol, model_type, model, metrics, metadata=None):
        """
        Save a model version with metadata
        
        Args:
            symbol: Financial instrument symbol
            model_type: Type of model
            model: Model object to save
            metrics: Performance metrics dictionary
            metadata: Additional metadata
        
        Returns:
            Version identifier (timestamp)
        """
        version = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        model_data = {
            'symbol': symbol,
            'model_type': model_type,
            'version': version,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'metadata': metadata or {},
            'model': model
        }
        
        # Save to file
        filepath = self.get_model_path(symbol, model_type, version)
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        # Also save as latest
        latest_path = self.get_model_path(symbol, model_type, 'latest')
        with open(latest_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        # Track in history
        key = f"{symbol}_{model_type}"
        if key not in self.version_history:
            self.version_history[key] = []
        
        self.version_history[key].append({
            'version': version,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        })
        
        print(f"✓ Saved {model_type} model version {version} for {symbol}")
        print(f"  Metrics: RMSE={metrics.get('rmse', 0):.4f}, MAE={metrics.get('mae', 0):.4f}")
        
        return version
    
    
    def load_model_version(self, symbol, model_type, version='latest'):
        """
        Load a specific model version
        
        Args:
            symbol: Financial instrument symbol
            model_type: Type of model
            version: Version to load (default: latest)
        
        Returns:
            Model data dictionary or None if not found
        """
        filepath = self.get_model_path(symbol, model_type, version)
        
        if not os.path.exists(filepath):
            print(f"⚠️  Model not found: {filepath}")
            return None
        
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            print(f"✓ Loaded {model_type} model version {model_data['version']} for {symbol}")
            return model_data
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            return None
    
    
    def incremental_arima_update(self, symbol, new_data, periods_ahead=24):
        """
        Incrementally update ARIMA model with new data
        Uses rolling window approach
        
        Args:
            symbol: Financial instrument symbol
            new_data: New historical data to incorporate
            periods_ahead: Forecast horizon
        
        Returns:
            Tuple of (forecast, metrics, version)
        """
        if not ARIMA_AVAILABLE:
            print("⚠️  ARIMA not available")
            return None, {}, None
        
        print(f"Performing incremental ARIMA update for {symbol}...")
        
        try:
            # Load previous model if exists
            prev_model_data = self.load_model_version(symbol, 'arima', 'latest')
            
            # Extract close prices
            close_prices = new_data['Close'].values
            
            # Use rolling window (last 500 points for efficiency)
            window_size = min(500, len(close_prices))
            train_data = close_prices[-window_size:]
            
            # Split for validation
            train_size = int(len(train_data) * 0.8)
            train_set = train_data[:train_size]
            val_set = train_data[train_size:]
            
            # Train ARIMA model
            model = ARIMA(train_set, order=(5, 1, 0))
            fitted_model = model.fit()
            
            # Validate
            val_forecast = fitted_model.forecast(steps=len(val_set))
            metrics = self.calculate_metrics(val_set, val_forecast)
            
            # Train final model on full window
            final_model = ARIMA(train_data, order=(5, 1, 0))
            final_fitted = final_model.fit()
            
            # Generate forecast
            forecast = final_fitted.forecast(steps=periods_ahead)
            
            # Save model version
            version = self.save_model_version(
                symbol, 'arima', final_fitted, metrics,
                metadata={'window_size': window_size, 'data_points': len(new_data)}
            )
            
            # Track performance over time
            self.track_performance(symbol, 'arima', metrics)
            
            return forecast, metrics, version
            
        except Exception as e:
            print(f"✗ Error in incremental ARIMA update: {e}")
            import traceback
            traceback.print_exc()
            return None, {}, None
    
    
    def fine_tune_lstm(self, symbol, new_data, periods_ahead=24, initial_epochs=50, fine_tune_epochs=10):
        """
        Fine-tune existing LSTM model with new data
        Implements transfer learning approach
        
        Args:
            symbol: Financial instrument symbol
            new_data: New historical data
            periods_ahead: Forecast horizon
            initial_epochs: Epochs for initial training
            fine_tune_epochs: Epochs for fine-tuning
        
        Returns:
            Tuple of (forecast, metrics, version)
        """
        if not TENSORFLOW_AVAILABLE:
            print("⚠️  TensorFlow not available")
            return None, {}, None
        
        print(f"Fine-tuning LSTM model for {symbol}...")
        
        try:
            # Extract and normalize close prices
            close_prices = new_data['Close'].values.reshape(-1, 1)
            scaled_data = self.scaler.fit_transform(close_prices)
            
            # Prepare sequences
            X, y = self.prepare_lstm_data(scaled_data, self.lookback)
            X = X.reshape(X.shape[0], X.shape[1], 1)
            
            # Split data
            train_size = int(len(X) * 0.8)
            X_train, X_val = X[:train_size], X[train_size:]
            y_train, y_val = y[:train_size], y[train_size:]
            
            # Try to load existing model
            prev_model_data = self.load_model_version(symbol, 'lstm', 'latest')
            
            if prev_model_data and 'model' in prev_model_data:
                print("  Loading existing LSTM model for fine-tuning...")
                model = prev_model_data['model']
                
                # Compile with lower learning rate for fine-tuning
                model.compile(
                    optimizer=Adam(learning_rate=0.0001),  # Lower learning rate
                    loss='mean_squared_error'
                )
                
                # Fine-tune with new data
                model.fit(
                    X_train, y_train,
                    epochs=fine_tune_epochs,
                    batch_size=32,
                    validation_data=(X_val, y_val),
                    verbose=0,
                    shuffle=False
                )
                
            else:
                print("  No existing model found - training from scratch...")
                
                # Build new LSTM model
                model = Sequential([
                    LSTM(units=50, return_sequences=True, input_shape=(self.lookback, 1)),
                    Dropout(0.2),
                    LSTM(units=50, return_sequences=False),
                    Dropout(0.2),
                    Dense(units=1)
                ])
                
                model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
                
                # Train from scratch
                model.fit(
                    X_train, y_train,
                    epochs=initial_epochs,
                    batch_size=32,
                    validation_data=(X_val, y_val),
                    verbose=0,
                    shuffle=False
                )
            
            # Calculate metrics
            y_pred = model.predict(X_val, verbose=0)
            y_val_inv = self.scaler.inverse_transform(y_val.reshape(-1, 1))
            y_pred_inv = self.scaler.inverse_transform(y_pred)
            
            metrics = self.calculate_metrics(y_val_inv.flatten(), y_pred_inv.flatten())
            
            # Generate multi-step forecast
            last_sequence = scaled_data[-self.lookback:].reshape(1, self.lookback, 1)
            forecast_scaled = []
            current_sequence = last_sequence.copy()
            
            for _ in range(periods_ahead):
                next_pred = model.predict(current_sequence, verbose=0)
                forecast_scaled.append(next_pred[0, 0])
                next_pred_reshaped = next_pred.reshape(1, 1, 1)
                current_sequence = np.append(current_sequence[:, 1:, :], next_pred_reshaped, axis=1)
            
            forecast_scaled = np.array(forecast_scaled).reshape(-1, 1)
            forecast = self.scaler.inverse_transform(forecast_scaled).flatten()
            
            # Save model version
            version = self.save_model_version(
                symbol, 'lstm', model, metrics,
                metadata={'data_points': len(new_data), 'lookback': self.lookback}
            )
            
            # Track performance
            self.track_performance(symbol, 'lstm', metrics)
            
            return forecast, metrics, version
            
        except Exception as e:
            print(f"✗ Error in LSTM fine-tuning: {e}")
            import traceback
            traceback.print_exc()
            return None, {}, None
    
    
    def adaptive_ensemble(self, symbol, new_data, periods_ahead=24):
        """
        Create adaptive ensemble with dynamic weighting based on recent performance
        
        Args:
            symbol: Financial instrument symbol
            new_data: Historical data
            periods_ahead: Forecast horizon
        
        Returns:
            Tuple of (forecast, metrics, weights_used)
        """
        print(f"Generating adaptive ensemble forecast for {symbol}...")
        
        forecasts = {}
        model_metrics = {}
        
        # Get ARIMA forecast
        arima_forecast, arima_metrics, _ = self.incremental_arima_update(
            symbol, new_data, periods_ahead
        )
        if arima_forecast is not None:
            forecasts['arima'] = arima_forecast
            model_metrics['arima'] = arima_metrics
        
        # Get LSTM forecast
        lstm_forecast, lstm_metrics, _ = self.fine_tune_lstm(
            symbol, new_data, periods_ahead
        )
        if lstm_forecast is not None:
            forecasts['lstm'] = lstm_forecast
            model_metrics['lstm'] = lstm_metrics
        
        if not forecasts:
            print("✗ No models available for ensemble")
            return None, {}, None
        
        # Calculate adaptive weights based on inverse RMSE
        # Models with lower RMSE get higher weights
        weights = {}
        total_inverse_rmse = 0
        
        for model_name, metrics in model_metrics.items():
            rmse = metrics.get('rmse', 1.0)
            if rmse > 0:
                inverse_rmse = 1.0 / rmse
                weights[model_name] = inverse_rmse
                total_inverse_rmse += inverse_rmse
        
        # Normalize weights
        for model_name in weights:
            weights[model_name] /= total_inverse_rmse
        
        print(f"  Adaptive weights: {weights}")
        
        # Combine forecasts using adaptive weights
        ensemble_forecast = np.zeros(periods_ahead)
        for model_name, forecast in forecasts.items():
            ensemble_forecast += forecast * weights[model_name]
        
        # Calculate ensemble metrics (average of component metrics)
        ensemble_metrics = {
            'rmse': np.mean([m['rmse'] for m in model_metrics.values()]),
            'mae': np.mean([m['mae'] for m in model_metrics.values()]),
            'mape': np.mean([m['mape'] for m in model_metrics.values()]),
            'weights': weights,
            'component_metrics': model_metrics
        }
        
        # Track ensemble performance
        self.track_performance(symbol, 'adaptive_ensemble', ensemble_metrics)
        
        return ensemble_forecast, ensemble_metrics, weights
    
    
    def prepare_lstm_data(self, data, lookback):
        """
        Prepare data sequences for LSTM
        
        Args:
            data: Scaled time series data
            lookback: Number of past timesteps
        
        Returns:
            Tuple of (X, y) arrays
        """
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)
    
    
    def calculate_metrics(self, actual, predicted):
        """
        Calculate performance metrics
        
        Args:
            actual: Actual values
            predicted: Predicted values
        
        Returns:
            Dictionary of metrics
        """
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        mae = mean_absolute_error(actual, predicted)
        
        # MAPE with zero handling
        mask = actual != 0
        if mask.any():
            mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
        else:
            mape = 0.0
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape)
        }
    
    
    def track_performance(self, symbol, model_type, metrics):
        """
        Track model performance over time
        
        Args:
            symbol: Financial instrument symbol
            model_type: Type of model
            metrics: Performance metrics
        """
        key = f"{symbol}_{model_type}"
        
        if key not in self.performance_history:
            self.performance_history[key] = []
        
        self.performance_history[key].append({
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        })
        
        # Save performance history to file
        history_file = os.path.join(self.models_dir, f"{key}_performance.json")
        with open(history_file, 'w') as f:
            json.dump(self.performance_history[key], f, indent=2)
    
    
    def get_performance_history(self, symbol, model_type):
        """
        Get performance history for a model
        
        Args:
            symbol: Financial instrument symbol
            model_type: Type of model
        
        Returns:
            List of performance records
        """
        key = f"{symbol}_{model_type}"
        
        # Try to load from file if not in memory
        if key not in self.performance_history:
            history_file = os.path.join(self.models_dir, f"{key}_performance.json")
            if os.path.exists(history_file):
                with open(history_file, 'r') as f:
                    self.performance_history[key] = json.load(f)
        
        return self.performance_history.get(key, [])
    
    
    def get_model_comparison(self, symbol):
        """
        Compare performance of all models for a symbol
        
        Args:
            symbol: Financial instrument symbol
        
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_type in ['arima', 'lstm', 'adaptive_ensemble']:
            history = self.get_performance_history(symbol, model_type)
            
            if history:
                latest = history[-1]
                metrics = latest['metrics']
                
                comparison_data.append({
                    'model': model_type,
                    'rmse': metrics.get('rmse', 0),
                    'mae': metrics.get('mae', 0),
                    'mape': metrics.get('mape', 0),
                    'last_updated': latest['timestamp']
                })
        
        if comparison_data:
            return pd.DataFrame(comparison_data)
        else:
            return pd.DataFrame()


# Test function
def test_adaptive_models():
    """Test adaptive model functionality"""
    print("\n" + "="*80)
    print("Testing Adaptive Models")
    print("="*80)
    
    # Create sample data
    dates = pd.date_range(start='2024-01-01', periods=200, freq='H')
    sample_data = pd.DataFrame({
        'Close': np.random.randn(200).cumsum() + 100,
        'Open': np.random.randn(200).cumsum() + 100,
        'High': np.random.randn(200).cumsum() + 105,
        'Low': np.random.randn(200).cumsum() + 95,
        'Volume': np.random.randint(1000, 10000, 200)
    }, index=dates)
    
    manager = AdaptiveModelManager()
    
    # Test incremental ARIMA update
    print("\nTest 1: Incremental ARIMA Update")
    forecast, metrics, version = manager.incremental_arima_update('TEST', sample_data, 10)
    if forecast is not None:
        print("✓ ARIMA update successful")
    
    # Test adaptive ensemble
    print("\nTest 2: Adaptive Ensemble")
    ensemble_forecast, ensemble_metrics, weights = manager.adaptive_ensemble('TEST', sample_data, 10)
    if ensemble_forecast is not None:
        print("✓ Adaptive ensemble successful")
        print(f"  Weights: {weights}")
    
    print("\n" + "="*80)
    print("Adaptive Models Tests Complete")
    print("="*80)


if __name__ == "__main__":
    test_adaptive_models()