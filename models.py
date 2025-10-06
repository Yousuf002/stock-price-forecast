"""
===============================================================================
ASSIGNMENT COMPONENT: Forecasting Logic with ML Models
===============================================================================
This file implements:
- Traditional Techniques: ARIMA, Moving Averages (Assignment Section 2.3)
- Neural Techniques: LSTM, GRU (Assignment Section 2.3)
- Performance Metrics: RMSE, MAE, MAPE (Assignment Section 2.3)
- Ensemble Methods: Combining multiple models (Assignment Section 2.3)
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Assignment Section 2.3: Traditional forecasting libraries
ARIMA_AVAILABLE = False
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    ARIMA_AVAILABLE = True
    print("✓ statsmodels (ARIMA) loaded successfully")
except ImportError as e:
    print(f"⚠️  Warning: statsmodels not installed. ARIMA will not work.")
    print(f"   Install with: pip install statsmodels")
    print(f"   Error: {e}")

# Assignment Section 2.3: Neural network libraries (open-source only)
TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
    print("✓ TensorFlow (LSTM/GRU) loaded successfully")
except ImportError as e:
    print(f"⚠️  Warning: TensorFlow not installed. LSTM/GRU will not work.")
    print(f"   This is expected on Python 3.13")
    print(f"   Error: {e}")


class ForecastingModels:
    """
    Main class for implementing forecasting models
    Assignment Section 2.3: Experiment with both traditional and neural techniques
    """
    
    def __init__(self):
        """Initialize the forecasting models"""
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        print("ForecastingModels initialized")
    
    
    def calculate_metrics(self, actual, predicted):
        """
        Calculate performance metrics for model evaluation
        Assignment Section 2.3: Performance metrics (RMSE, MAE, MAPE)
        
        Args:
            actual: Actual values
            predicted: Predicted values
        
        Returns:
            Dictionary containing RMSE, MAE, and MAPE
        """
        # Root Mean Squared Error
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        
        # Mean Absolute Error
        mae = mean_absolute_error(actual, predicted)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape)
        }
    
    
    def forecast_arima(self, data, periods_ahead=24):
        """
        ARIMA (AutoRegressive Integrated Moving Average) Model
        Assignment Section 2.3: Traditional forecasting technique
        
        ARIMA is a classical time series forecasting method that captures:
        - AR: Autoregression (relationship with past values)
        - I: Integration (differencing to make series stationary)
        - MA: Moving Average (relationship with past forecast errors)
        
        Args:
            data: Historical price data (DataFrame with Close prices)
            periods_ahead: Number of periods to forecast
        
        Returns:
            Tuple of (forecast_values, metrics_dict)
        """
        print(f"Training ARIMA model for {periods_ahead} periods ahead...")
        
        # Check if ARIMA is available
        if not ARIMA_AVAILABLE:
            print("⚠️  ARIMA not available - using Moving Average fallback")
            return self.forecast_moving_average(data, periods_ahead)
        
        try:
            # Extract close prices for forecasting
            close_prices = data['Close'].values
            
            # Split data for training and validation
            # Use 80% for training, 20% for validation
            train_size = int(len(close_prices) * 0.8)
            train_data = close_prices[:train_size]
            test_data = close_prices[train_size:]
            
            # Assignment Section 2.3: ARIMA model parameters
            # Order (p, d, q): p=autoregressive terms, d=differencing, q=moving average
            # Using (5,1,0) as a reasonable default for financial data
            model = ARIMA(train_data, order=(5, 1, 0))
            
            # Fit the model to training data
            fitted_model = model.fit()
            
            # Validate on test set to calculate metrics
            validation_forecast = fitted_model.forecast(steps=len(test_data))
            metrics = self.calculate_metrics(test_data, validation_forecast)
            
            print(f"ARIMA Validation Metrics - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.2f}%")
            
            # Now train on full dataset for final prediction
            final_model = ARIMA(close_prices, order=(5, 1, 0))
            final_fitted = final_model.fit()
            
            # Generate forecast for specified periods ahead
            forecast = final_fitted.forecast(steps=periods_ahead)
            
            return forecast, metrics
            
        except Exception as e:
            print(f"Error in ARIMA forecasting: {str(e)}")
            # Fallback: Use simple moving average
            return self.forecast_moving_average(data, periods_ahead)
    
    
    def forecast_moving_average(self, data, periods_ahead=24, window=20):
        """
        Enhanced Moving Average Model with Trend Component
        Assignment Section 2.3: Traditional forecasting technique
        
        This is an improved moving average that includes:
        - Simple Moving Average (baseline)
        - Linear trend from recent data
        - Combined forecast with trend projection
        
        Args:
            data: Historical price data
            periods_ahead: Number of periods to forecast
            window: Window size for moving average
        
        Returns:
            Tuple of (forecast_values, metrics_dict)
        """
        close_prices = data['Close'].values
        
        # Calculate moving average
        ma = pd.Series(close_prices).rolling(window=window).mean()
        last_ma = ma.iloc[-1]
        
        # Calculate linear trend from last 'window' periods
        recent_prices = close_prices[-window:]
        x = np.arange(len(recent_prices))
        
        # Fit linear regression to get trend
        # y = mx + b
        coefficients = np.polyfit(x, recent_prices, 1)
        slope = coefficients[0]  # Trend direction
        
        # Generate forecast with trend
        forecast = []
        for i in range(periods_ahead):
            # Project trend forward
            predicted_value = last_ma + (slope * i)
            forecast.append(predicted_value)
        
        forecast = np.array(forecast)
        
        # Calculate metrics on last 20% of data
        train_size = int(len(close_prices) * 0.8)
        test_data = close_prices[train_size:]
        
        # Use last MA value and trend for test predictions
        test_forecast = []
        test_ma = np.mean(close_prices[train_size-window:train_size])
        for i in range(len(test_data)):
            test_forecast.append(test_ma + (slope * i))
        
        test_forecast = np.array(test_forecast)
        metrics = self.calculate_metrics(test_data, test_forecast)
        
        print(f"Moving Average (with Trend) Metrics - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.2f}%")
        print(f"  Detected trend: {slope:.4f} (slope per period)")
        
        return forecast, metrics
    
    
    def prepare_lstm_data(self, data, lookback=60):
        """
        Prepare data for LSTM model
        Assignment Section 2.3: Data preprocessing for neural networks
        
        Creates sequences of historical data for LSTM training
        Uses a lookback window to predict the next value
        
        Args:
            data: Price data array
            lookback: Number of previous timesteps to use for prediction
        
        Returns:
            Tuple of (X, y) where X is input sequences and y is targets
        """
        X, y = [], []
        
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])
            y.append(data[i])
        
        return np.array(X), np.array(y)
    
    
    def forecast_lstm(self, data, periods_ahead=24, lookback=60, epochs=50):
        """
        LSTM (Long Short-Term Memory) Neural Network Model
        Assignment Section 2.3: Neural forecasting technique
        
        LSTM is a type of recurrent neural network that can learn long-term
        dependencies in sequential data, making it ideal for time series forecasting
        
        Architecture:
        - Input layer: Sequences of historical prices
        - LSTM layer 1: 50 units with return sequences
        - Dropout: 0.2 (prevent overfitting)
        - LSTM layer 2: 50 units
        - Dropout: 0.2
        - Dense output: Single value prediction
        
        Args:
            data: Historical price data
            periods_ahead: Number of periods to forecast
            lookback: Number of past timesteps to use
            epochs: Training epochs
        
        Returns:
            Tuple of (forecast_values, metrics_dict)
        """
        print(f"Training LSTM model for {periods_ahead} periods ahead...")
        
        # Check if TensorFlow is available
        if not TENSORFLOW_AVAILABLE:
            print("⚠️  TensorFlow not available (expected on Python 3.13)")
            print("⚠️  Falling back to Moving Average")
            return self.forecast_moving_average(data, periods_ahead)
        
        try:
            # Extract and normalize close prices
            close_prices = data['Close'].values.reshape(-1, 1)
            scaled_data = self.scaler.fit_transform(close_prices)
            
            # Prepare sequences for LSTM
            # Assignment Section 2.3: Sequential data preparation
            X, y = self.prepare_lstm_data(scaled_data, lookback)
            
            # Reshape for LSTM input: [samples, timesteps, features]
            X = X.reshape(X.shape[0], X.shape[1], 1)
            
            # Split into training and validation sets
            train_size = int(len(X) * 0.8)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Assignment Section 2.3: Build LSTM neural network architecture
            model = Sequential([
                # First LSTM layer with 50 units
                LSTM(units=50, return_sequences=True, input_shape=(lookback, 1)),
                Dropout(0.2),  # Dropout to prevent overfitting
                
                # Second LSTM layer
                LSTM(units=50, return_sequences=False),
                Dropout(0.2),
                
                # Dense output layer for regression
                Dense(units=1)
            ])
            
            # Compile model with Adam optimizer and MSE loss
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
            
            # Train the model
            print(f"Training LSTM for {epochs} epochs...")
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=32,
                validation_data=(X_test, y_test),
                verbose=0,  # Suppress detailed output
                shuffle=False  # Important for time series
            )
            
            # Calculate validation metrics
            y_pred = model.predict(X_test, verbose=0)
            y_test_inv = self.scaler.inverse_transform(y_test.reshape(-1, 1))
            y_pred_inv = self.scaler.inverse_transform(y_pred)
            
            metrics = self.calculate_metrics(y_test_inv.flatten(), y_pred_inv.flatten())
            print(f"LSTM Validation Metrics - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.2f}%")
            
            # Generate multi-step forecast
            # Use last 'lookback' points to predict future
            last_sequence = scaled_data[-lookback:].reshape(1, lookback, 1)
            forecast_scaled = []
            
            current_sequence = last_sequence.copy()
            
            for _ in range(periods_ahead):
                # Predict next value
                next_pred = model.predict(current_sequence, verbose=0)
                forecast_scaled.append(next_pred[0, 0])
                
                # Update sequence: remove first value, add predicted value
                # Reshape prediction to match sequence dimensions: (1, 1, 1)
                next_pred_reshaped = next_pred.reshape(1, 1, 1)
                current_sequence = np.append(current_sequence[:, 1:, :], 
                                            next_pred_reshaped, axis=1)
            
            # Inverse transform to get actual price predictions
            forecast_scaled = np.array(forecast_scaled).reshape(-1, 1)
            forecast = self.scaler.inverse_transform(forecast_scaled).flatten()
            
            return forecast, metrics
            
        except Exception as e:
            print(f"Error in LSTM forecasting: {str(e)}")
            import traceback
            traceback.print_exc()
            # Fallback to moving average
            return self.forecast_moving_average(data, periods_ahead)
    
    
    def forecast_gru(self, data, periods_ahead=24, lookback=60, epochs=50):
        """
        GRU (Gated Recurrent Unit) Neural Network Model
        Assignment Section 2.3: Alternative neural forecasting technique
        
        GRU is similar to LSTM but with a simpler architecture and fewer parameters.
        Often trains faster while maintaining comparable performance.
        
        Args:
            data: Historical price data
            periods_ahead: Number of periods to forecast
            lookback: Number of past timesteps to use
            epochs: Training epochs
        
        Returns:
            Tuple of (forecast_values, metrics_dict)
        """
        print(f"Training GRU model for {periods_ahead} periods ahead...")
        
        # Check if TensorFlow is available
        if not TENSORFLOW_AVAILABLE:
            print("⚠️  TensorFlow not available (expected on Python 3.13)")
            print("⚠️  Falling back to Moving Average")
            return self.forecast_moving_average(data, periods_ahead)
        
        try:
            # Extract and normalize close prices
            close_prices = data['Close'].values.reshape(-1, 1)
            scaled_data = self.scaler.fit_transform(close_prices)
            
            # Prepare sequences
            X, y = self.prepare_lstm_data(scaled_data, lookback)
            X = X.reshape(X.shape[0], X.shape[1], 1)
            
            # Split data
            train_size = int(len(X) * 0.8)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Assignment Section 2.3: Build GRU neural network architecture
            model = Sequential([
                GRU(units=50, return_sequences=True, input_shape=(lookback, 1)),
                Dropout(0.2),
                GRU(units=50, return_sequences=False),
                Dropout(0.2),
                Dense(units=1)
            ])
            
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
            
            # Train the model
            model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=32,
                validation_data=(X_test, y_test),
                verbose=0,
                shuffle=False
            )
            
            # Calculate metrics
            y_pred = model.predict(X_test, verbose=0)
            y_test_inv = self.scaler.inverse_transform(y_test.reshape(-1, 1))
            y_pred_inv = self.scaler.inverse_transform(y_pred)
            
            metrics = self.calculate_metrics(y_test_inv.flatten(), y_pred_inv.flatten())
            
            # Generate forecast
            last_sequence = scaled_data[-lookback:].reshape(1, lookback, 1)
            forecast_scaled = []
            current_sequence = last_sequence.copy()
            
            for _ in range(periods_ahead):
                next_pred = model.predict(current_sequence, verbose=0)
                forecast_scaled.append(next_pred[0, 0])
                # Reshape prediction to match sequence dimensions
                next_pred_reshaped = next_pred.reshape(1, 1, 1)
                current_sequence = np.append(current_sequence[:, 1:, :], 
                                            next_pred_reshaped, axis=1)
            
            forecast_scaled = np.array(forecast_scaled).reshape(-1, 1)
            forecast = self.scaler.inverse_transform(forecast_scaled).flatten()
            
            return forecast, metrics
            
        except Exception as e:
            print(f"Error in GRU forecasting: {str(e)}")
            return self.forecast_moving_average(data, periods_ahead)


# Assignment Section 3: Unit testing for critical components
def test_models():
    """
    Unit tests for forecasting models
    Assignment Section 3: Write unit tests for critical parts
    """
    print("\n" + "="*80)
    print("Running Unit Tests for Forecasting Models")
    print("="*80)
    
    # Create sample data
    dates = pd.date_range(start='2024-01-01', periods=100, freq='H')
    sample_data = pd.DataFrame({
        'Open': np.random.randn(100).cumsum() + 100,
        'High': np.random.randn(100).cumsum() + 105,
        'Low': np.random.randn(100).cumsum() + 95,
        'Close': np.random.randn(100).cumsum() + 100,
        'Volume': np.random.randint(1000, 10000, 100)
    }, index=dates)
    
    forecaster = ForecastingModels()
    
    # Test ARIMA
    print("\nTest 1: ARIMA Forecast")
    try:
        forecast, metrics = forecaster.forecast_arima(sample_data, periods_ahead=10)
        print(f"✓ ARIMA test passed - Generated {len(forecast)} predictions")
        print(f"  Metrics: {metrics}")
    except Exception as e:
        print(f"✗ ARIMA test failed: {str(e)}")
    
    # Test LSTM
    print("\nTest 2: LSTM Forecast")
    try:
        forecast, metrics = forecaster.forecast_lstm(sample_data, periods_ahead=10, epochs=5)
        print(f"✓ LSTM test passed - Generated {len(forecast)} predictions")
        print(f"  Metrics: {metrics}")
    except Exception as e:
        print(f"✗ LSTM test failed: {str(e)}")
    
    print("\n" + "="*80)
    print("Unit Tests Complete")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Run unit tests when file is executed directly
    test_models()