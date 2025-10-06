"""
===============================================================================
ASSIGNMENT COMPONENT: Utility Functions and Helpers
===============================================================================
This file implements:
- Common utility functions (Assignment Section 3: Modularity)
- Data validation helpers
- Performance monitoring
- Error handling utilities
===============================================================================
"""

import time
import functools
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging


# ============================================================================
# Logging Setup
# ============================================================================
# Assignment Section 3: Proper logging for debugging and monitoring

def setup_logger(name, log_file='forecasting.log', level=logging.INFO):
    """
    Set up logger for the application
    
    Args:
        name: Logger name
        log_file: Path to log file
        level: Logging level
    
    Returns:
        Logger instance
    """
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)
    
    return logger


# Create application logger
logger = setup_logger('forecasting_app')


# ============================================================================
# Performance Monitoring Decorators
# ============================================================================
# Assignment Section 3: Monitor application performance

def timeit(func):
    """
    Decorator to measure function execution time
    
    Usage:
        @timeit
        def my_function():
            pass
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        execution_time = end_time - start_time
        logger.info(f"{func.__name__} executed in {execution_time:.4f} seconds")
        
        return result
    return wrapper


def log_errors(func):
    """
    Decorator to log errors and exceptions
    
    Usage:
        @log_errors
        def my_function():
            pass
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}", exc_info=True)
            raise
    return wrapper


# ============================================================================
# Data Validation Functions
# ============================================================================
# Assignment: Validate financial data integrity

def validate_ohlc_data(df):
    """
    Validate OHLC (Open, High, Low, Close) data integrity
    
    Checks:
    - High is the highest price
    - Low is the lowest price
    - All prices are positive
    - No missing values
    
    Args:
        df: DataFrame with OHLC columns
    
    Returns:
        Tuple (is_valid, error_messages)
    """
    errors = []
    
    # Check required columns
    required_columns = ['Open', 'High', 'Low', 'Close']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")
        return False, errors
    
    # Check for missing values
    if df[required_columns].isnull().any().any():
        errors.append("Data contains missing values")
    
    # Check for negative prices
    if (df[required_columns] < 0).any().any():
        errors.append("Data contains negative prices")
    
    # Validate OHLC relationships
    # High should be >= Open, Close, Low
    invalid_high = (df['High'] < df[['Open', 'Close', 'Low']].max(axis=1))
    if invalid_high.any():
        errors.append(f"Invalid High prices in {invalid_high.sum()} rows")
    
    # Low should be <= Open, Close, High
    invalid_low = (df['Low'] > df[['Open', 'Close', 'High']].min(axis=1))
    if invalid_low.any():
        errors.append(f"Invalid Low prices in {invalid_low.sum()} rows")
    
    is_valid = len(errors) == 0
    return is_valid, errors


def validate_forecast_horizon(horizon):
    """
    Validate forecast horizon parameter
    
    Args:
        horizon: Forecast horizon string (e.g., '24hrs')
    
    Returns:
        Tuple (is_valid, periods_ahead)
    """
    valid_horizons = {
        '1hr': 1, '3hrs': 3, '6hrs': 6, 
        '12hrs': 12, '24hrs': 24, '48hrs': 48, '72hrs': 72
    }
    
    if horizon not in valid_horizons:
        return False, 0
    
    return True, valid_horizons[horizon]


def validate_symbol(symbol, instrument_type='stocks'):
    """
    Validate financial instrument symbol
    
    Args:
        symbol: Ticker symbol
        instrument_type: Type of instrument (stocks, crypto, forex)
    
    Returns:
        Boolean indicating if symbol is valid
    """
    valid_symbols = {
        'stocks': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NVDA', 'META'],
        'crypto': ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD', 'DOGE-USD'],
        'forex': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'GBPJPY=X']
    }
    
    return symbol in valid_symbols.get(instrument_type, [])


# ============================================================================
# Data Preprocessing Utilities
# ============================================================================
# Assignment Section 2.3: Data preparation for ML models

def normalize_data(data, method='minmax'):
    """
    Normalize data for machine learning
    
    Args:
        data: Array or Series to normalize
        method: Normalization method ('minmax', 'zscore')
    
    Returns:
        Tuple (normalized_data, scaler_params)
    """
    data = np.array(data).reshape(-1, 1)
    
    if method == 'minmax':
        # Min-Max normalization: scale to [0, 1]
        min_val = data.min()
        max_val = data.max()
        normalized = (data - min_val) / (max_val - min_val)
        scaler_params = {'min': min_val, 'max': max_val, 'method': 'minmax'}
    
    elif method == 'zscore':
        # Z-score normalization: mean=0, std=1
        mean_val = data.mean()
        std_val = data.std()
        normalized = (data - mean_val) / std_val
        scaler_params = {'mean': mean_val, 'std': std_val, 'method': 'zscore'}
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized, scaler_params


def denormalize_data(normalized_data, scaler_params):
    """
    Reverse normalization using saved parameters
    
    Args:
        normalized_data: Normalized array
        scaler_params: Parameters from normalize_data function
    
    Returns:
        Original scale data
    """
    method = scaler_params['method']
    
    if method == 'minmax':
        min_val = scaler_params['min']
        max_val = scaler_params['max']
        return normalized_data * (max_val - min_val) + min_val
    
    elif method == 'zscore':
        mean_val = scaler_params['mean']
        std_val = scaler_params['std']
        return normalized_data * std_val + mean_val
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def create_sequences(data, lookback=60):
    """
    Create sequences for time series models (LSTM, GRU)
    
    Args:
        data: Time series data array
        lookback: Number of past timesteps to include
    
    Returns:
        Tuple (X, y) where X is sequences and y is targets
    """
    X, y = [], []
    
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(data[i])
    
    return np.array(X), np.array(y)


# ============================================================================
# Statistical Analysis Functions
# ============================================================================
# Assignment Section 2.3: Statistical computations

def calculate_returns(prices):
    """
    Calculate returns from price series
    
    Args:
        prices: Array or Series of prices
    
    Returns:
        Array of returns
    """
    prices = np.array(prices)
    returns = np.diff(prices) / prices[:-1]
    return returns


def calculate_volatility(prices, window=20):
    """
    Calculate rolling volatility
    
    Args:
        prices: Price series
        window: Rolling window size
    
    Returns:
        Volatility series
    """
    returns = calculate_returns(prices)
    volatility = pd.Series(returns).rolling(window=window).std()
    return volatility


def detect_outliers(data, method='zscore', threshold=3):
    """
    Detect outliers in data
    
    Args:
        data: Array of values
        method: Detection method ('zscore', 'iqr')
        threshold: Threshold for outlier detection
    
    Returns:
        Boolean array indicating outliers
    """
    data = np.array(data)
    
    if method == 'zscore':
        z_scores = np.abs((data - data.mean()) / data.std())
        return z_scores > threshold
    
    elif method == 'iqr':
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - (threshold * iqr)
        upper_bound = q3 + (threshold * iqr)
        return (data < lower_bound) | (data > upper_bound)
    
    else:
        raise ValueError(f"Unknown method: {method}")


# ============================================================================
# Formatting and Display Utilities
# ============================================================================

def format_price(price, currency='USD'):
    """
    Format price for display
    
    Args:
        price: Price value
        currency: Currency symbol
    
    Returns:
        Formatted string
    """
    if currency == 'USD':
        return f"${price:,.2f}"
    elif currency == 'EUR':
        return f"€{price:,.2f}"
    elif currency == 'GBP':
        return f"£{price:,.2f}"
    else:
        return f"{price:,.2f} {currency}"


def format_percentage(value):
    """
    Format percentage for display
    
    Args:
        value: Percentage value (0-100)
    
    Returns:
        Formatted string
    """
    return f"{value:.2f}%"


def format_metric(metric_name, value):
    """
    Format metric for display
    
    Args:
        metric_name: Name of metric (RMSE, MAE, MAPE)
        value: Metric value
    
    Returns:
        Formatted string
    """
    if metric_name.upper() == 'MAPE':
        return f"{value:.2f}%"
    else:
        return f"{value:.4f}"


# ============================================================================
# Date and Time Utilities
# ============================================================================

def get_date_range(start_date, end_date, freq='D'):
    """
    Generate date range
    
    Args:
        start_date: Start date
        end_date: End date
        freq: Frequency ('D' for daily, 'H' for hourly)
    
    Returns:
        DatetimeIndex
    """
    return pd.date_range(start=start_date, end=end_date, freq=freq)


def parse_date_string(date_str):
    """
    Parse date string to datetime object
    
    Args:
        date_str: Date string in various formats
    
    Returns:
        Datetime object
    """
    formats = [
        '%Y-%m-%d',
        '%Y-%m-%d %H:%M:%S',
        '%Y/%m/%d',
        '%d-%m-%Y',
        '%m/%d/%Y'
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    
    raise ValueError(f"Unable to parse date: {date_str}")


# ============================================================================
# Error Handling Utilities
# ============================================================================

class ForecastingError(Exception):
    """Base exception for forecasting application"""
    pass


class DataValidationError(ForecastingError):
    """Exception for data validation errors"""
    pass


class ModelTrainingError(ForecastingError):
    """Exception for model training errors"""
    pass


class DatabaseError(ForecastingError):
    """Exception for database errors"""
    pass


def safe_execute(func, default_return=None, error_message="Error occurred"):
    """
    Safely execute a function and handle errors
    
    Args:
        func: Function to execute
        default_return: Value to return on error
        error_message: Error message to log
    
    Returns:
        Function result or default_return on error
    """
    try:
        return func()
    except Exception as e:
        logger.error(f"{error_message}: {str(e)}")
        return default_return


# ============================================================================
# Model Evaluation Utilities
# ============================================================================

def calculate_all_metrics(actual, predicted):
    """
    Calculate all performance metrics
    Assignment Section 2.3: RMSE, MAE, MAPE, R²
    
    Args:
        actual: Actual values
        predicted: Predicted values
    
    Returns:
        Dictionary with all metrics
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    actual = np.array(actual).flatten()
    predicted = np.array(predicted).flatten()
    
    # Ensure same length
    min_len = min(len(actual), len(predicted))
    actual = actual[:min_len]
    predicted = predicted[:min_len]
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    
    # MAPE (handle division by zero)
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    
    # R² score
    r2 = r2_score(actual, predicted)
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'mape': float(mape),
        'r2': float(r2)
    }


def compare_models(model_results):
    """
    Compare multiple model results
    
    Args:
        model_results: Dictionary of {model_name: metrics_dict}
    
    Returns:
        DataFrame with comparison
    """
    comparison_df = pd.DataFrame(model_results).T
    comparison_df['rank_rmse'] = comparison_df['rmse'].rank()
    comparison_df['rank_mae'] = comparison_df['mae'].rank()
    comparison_df['rank_mape'] = comparison_df['mape'].rank()
    comparison_df['avg_rank'] = comparison_df[['rank_rmse', 'rank_mae', 'rank_mape']].mean(axis=1)
    
    return comparison_df.sort_values('avg_rank')


# ============================================================================
# Export Utilities
# ============================================================================

def export_predictions_to_csv(predictions, filename='predictions.csv'):
    """
    Export predictions to CSV file
    
    Args:
        predictions: Dictionary or DataFrame with predictions
        filename: Output filename
    """
    if isinstance(predictions, dict):
        df = pd.DataFrame(predictions)
    else:
        df = predictions
    
    df.to_csv(filename, index=False)
    logger.info(f"Predictions exported to {filename}")


# ============================================================================
# Unit Tests for Utilities
# ============================================================================

def test_utilities():
    """Test utility functions"""
    print("Testing utility functions...")
    
    # Test OHLC validation
    valid_data = pd.DataFrame({
        'Open': [100, 101, 102],
        'High': [105, 106, 107],
        'Low': [95, 96, 97],
        'Close': [103, 104, 105]
    })
    
    is_valid, errors = validate_ohlc_data(valid_data)
    assert is_valid, f"Valid data marked as invalid: {errors}"
    
    # Test normalization
    data = np.array([1, 2, 3, 4, 5])
    normalized, params = normalize_data(data, method='minmax')
    denormalized = denormalize_data(normalized, params)
    assert np.allclose(data, denormalized.flatten()), "Normalization/denormalization failed"
    
    print("✅ All utility tests passed!")


if __name__ == "__main__":
    test_utilities()