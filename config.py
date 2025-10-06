"""
===============================================================================
ASSIGNMENT COMPONENT: Configuration Management
===============================================================================
This file implements:
- Centralized configuration management (Assignment Section 3)
- Environment-specific settings
- Model hyperparameters
- Database configuration
===============================================================================
"""

import os
from datetime import timedelta


class Config:
    """
    Base configuration class
    Assignment Section 3: Clean code practices - centralized configuration
    """
    
    # ============================================================================
    # Flask Application Settings
    # ============================================================================
    # Assignment Section 2.1: Flask configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    FLASK_APP = 'app.py'
    FLASK_ENV = os.environ.get('FLASK_ENV') or 'development'
    
    # Server settings
    HOST = '0.0.0.0'
    PORT = 5000
    DEBUG = True
    
    # ============================================================================
    # Database Configuration
    # ============================================================================
    # Assignment Section 2.2: Database settings
    DATABASE_PATH = os.environ.get('DATABASE_PATH') or 'forecasting.db'
    DATABASE_BACKUP_ENABLED = True
    DATABASE_CLEANUP_DAYS = 30  # Clean predictions older than 30 days
    
    # ============================================================================
    # Data Fetching Configuration
    # ============================================================================
    # Assignment: Data acquisition settings
    DATA_SOURCE = 'yfinance'  # Using yfinance (free, open-source)
    DEFAULT_PERIOD = '90d'    # Default historical data period
    DEFAULT_INTERVAL = '1h'   # Default data interval
    
    # Supported instruments
    SUPPORTED_STOCKS = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NVDA', 'META']
    SUPPORTED_CRYPTO = ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD', 'DOGE-USD']
    SUPPORTED_FOREX = ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'GBPJPY=X']
    
    # ============================================================================
    # Model Configuration - Traditional Methods
    # ============================================================================
    # Assignment Section 2.3: ARIMA model settings
    
    # ARIMA parameters (p, d, q)
    ARIMA_ORDER = (5, 1, 0)  # p=5 (autoregressive), d=1 (differencing), q=0 (moving average)
    
    # Moving Average window
    MA_WINDOW = 20  # 20-period moving average
    
    # Exponential Smoothing
    EXP_SMOOTHING_SEASONAL_PERIODS = 24  # For hourly data, 24 hours = 1 day
    
    # ============================================================================
    # Model Configuration - Neural Networks
    # ============================================================================
    # Assignment Section 2.3: LSTM/GRU model settings
    
    # LSTM Architecture
    LSTM_UNITS_LAYER1 = 50      # Number of units in first LSTM layer
    LSTM_UNITS_LAYER2 = 50      # Number of units in second LSTM layer
    LSTM_DROPOUT = 0.2          # Dropout rate to prevent overfitting
    LSTM_LOOKBACK = 60          # Number of past timesteps to use for prediction
    LSTM_EPOCHS = 50            # Training epochs (reduce for faster training)
    LSTM_BATCH_SIZE = 32        # Batch size for training
    LSTM_LEARNING_RATE = 0.001  # Adam optimizer learning rate
    
    # GRU Architecture (similar to LSTM but simpler)
    GRU_UNITS_LAYER1 = 50
    GRU_UNITS_LAYER2 = 50
    GRU_DROPOUT = 0.2
    GRU_LOOKBACK = 60
    GRU_EPOCHS = 50
    GRU_BATCH_SIZE = 32
    GRU_LEARNING_RATE = 0.001
    
    # Training settings
    VALIDATION_SPLIT = 0.2      # Use 20% of data for validation
    EARLY_STOPPING_PATIENCE = 5 # Stop if no improvement for 5 epochs
    
    # ============================================================================
    # Ensemble Configuration
    # ============================================================================
    # Assignment Section 2.3: Ensemble model settings
    
    # Weights for ensemble (must sum to 1.0)
    ENSEMBLE_WEIGHTS = {
        'arima': 0.5,  # 50% weight to ARIMA predictions
        'lstm': 0.5    # 50% weight to LSTM predictions
    }
    
    # Alternative ensemble methods
    ENSEMBLE_METHOD = 'weighted_average'  # Options: weighted_average, median, max, min
    
    # ============================================================================
    # Forecast Horizons
    # ============================================================================
    # Assignment Section 2.1: Available forecast horizons
    
    FORECAST_HORIZONS = {
        '1hr': 1,
        '3hrs': 3,
        '6hrs': 6,
        '12hrs': 12,
        '24hrs': 24,
        '48hrs': 48,
        '72hrs': 72
    }
    
    # Maximum forecast horizon (in hours)
    MAX_FORECAST_HORIZON = 168  # 1 week
    
    # ============================================================================
    # Performance Metrics
    # ============================================================================
    # Assignment Section 2.3: Metrics configuration
    
    # Metrics to calculate
    METRICS_ENABLED = ['rmse', 'mae', 'mape', 'r2']
    
    # Acceptable performance thresholds (for monitoring)
    METRICS_THRESHOLDS = {
        'rmse': 10.0,    # RMSE should be < 10.0 for good performance
        'mae': 8.0,      # MAE should be < 8.0
        'mape': 5.0      # MAPE should be < 5% for excellent performance
    }
    
    # ============================================================================
    # Visualization Settings
    # ============================================================================
    # Assignment Section 2.4: Chart configuration
    
    # Candlestick chart settings
    CHART_HEIGHT = 600
    CHART_WIDTH = 1200
    
    # Number of historical periods to display
    CHART_HISTORY_PERIODS = 60
    
    # Chart colors
    CHART_COLORS = {
        'increasing': '#26a69a',  # Green for price increases
        'decreasing': '#ef5350',  # Red for price decreases
        'forecast': '#ff9800',    # Orange for forecast line
        'background': '#f8f9fa'
    }
    
    # ============================================================================
    # API Rate Limiting
    # ============================================================================
    # Prevent abuse of the API
    
    API_RATE_LIMIT = 100  # Maximum requests per hour
    API_RATE_LIMIT_STORAGE = 'memory'  # Options: memory, redis
    
    # ============================================================================
    # Caching Configuration
    # ============================================================================
    # Cache settings to improve performance
    
    CACHE_ENABLED = True
    CACHE_TYPE = 'simple'  # Options: simple, redis, memcached
    CACHE_DEFAULT_TIMEOUT = 300  # 5 minutes
    
    # Cache historical data for this duration
    CACHE_HISTORICAL_DATA_TIMEOUT = 3600  # 1 hour
    
    # ============================================================================
    # Logging Configuration
    # ============================================================================
    # Assignment Section 3: Application logging
    
    LOG_LEVEL = os.environ.get('LOG_LEVEL') or 'INFO'
    LOG_FILE = 'forecasting.log'
    LOG_MAX_BYTES = 10485760  # 10MB
    LOG_BACKUP_COUNT = 5
    
    # ============================================================================
    # Testing Configuration
    # ============================================================================
    # Assignment Section 3: Testing settings
    
    TESTING = False
    TESTING_DATABASE = 'test_forecasting.db'
    TESTING_DATA_SIZE = 100  # Use smaller datasets for testing
    TESTING_EPOCHS = 5       # Use fewer epochs for faster testing
    
    # ============================================================================
    # Feature Flags
    # ============================================================================
    # Enable/disable features
    
    FEATURES = {
        'arima_model': True,
        'lstm_model': True,
        'gru_model': True,
        'ensemble_model': True,
        'real_time_updates': False,  # Future feature
        'user_authentication': False,  # Future feature
        'export_predictions': True
    }


class DevelopmentConfig(Config):
    """
    Development environment configuration
    Assignment Section 3: Environment-specific settings
    """
    DEBUG = True
    FLASK_ENV = 'development'
    
    # Use fewer epochs for faster development
    LSTM_EPOCHS = 20
    GRU_EPOCHS = 20
    
    # More verbose logging
    LOG_LEVEL = 'DEBUG'


class ProductionConfig(Config):
    """
    Production environment configuration
    Assignment Section 3: Production settings
    """
    DEBUG = False
    FLASK_ENV = 'production'
    
    # Use strong secret key in production
    SECRET_KEY = os.environ.get('SECRET_KEY') or os.urandom(32).hex()
    
    # Disable testing features
    TESTING = False
    
    # Production database
    DATABASE_PATH = os.environ.get('DATABASE_PATH') or '/data/forecasting.db'
    
    # Less verbose logging
    LOG_LEVEL = 'WARNING'
    
    # Enable rate limiting in production
    API_RATE_LIMIT = 50  # More restrictive in production


class TestingConfig(Config):
    """
    Testing environment configuration
    Assignment Section 3: Testing-specific settings
    """
    TESTING = True
    DEBUG = True
    
    # Use test database
    DATABASE_PATH = 'test_forecasting.db'
    
    # Use minimal settings for fast tests
    LSTM_EPOCHS = 5
    GRU_EPOCHS = 5
    LSTM_LOOKBACK = 20
    
    # Disable caching during tests
    CACHE_ENABLED = False


# ============================================================================
# Configuration Dictionary
# ============================================================================
# Assignment Section 3: Easy configuration switching

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}


def get_config(env=None):
    """
    Get configuration object based on environment
    
    Args:
        env: Environment name ('development', 'production', 'testing')
    
    Returns:
        Configuration class
    """
    if env is None:
        env = os.environ.get('FLASK_ENV', 'development')
    
    return config.get(env, config['default'])


# ============================================================================
# Usage Examples
# ============================================================================
"""
# In app.py:
from config import get_config

config = get_config()
app.config.from_object(config)

# Access configuration:
db_path = config.DATABASE_PATH
lstm_epochs = config.LSTM_EPOCHS

# For production:
export FLASK_ENV=production
python app.py
"""