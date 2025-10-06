"""
===============================================================================
ASSIGNMENT COMPONENT: Back-end Database
===============================================================================
This file implements:
- Database storage for historical data (Assignment Section 2.2)
- Database storage for predictions (Assignment Section 2.2)
- Schema definition for prices and forecasts (Assignment Section 3)
- Database queries and CRUD operations (Assignment Section 2.2)
===============================================================================
"""

import sqlite3
import pandas as pd
import json
from datetime import datetime, timedelta
import os


class Database:
    """
    Database class for managing historical prices and forecast predictions
    Assignment Section 2.2: Backend database (using SQLite for simplicity and portability)
    
    SQLite chosen because:
    - No external server required (easy setup per Assignment Section 3)
    - Single file database (portable across machines)
    - Full SQL support
    - Perfect for development and moderate data volumes
    """
    
    def __init__(self, db_path='forecasting.db'):
        """
        Initialize database connection
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        print(f"Database initialized at: {db_path}")
    
    
    def get_connection(self):
        """
        Create and return database connection
        
        Returns:
            SQLite connection object
        """
        return sqlite3.connect(self.db_path)
    
    
    def initialize_database(self):
        """
        Create database tables with proper schema
        Assignment Section 3: Clearly define schema/tables for storing data
        
        Creates three tables:
        1. historical_prices: Stores OHLCV data for financial instruments
        2. predictions: Stores model predictions and forecasts
        3. model_performance: Stores model evaluation metrics
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Assignment Section 2.2: Table for historical price data (OHLCV)
        # Schema: Symbol, Timestamp, Open, High, Low, Close, Volume
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS historical_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(symbol, timestamp)
            )
        ''')
        
        # Create index for faster queries on symbol and timestamp
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_symbol_timestamp 
            ON historical_prices(symbol, timestamp DESC)
        ''')
        
        # Assignment Section 2.2: Table for storing predictions/forecasts
        # Schema: Symbol, Model Type, Forecast Data, Metadata
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                model_type TEXT NOT NULL,
                horizon TEXT NOT NULL,
                forecast_timestamp DATETIME NOT NULL,
                prediction_data TEXT NOT NULL,
                metrics TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create index for faster queries on predictions
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_predictions_symbol 
            ON predictions(symbol, created_at DESC)
        ''')
        
        # Assignment Section 2.3: Table for model performance metrics
        # Schema: Model name, metrics, evaluation timestamp
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                model_type TEXT NOT NULL,
                rmse REAL,
                mae REAL,
                mape REAL,
                evaluated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        
        print("Database tables created successfully!")
        print("Tables: historical_prices, predictions, model_performance")
    
    
    def store_historical_data(self, symbol, data):
        """
        Store historical OHLCV data in database
        Assignment Section 2.2: Store curated datasets in database
        
        Args:
            symbol: Financial instrument symbol (e.g., 'AAPL', 'BTC-USD')
            data: DataFrame with OHLCV columns and datetime index
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Convert DataFrame to records for insertion
        records_inserted = 0
        records_updated = 0
        
        for timestamp, row in data.iterrows():
            try:
                # Try to insert new record
                cursor.execute('''
                    INSERT INTO historical_prices 
                    (symbol, timestamp, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    symbol,
                    timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    float(row['Open']),
                    float(row['High']),
                    float(row['Low']),
                    float(row['Close']),
                    int(row['Volume'])
                ))
                records_inserted += 1
            except sqlite3.IntegrityError:
                # Record already exists, update it
                cursor.execute('''
                    UPDATE historical_prices
                    SET open=?, high=?, low=?, close=?, volume=?
                    WHERE symbol=? AND timestamp=?
                ''', (
                    float(row['Open']),
                    float(row['High']),
                    float(row['Low']),
                    float(row['Close']),
                    int(row['Volume']),
                    symbol,
                    timestamp.strftime('%Y-%m-%d %H:%M:%S')
                ))
                records_updated += 1
        
        conn.commit()
        conn.close()
        
        print(f"Stored historical data for {symbol}: {records_inserted} new, {records_updated} updated")
    
    
    def get_historical_data(self, symbol, days=90):
        """
        Retrieve historical data from database
        Assignment Section 2.2: Query historical data from database
        
        Args:
            symbol: Financial instrument symbol
            days: Number of days of historical data to retrieve
        
        Returns:
            DataFrame with OHLCV data, or None if no data found
        """
        conn = self.get_connection()
        
        # Calculate date threshold
        date_threshold = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
        
        # Query historical data
        query = '''
            SELECT timestamp, open, high, low, close, volume
            FROM historical_prices
            WHERE symbol = ? AND timestamp >= ?
            ORDER BY timestamp ASC
        '''
        
        try:
            df = pd.read_sql_query(query, conn, params=(symbol, date_threshold))
            
            if len(df) == 0:
                conn.close()
                return None
            
            # Convert timestamp to datetime and set as index
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            
            # Rename columns to match expected format
            df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            
            conn.close()
            
            print(f"Retrieved {len(df)} historical records for {symbol}")
            return df
            
        except Exception as e:
            print(f"Error retrieving historical data: {str(e)}")
            conn.close()
            return None
    
    
    def store_prediction(self, prediction_data):
        """
        Store model predictions in database
        Assignment Section 2.2: Store generated predictions in database
        
        Args:
            prediction_data: Dictionary containing:
                - symbol: Financial instrument
                - model_type: Type of model used (ARIMA, LSTM, ensemble)
                - horizon: Forecast horizon
                - predictions: List of predicted values
                - metrics: Performance metrics dictionary
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Convert predictions and metrics to JSON strings for storage
        predictions_json = json.dumps(prediction_data.get('predictions', []))
        metrics_json = json.dumps(prediction_data.get('metrics', {}))
        
        cursor.execute('''
            INSERT INTO predictions 
            (symbol, model_type, horizon, forecast_timestamp, prediction_data, metrics)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            prediction_data['symbol'],
            prediction_data['model_type'],
            prediction_data['horizon'],
            prediction_data['timestamp'],
            predictions_json,
            metrics_json
        ))
        
        # Also store metrics in model_performance table
        # Assignment Section 2.3: Track model performance over time
        metrics = prediction_data.get('metrics', {})
        if metrics:
            cursor.execute('''
                INSERT INTO model_performance
                (symbol, model_type, rmse, mae, mape)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                prediction_data['symbol'],
                prediction_data['model_type'],
                metrics.get('rmse'),
                metrics.get('mae'),
                metrics.get('mape')
            ))
        
        conn.commit()
        conn.close()
        
        print(f"Stored prediction for {prediction_data['symbol']} using {prediction_data['model_type']}")
    
    
    def get_recent_predictions(self, symbol, limit=10):
        """
        Retrieve recent predictions for a symbol
        Assignment Section 2.3: Access historical predictions for analysis
        
        Args:
            symbol: Financial instrument symbol
            limit: Maximum number of predictions to retrieve
        
        Returns:
            List of prediction dictionaries
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT model_type, horizon, forecast_timestamp, prediction_data, metrics, created_at
            FROM predictions
            WHERE symbol = ?
            ORDER BY created_at DESC
            LIMIT ?
        ''', (symbol, limit))
        
        rows = cursor.fetchall()
        conn.close()
        
        predictions = []
        for row in rows:
            predictions.append({
                'model_type': row[0],
                'horizon': row[1],
                'forecast_timestamp': row[2],
                'predictions': json.loads(row[3]),
                'metrics': json.loads(row[4]) if row[4] else {},
                'created_at': row[5]
            })
        
        return predictions
    
    
    def get_model_performance(self, symbol=None, model_type=None):
        """
        Get model performance statistics
        Assignment Section 2.3: Compare model performance
        
        Args:
            symbol: Optional symbol filter
            model_type: Optional model type filter
        
        Returns:
            DataFrame with performance metrics
        """
        conn = self.get_connection()
        
        query = 'SELECT * FROM model_performance WHERE 1=1'
        params = []
        
        if symbol:
            query += ' AND symbol = ?'
            params.append(symbol)
        
        if model_type:
            query += ' AND model_type = ?'
            params.append(model_type)
        
        query += ' ORDER BY evaluated_at DESC'
        
        df = pd.read_sql_query(query, conn, params=params if params else None)
        conn.close()
        
        return df
    
    
    def clear_old_predictions(self, days=30):
        """
        Clean up old predictions to manage database size
        Assignment Section 3: Database maintenance
        
        Args:
            days: Delete predictions older than this many days
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        date_threshold = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
        
        cursor.execute('''
            DELETE FROM predictions
            WHERE created_at < ?
        ''', (date_threshold,))
        
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        
        print(f"Deleted {deleted} old predictions")
        return deleted


# Assignment Section 3: Unit testing for database operations
def test_database():
    """
    Unit tests for database operations
    Assignment Section 3: Write unit tests for critical parts
    """
    print("\n" + "="*80)
    print("Running Unit Tests for Database Operations")
    print("="*80)
    
    # Create test database
    test_db = Database('test_forecasting.db')
    test_db.initialize_database()
    
    # Test 1: Store and retrieve historical data
    print("\nTest 1: Store and Retrieve Historical Data")
    test_data = pd.DataFrame({
        'Open': [100, 101, 102],
        'High': [105, 106, 107],
        'Low': [95, 96, 97],
        'Close': [100, 101, 102],
        'Volume': [1000, 1100, 1200]
    }, index=pd.date_range(start='2024-01-01', periods=3, freq='D'))
    
    test_db.store_historical_data('TEST', test_data)
    retrieved = test_db.get_historical_data('TEST', days=30)
    
    if retrieved is not None and len(retrieved) == 3:
        print("✓ Historical data test passed")
    else:
        print("✗ Historical data test failed")
    
    # Test 2: Store and retrieve predictions
    print("\nTest 2: Store and Retrieve Predictions")
    prediction = {
        'symbol': 'TEST',
        'model_type': 'test_model',
        'horizon': '24hrs',
        'timestamp': datetime.now().isoformat(),
        'predictions': [100, 101, 102],
        'metrics': {'rmse': 1.5, 'mae': 1.2, 'mape': 2.0}
    }
    
    test_db.store_prediction(prediction)
    predictions = test_db.get_recent_predictions('TEST', limit=5)
    
    if len(predictions) > 0:
        print("✓ Prediction storage test passed")
    else:
        print("✗ Prediction storage test failed")
    
    # Clean up test database
    os.remove('test_forecasting.db')
    
    print("\n" + "="*80)
    print("Database Unit Tests Complete")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Run unit tests when file is executed directly
    test_database()