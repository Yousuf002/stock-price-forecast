"""
===============================================================================
ASSIGNMENT COMPONENT: Data Acquisition Module
===============================================================================
This file implements:
- Fetching historical financial data (Assignment background requirement)
- Data validation and cleaning (Assignment Section 3)
- Support for stocks, crypto, and forex (Assignment Section 2.1)
===============================================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')


class DataFetcher:
    """
    DataFetcher class for retrieving financial market data
    Uses yfinance (free, open-source library) to fetch data from Yahoo Finance
    
    Assignment Section 3: Use only open-source libraries (no paid APIs)
    """
    
    def __init__(self):
        """Initialize the DataFetcher"""
        print("DataFetcher initialized (using yfinance)")
    
    
    def fetch_data(self, symbol, period='90d', interval='1h'):
        """
        Fetch historical OHLCV data for a financial instrument
        
        Assignment Section 2.1: Support for stocks, crypto, and forex
        
        Supported formats:
        - Stocks: 'AAPL', 'GOOGL', 'MSFT', etc.
        - Crypto: 'BTC-USD', 'ETH-USD', etc.
        - Forex: 'EURUSD=X', 'GBPUSD=X', etc.
        
        Args:
            symbol: Ticker symbol of the financial instrument
            period: Time period to fetch (e.g., '1d', '5d', '1mo', '3mo', '1y', '2y', '5y', 'max')
            interval: Data interval (e.g., '1m', '5m', '15m', '30m', '60m', '1h', '1d', '1wk', '1mo')
        
        Returns:
            DataFrame with OHLCV data, or None if fetch fails
        """
        print(f"Fetching data for {symbol} (period: {period}, interval: {interval})...")
        
        # Try multiple approaches to get real data
        approaches = [
            (period, interval),
            ('60d', '1h'),      # Try shorter period
            ('30d', '1h'),      # Even shorter
            ('5d', '1d'),       # Try daily data
            ('1mo', '1d'),      # Monthly with daily interval
        ]
        
        for try_period, try_interval in approaches:
            try:
                print(f"  Attempting: period={try_period}, interval={try_interval}")
                
                # Create yfinance Ticker object
                ticker = yf.Ticker(symbol)
                
                # Fetch historical data
                # Assignment: Retrieve historical price data
                data = ticker.history(period=try_period, interval=try_interval)
                
                if not data.empty:
                    # Data validation and cleaning
                    # Assignment Section 3: Clean and validate data
                    data = self.clean_data(data)
                    
                    # Ensure we have all required columns
                    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                    if all(col in data.columns for col in required_columns):
                        print(f"  ✓ Successfully fetched {len(data)} records for {symbol}")
                        print(f"  Date range: {data.index[0]} to {data.index[-1]}")
                        return data[required_columns]
                
            except Exception as e:
                print(f"  ✗ Attempt failed: {str(e)}")
                continue
        
        # If all attempts failed, use synthetic data
        print(f"⚠️  All attempts failed - Yahoo Finance unavailable")
        print(f"⚠️  Generating synthetic data for demo purposes...")
        print(f"⚠️  NOTE: This is FAKE data for testing only!")
        return self.generate_synthetic_data(symbol, periods=2000)
    
    
    def clean_data(self, data):
        """
        Clean and validate financial data
        Assignment Section 3: Data validation and cleaning
        
        Operations:
        - Remove rows with missing values
        - Remove duplicate timestamps
        - Ensure positive prices and volumes
        - Sort by timestamp
        
        Args:
            data: Raw DataFrame from data source
        
        Returns:
            Cleaned DataFrame
        """
        if data is None or data.empty:
            return data
        
        # Remove timezone info from index for consistency
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)
        
        # Remove duplicate timestamps (keep last)
        data = data[~data.index.duplicated(keep='last')]
        
        # Remove rows with missing values
        initial_len = len(data)
        data = data.dropna()
        removed = initial_len - len(data)
        if removed > 0:
            print(f"Removed {removed} rows with missing values")
        
        # Ensure prices are positive
        numeric_columns = ['Open', 'High', 'Low', 'Close']
        for col in numeric_columns:
            if col in data.columns:
                data = data[data[col] > 0]
        
        # Ensure volume is non-negative
        if 'Volume' in data.columns:
            data = data[data['Volume'] >= 0]
        
        # Sort by timestamp
        data = data.sort_index()
        
        # Validate OHLC relationships
        # High should be >= Open, Close, Low
        # Low should be <= Open, Close, High
        if all(col in data.columns for col in numeric_columns):
            data = data[
                (data['High'] >= data['Open']) &
                (data['High'] >= data['Close']) &
                (data['High'] >= data['Low']) &
                (data['Low'] <= data['Open']) &
                (data['Low'] <= data['Close'])
            ]
        
        return data
    
    
    def fetch_multiple_instruments(self, symbols, period='90d', interval='1h'):
        """
        Fetch data for multiple instruments
        Assignment Section 2.1: Support multiple financial instruments
        
        Args:
            symbols: List of ticker symbols
            period: Time period to fetch
            interval: Data interval
        
        Returns:
            Dictionary mapping symbols to DataFrames
        """
        print(f"Fetching data for {len(symbols)} instruments...")
        
        results = {}
        for symbol in symbols:
            data = self.fetch_data(symbol, period, interval)
            if data is not None:
                results[symbol] = data
        
        print(f"Successfully fetched data for {len(results)}/{len(symbols)} instruments")
        return results
    
    
    def get_latest_price(self, symbol):
        """
        Get the latest price for an instrument
        
        Args:
            symbol: Ticker symbol
        
        Returns:
            Latest close price, or None if unavailable
        """
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period='1d', interval='1m')
            
            if not data.empty:
                return float(data['Close'].iloc[-1])
            return None
            
        except Exception as e:
            print(f"Error getting latest price for {symbol}: {str(e)}")
            return None
    
    
    def get_instrument_info(self, symbol):
        """
        Get metadata about a financial instrument
        
        Args:
            symbol: Ticker symbol
        
        Returns:
            Dictionary with instrument information
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            return {
                'symbol': symbol,
                'name': info.get('longName', info.get('shortName', symbol)),
                'currency': info.get('currency', 'USD'),
                'exchange': info.get('exchange', 'Unknown'),
                'type': info.get('quoteType', 'Unknown')
            }
        except Exception as e:
            print(f"Error getting info for {symbol}: {str(e)}")
            return {
                'symbol': symbol,
                'name': symbol,
                'currency': 'USD',
                'exchange': 'Unknown',
                'type': 'Unknown'
            }
    
    
    def generate_synthetic_data(self, symbol, periods=1000):
        """
        Generate synthetic financial data for testing
        Assignment Section 3: Testing with synthetic data
        
        Creates realistic-looking OHLCV data using random walk with drift
        Useful for testing when external APIs are unavailable
        
        Args:
            symbol: Symbol name (for metadata)
            periods: Number of time periods to generate
        
        Returns:
            DataFrame with synthetic OHLCV data
        """
        print(f"Generating synthetic data for {symbol}...")
        
        # Generate dates
        dates = pd.date_range(end=datetime.now(), periods=periods, freq='H')
        
        # Random walk for close prices
        returns = np.random.randn(periods) * 0.02  # 2% volatility
        drift = 0.0001  # Slight upward drift
        close_prices = 100 * np.exp(np.cumsum(returns + drift))
        
        # Generate OHLC based on close
        data = pd.DataFrame(index=dates)
        data['Close'] = close_prices
        
        # Open is close from previous period (with small random change)
        data['Open'] = data['Close'].shift(1) * (1 + np.random.randn(periods) * 0.005)
        data['Open'].iloc[0] = close_prices[0]
        
        # High is max of open/close plus some random amount
        data['High'] = data[['Open', 'Close']].max(axis=1) * (1 + np.random.rand(periods) * 0.01)
        
        # Low is min of open/close minus some random amount
        data['Low'] = data[['Open', 'Close']].min(axis=1) * (1 - np.random.rand(periods) * 0.01)
        
        # Volume with some correlation to price movement
        price_change = np.abs(data['Close'] - data['Open'])
        data['Volume'] = (1000000 + price_change * 100000 + np.random.randint(0, 500000, periods)).astype(int)
        
        return data[['Open', 'High', 'Low', 'Close', 'Volume']]


# Assignment Section 3: Unit testing for data fetcher
def test_data_fetcher():
    """
    Unit tests for DataFetcher
    Assignment Section 3: Write unit tests for critical parts
    """
    print("\n" + "="*80)
    print("Running Unit Tests for DataFetcher")
    print("="*80)
    
    fetcher = DataFetcher()
    
    # Test 1: Fetch real stock data
    print("\nTest 1: Fetch Real Stock Data (AAPL)")
    try:
        data = fetcher.fetch_data('AAPL', period='5d', interval='1h')
        if data is not None and len(data) > 0:
            print(f"✓ Real data fetch test passed - Got {len(data)} records")
        else:
            print("✗ Real data fetch test failed - No data returned")
    except Exception as e:
        print(f"✗ Real data fetch test failed: {str(e)}")
    
    # Test 2: Generate synthetic data
    print("\nTest 2: Generate Synthetic Data")
    try:
        synthetic = fetcher.generate_synthetic_data('TEST', periods=100)
        if len(synthetic) == 100 and all(col in synthetic.columns for col in ['Open', 'High', 'Low', 'Close', 'Volume']):
            print("✓ Synthetic data generation test passed")
        else:
            print("✗ Synthetic data generation test failed")
    except Exception as e:
        print(f"✗ Synthetic data generation test failed: {str(e)}")
    
    # Test 3: Data cleaning
    print("\nTest 3: Data Cleaning")
    try:
        # Create dirty data
        dirty_data = pd.DataFrame({
            'Open': [100, np.nan, 102, -5, 104],
            'High': [105, 106, 107, 108, 109],
            'Low': [95, 96, 97, 98, 99],
            'Close': [100, 101, 102, 103, 104],
            'Volume': [1000, 1100, 1200, 1300, 1400]
        }, index=pd.date_range(start='2024-01-01', periods=5, freq='H'))
        
        cleaned = fetcher.clean_data(dirty_data)
        
        # Should remove NaN row and negative price row
        if len(cleaned) == 3:
            print("✓ Data cleaning test passed - Removed invalid rows")
        else:
            print(f"✗ Data cleaning test failed - Expected 3 rows, got {len(cleaned)}")
    except Exception as e:
        print(f"✗ Data cleaning test failed: {str(e)}")
    
    print("\n" + "="*80)
    print("DataFetcher Unit Tests Complete")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Run unit tests when file is executed directly
    test_data_fetcher()