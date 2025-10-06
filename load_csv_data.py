"""
===============================================================================
CSV Data Loader - Load Real Historical Data from CSV Files
===============================================================================
Download CSV files from Yahoo Finance manually and use this to load them
Usage: python load_csv_data.py AAPL.csv AAPL
===============================================================================
"""

import sys
import pandas as pd
from database import Database

def load_csv_to_database(csv_file, symbol):
    """
    Load historical data from CSV file into database
    
    Args:
        csv_file: Path to CSV file downloaded from Yahoo Finance
        symbol: Stock symbol (e.g., 'AAPL')
    """
    print("="*80)
    print(f"Loading Real Data from CSV: {csv_file}")
    print("="*80)
    
    try:
        # Read CSV file
        print(f"\n1. Reading CSV file...")
        df = pd.read_csv(csv_file)
        
        print(f"   ✓ Loaded {len(df)} rows")
        print(f"   Columns: {list(df.columns)}")
        
        # Yahoo Finance CSV format has these columns:
        # Date, Open, High, Low, Close, Adj Close, Volume
        
        # Ensure we have required columns
        required = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in df.columns for col in required):
            print(f"   ✗ Missing required columns!")
            print(f"   Required: {required}")
            return False
        
        # Convert Date to datetime and set as index
        print(f"\n2. Processing data...")
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        
        # Select only OHLCV columns
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Remove any NaN values
        df = df.dropna()
        
        print(f"   ✓ Processed {len(df)} valid rows")
        print(f"   Date range: {df.index[0]} to {df.index[-1]}")
        
        # Initialize database
        print(f"\n3. Storing in database...")
        db = Database()
        db.initialize_database()
        
        # Store data
        db.store_historical_data(symbol, df)
        
        print(f"\n{'='*80}")
        print(f"✅ Successfully loaded REAL data for {symbol}")
        print(f"{'='*80}")
        print(f"\nYou can now use this data in the app!")
        print(f"The app will use this real historical data instead of synthetic data.")
        print("="*80)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error loading CSV: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function"""
    if len(sys.argv) < 3:
        print("Usage: python load_csv_data.py <csv_file> <symbol>")
        print("\nExample:")
        print("  python load_csv_data.py AAPL.csv AAPL")
        print("\nHow to get CSV files:")
        print("  1. Go to https://finance.yahoo.com/quote/AAPL/history")
        print("  2. Click 'Download' button")
        print("  3. Save CSV file")
        print("  4. Run this script")
        sys.exit(1)
    
    csv_file = sys.argv[1]
    symbol = sys.argv[2]
    
    success = load_csv_to_database(csv_file, symbol)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()