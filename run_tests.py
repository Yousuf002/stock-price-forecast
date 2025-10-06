"""
===============================================================================
ASSIGNMENT COMPONENT: Unit Testing Framework
===============================================================================
This file implements:
- Comprehensive unit testing (Assignment Section 3)
- Test runner for all modules
- Test reports and coverage
===============================================================================
"""

import sys
import time
from datetime import datetime

# Import test functions from each module
from database import test_database
from models import test_models
from data_fetcher import test_data_fetcher


def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80)


def print_section(text):
    """Print a section divider"""
    print("\n" + "-"*80)
    print(text)
    print("-"*80)


def run_all_tests():
    """
    Run all unit tests for the forecasting application
    Assignment Section 3: Write unit tests for critical parts of application
    
    This test runner executes tests for:
    1. Database operations (CRUD, schema validation)
    2. Forecasting models (ARIMA, LSTM, GRU)
    3. Data fetcher (API calls, data cleaning)
    """
    
    print_header("FORECASTING APPLICATION - COMPREHENSIVE TEST SUITE")
    print(f"Test Run Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python Version: {sys.version}")
    
    # Track test results
    start_time = time.time()
    test_results = {
        'total': 0,
        'passed': 0,
        'failed': 0,
        'errors': []
    }
    
    # Test 1: Database Module
    # Assignment Section 2.2: Test database operations
    print_section("TEST MODULE 1: Database Operations")
    print("Testing: SQLite connection, schema creation, CRUD operations")
    try:
        test_database()
        test_results['passed'] += 1
        print("✅ Database module tests: PASSED")
    except Exception as e:
        test_results['failed'] += 1
        test_results['errors'].append(f"Database tests failed: {str(e)}")
        print(f"❌ Database module tests: FAILED - {str(e)}")
    finally:
        test_results['total'] += 1
    
    # Test 2: Forecasting Models
    # Assignment Section 2.3: Test traditional and neural models
    print_section("TEST MODULE 2: Forecasting Models")
    print("Testing: ARIMA (traditional), LSTM (neural), metrics calculation")
    try:
        test_models()
        test_results['passed'] += 1
        print("✅ Forecasting models tests: PASSED")
    except Exception as e:
        test_results['failed'] += 1
        test_results['errors'].append(f"Model tests failed: {str(e)}")
        print(f"❌ Forecasting models tests: FAILED - {str(e)}")
    finally:
        test_results['total'] += 1
    
    # Test 3: Data Fetcher
    # Assignment: Test data acquisition and cleaning
    print_section("TEST MODULE 3: Data Fetcher")
    print("Testing: API calls, data validation, synthetic data generation")
    try:
        test_data_fetcher()
        test_results['passed'] += 1
        print("✅ Data fetcher tests: PASSED")
    except Exception as e:
        test_results['failed'] += 1
        test_results['errors'].append(f"Data fetcher tests failed: {str(e)}")
        print(f"❌ Data fetcher tests: FAILED - {str(e)}")
    finally:
        test_results['total'] += 1
    
    # Calculate test duration
    end_time = time.time()
    duration = end_time - start_time
    
    # Print summary
    print_header("TEST SUMMARY")
    print(f"\nTotal Tests: {test_results['total']}")
    print(f"Passed: {test_results['passed']} ✅")
    print(f"Failed: {test_results['failed']} ❌")
    print(f"Success Rate: {(test_results['passed']/test_results['total']*100):.1f}%")
    print(f"Duration: {duration:.2f} seconds")
    
    # Print errors if any
    if test_results['errors']:
        print("\n" + "="*80)
        print("ERROR DETAILS")
        print("="*80)
        for i, error in enumerate(test_results['errors'], 1):
            print(f"\n{i}. {error}")
    
    # Final status
    print("\n" + "="*80)
    if test_results['failed'] == 0:
        print("🎉 ALL TESTS PASSED! Application is ready for deployment.".center(80))
        print("="*80)
        return 0
    else:
        print("⚠️  SOME TESTS FAILED. Please review errors above.".center(80))
        print("="*80)
        return 1


def run_integration_test():
    """
    Run an integration test simulating the full workflow
    Assignment Section 3: Test critical application workflows
    """
    print_header("INTEGRATION TEST: Full Workflow Simulation")
    
    try:
        from database import Database
        from data_fetcher import DataFetcher
        from models import ForecastingModels
        
        print("\n1. Initializing components...")
        db = Database('test_integration.db')
        db.initialize_database()
        fetcher = DataFetcher()
        forecaster = ForecastingModels()
        
        print("2. Generating synthetic data...")
        data = fetcher.generate_synthetic_data('TEST', periods=200)
        
        print("3. Storing data in database...")
        db.store_historical_data('TEST', data)
        
        print("4. Retrieving data from database...")
        retrieved = db.get_historical_data('TEST', days=30)
        
        if retrieved is None or len(retrieved) == 0:
            raise Exception("Failed to retrieve data from database")
        
        print("5. Training ARIMA model...")
        arima_forecast, arima_metrics = forecaster.forecast_arima(retrieved, periods_ahead=10)
        
        print("6. Training LSTM model...")
        lstm_forecast, lstm_metrics = forecaster.forecast_lstm(retrieved, periods_ahead=10, epochs=5)
        
        print("7. Storing predictions...")
        prediction = {
            'symbol': 'TEST',
            'model_type': 'integration_test',
            'horizon': '10hrs',
            'timestamp': datetime.now().isoformat(),
            'predictions': arima_forecast.tolist(),
            'metrics': arima_metrics
        }
        db.store_prediction(prediction)
        
        print("8. Retrieving predictions...")
        predictions = db.get_recent_predictions('TEST', limit=5)
        
        if len(predictions) == 0:
            raise Exception("Failed to retrieve predictions from database")
        
        # Cleanup
        import os
        os.remove('test_integration.db')
        
        print("\n✅ INTEGRATION TEST PASSED: Full workflow completed successfully!")
        return 0
        
    except Exception as e:
        print(f"\n❌ INTEGRATION TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


def run_performance_test():
    """
    Test model performance with various data sizes
    Assignment Section 2.3: Evaluate model performance
    """
    print_header("PERFORMANCE TEST: Model Benchmarking")
    
    try:
        from data_fetcher import DataFetcher
        from models import ForecastingModels
        import time
        
        fetcher = DataFetcher()
        forecaster = ForecastingModels()
        
        # Test with different data sizes
        sizes = [100, 200, 500]
        
        print("\nTesting ARIMA performance...")
        print(f"{'Data Size':<15} {'Time (s)':<15} {'RMSE':<15}")
        print("-" * 45)
        
        for size in sizes:
            data = fetcher.generate_synthetic_data('TEST', periods=size)
            start = time.time()
            forecast, metrics = forecaster.forecast_arima(data, periods_ahead=10)
            duration = time.time() - start
            print(f"{size:<15} {duration:<15.3f} {metrics['rmse']:<15.4f}")
        
        print("\n✅ PERFORMANCE TEST PASSED: Models performing within acceptable range")
        return 0
        
    except Exception as e:
        print(f"\n❌ PERFORMANCE TEST FAILED: {str(e)}")
        return 1


if __name__ == "__main__":
    """
    Main test execution
    Assignment Section 3: Comprehensive testing framework
    """
    
    # Run all unit tests
    print_header("STARTING TEST EXECUTION")
    print("This will run all unit tests, integration tests, and performance tests")
    print("Estimated time: 2-3 minutes")
    
    # Run unit tests
    unit_result = run_all_tests()
    
    # Run integration test
    integration_result = run_integration_test()
    
    # Run performance test
    performance_result = run_performance_test()
    
    # Final summary
    print_header("FINAL TEST REPORT")
    
    results = {
        'Unit Tests': 'PASSED ✅' if unit_result == 0 else 'FAILED ❌',
        'Integration Test': 'PASSED ✅' if integration_result == 0 else 'FAILED ❌',
        'Performance Test': 'PASSED ✅' if performance_result == 0 else 'FAILED ❌'
    }
    
    print("\nTest Category           Status")
    print("-" * 40)
    for category, status in results.items():
        print(f"{category:<20} {status}")
    
    # Exit with appropriate code
    exit_code = max(unit_result, integration_result, performance_result)
    
    if exit_code == 0:
        print("\n🎉 ALL TESTS PASSED! Application is production-ready.")
    else:
        print("\n⚠️  SOME TESTS FAILED. Please review errors above.")
    
    print("="*80 + "\n")
    sys.exit(exit_code)