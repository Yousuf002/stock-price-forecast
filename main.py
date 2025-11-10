```python
import numpy as np
from datetime import datetime
from arima_model import ARIMAModel
from lstm_model import LSTMModel
from trading_system import TradingSystem
from adaptive_ensemble import AdaptiveEnsemble

def main():
    # Initialize trading system
    trading_system = TradingSystem(initial_capital=100000)
    
    # Train and evaluate all models
    models_results = {}
    
    print("\n" + "="*80)
    print("TRAINING AND EVALUATING MODELS")
    print("="*80)
    
    # 1. ARIMA Model
    print("\n[1/3] Training ARIMA Model...")
    arima_model = ARIMAModel(order=(5, 1, 0))
    arima_model.train(y_train)
    arima_predictions = arima_model.predict(len(y_test))
    
    # Record predictions
    for pred, actual in zip(arima_predictions, y_test):
        trading_system.record_prediction('arima', pred, actual)
    
    # Simulate trading
    for i in range(1, len(arima_predictions)):
        if arima_predictions[i] > arima_predictions[i-1]:
            trading_system.execute_trade('STOCK', 'BUY', y_test[i], 10, 'arima')
        elif arima_predictions[i] < arima_predictions[i-1]:
            trading_system.execute_trade('STOCK', 'SELL', y_test[i], 10, 'arima')
    
    models_results['arima'] = arima_predictions
    
    # 2. LSTM Model
    print("\n[2/3] Training LSTM Model...")
    lstm_model = LSTMModel(sequence_length=60, lstm_units=50, dropout_rate=0.2)
    
    # Reshape data for LSTM
    X_train_lstm = []
    y_train_lstm = []
    for i in range(60, len(y_train)):
        X_train_lstm.append(y_train[i-60:i])
        y_train_lstm.append(y_train[i])
    X_train_lstm = np.array(X_train_lstm).reshape(-1, 60, 1)
    y_train_lstm = np.array(y_train_lstm)
    
    lstm_model.build_model(input_shape=(60, 1))
    lstm_model.train(X_train_lstm, y_train_lstm, epochs=50, batch_size=32)
    
    # Prepare test data
    X_test_lstm = []
    for i in range(60, len(y_test)):
        X_test_lstm.append(y_test[i-60:i])
    X_test_lstm = np.array(X_test_lstm).reshape(-1, 60, 1)
    
    lstm_predictions = lstm_model.predict(X_test_lstm).flatten()
    
    # Record predictions (align with ARIMA length)
    for pred, actual in zip(lstm_predictions, y_test[60:]):
        trading_system.record_prediction('lstm', pred, actual)
    
    # Simulate trading
    for i in range(1, len(lstm_predictions)):
        if lstm_predictions[i] > lstm_predictions[i-1]:
            trading_system.execute_trade('STOCK', 'BUY', y_test[60+i], 10, 'lstm')
        elif lstm_predictions[i] < lstm_predictions[i-1]:
            trading_system.execute_trade('STOCK', 'SELL', y_test[60+i], 10, 'lstm')
    
    models_results['lstm'] = lstm_predictions
    
    # 3. Adaptive Ensemble
    print("\n[3/3] Training Adaptive Ensemble...")
    ensemble = AdaptiveEnsemble()
    ensemble.add_model(arima_model, weight=0.4)
    ensemble.add_model(lstm_model, weight=0.6)
    
    # Generate ensemble predictions
    ensemble_predictions = []
    for i in range(len(lstm_predictions)):
        arima_pred = arima_predictions[60+i] if 60+i < len(arima_predictions) else arima_predictions[-1]
        lstm_pred = lstm_predictions[i]
        ensemble_pred = ensemble.predict([arima_pred, lstm_pred])
        ensemble_predictions.append(ensemble_pred)
        
        # Record prediction
        trading_system.record_prediction('ensemble', ensemble_pred, y_test[60+i])
    
    # Simulate trading
    for i in range(1, len(ensemble_predictions)):
        if ensemble_predictions[i] > ensemble_predictions[i-1]:
            trading_system.execute_trade('STOCK', 'BUY', y_test[60+i], 10, 'ensemble')
        elif ensemble_predictions[i] < ensemble_predictions[i-1]:
            trading_system.execute_trade('STOCK', 'SELL', y_test[60+i], 10, 'ensemble')
    
    models_results['ensemble'] = ensemble_predictions
    
    # Update portfolio values
    for i in range(len(y_test)):
        portfolio_value = trading_system.get_portfolio_value({'STOCK': y_test[i]})
        trading_system.portfolio_values.append({
            'timestamp': datetime.now(),
            'value': portfolio_value
        })
    
    # Generate Dashboard Reports
    print("\n" + "="*80)
    print("GENERATING DASHBOARD AND REPORTS")
    print("="*80)
    
    # Print text report
    report = trading_system.generate_dashboard_report()
    print(report)
    
    # Save report to file
    with open('d:/sem9/nlp/ass2/outputs/dashboard_report.txt', 'w') as f:
        f.write(report)
    
    # Generate visualizations
    print("\nGenerating comparison charts...")
    trading_system.plot_model_comparison(save_path='d:/sem9/nlp/ass2/outputs/model_comparison.png')
    
    print("\nGenerating portfolio performance charts...")
    trading_system.plot_portfolio_performance(save_path='d:/sem9/nlp/ass2/outputs/portfolio_performance.png')
    
    # Save detailed comparison to CSV
    comparison_df = trading_system.compare_models()
    comparison_df.to_csv('d:/sem9/nlp/ass2/outputs/model_comparison.csv')
    print("\nModel comparison saved to: outputs/model_comparison.csv")
    
    print("\n" + "="*80)
    print("DASHBOARD GENERATION COMPLETE")
    print("="*80)
    print("\nOutputs saved in: d:/sem9/nlp/ass2/outputs/")

if __name__ == "__main__":
    main()
```