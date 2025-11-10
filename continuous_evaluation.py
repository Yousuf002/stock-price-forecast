"""
===============================================================================
ASSIGNMENT 3 COMPONENT: Continuous Evaluation and Monitoring
===============================================================================
This file implements:
- Continuous evaluation of predictions against ground truth
- Real-time metric tracking (MAE, RMSE, MAPE)
- Prediction error analysis
- Dashboard data generation for visualization
- Automated alerts for performance degradation
===============================================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import os
from collections import deque
from sklearn.metrics import mean_squared_error, mean_absolute_error


class ContinuousEvaluator:
    """
    Continuously evaluates model predictions against actual prices
    Tracks performance metrics over time and generates monitoring data
    """
    
    def __init__(self, evaluation_dir='evaluations', window_size=100):
        """
        Initialize continuous evaluator
        
        Args:
            evaluation_dir: Directory to store evaluation results
            window_size: Size of rolling window for metrics
        """
        self.evaluation_dir = evaluation_dir
        self.window_size = window_size
        
        # Create evaluation directory
        os.makedirs(evaluation_dir, exist_ok=True)
        
        # Track ongoing evaluations
        self.evaluations = {}  # symbol -> list of evaluation records
        self.prediction_queue = {}  # symbol -> queue of pending predictions
        
        # Performance thresholds for alerts
        self.thresholds = {
            'rmse': 10.0,
            'mae': 8.0,
            'mape': 5.0
        }
        
        print(f"ContinuousEvaluator initialized - Directory: {evaluation_dir}")
    
    
    def register_prediction(self, symbol, prediction_data):
        """
        Register a new prediction for later evaluation
        
        Args:
            symbol: Financial instrument symbol
            prediction_data: Dictionary with prediction info:
                - timestamp: When prediction was made
                - forecast_timestamps: List of future timestamps
                - predicted_values: List of predicted prices
                - model_type: Model used for prediction
                - horizon: Forecast horizon
        """
        if symbol not in self.prediction_queue:
            self.prediction_queue[symbol] = deque(maxlen=1000)
        
        self.prediction_queue[symbol].append({
            'prediction_timestamp': prediction_data['timestamp'],
            'forecast_timestamps': prediction_data['forecast_timestamps'],
            'predicted_values': prediction_data['predicted_values'],
            'model_type': prediction_data['model_type'],
            'horizon': prediction_data['horizon'],
            'evaluated': False
        })
        
        print(f"✓ Registered prediction for {symbol} - {len(prediction_data['predicted_values'])} steps ahead")
    
    
    def evaluate_predictions(self, symbol, actual_data):
        """
        Evaluate pending predictions against actual data
        
        Args:
            symbol: Financial instrument symbol
            actual_data: DataFrame with actual prices (must have 'Close' column)
        
        Returns:
            List of evaluation results
        """
        if symbol not in self.prediction_queue:
            return []
        
        print(f"\nEvaluating predictions for {symbol}...")
        
        evaluation_results = []
        predictions_queue = self.prediction_queue[symbol]
        
        for prediction in predictions_queue:
            if prediction['evaluated']:
                continue
            
            # Check if we have actual data for all forecasted timestamps
            forecast_timestamps = pd.to_datetime(prediction['forecast_timestamps'])
            predicted_values = np.array(prediction['predicted_values'])
            
            # Extract actual values for those timestamps
            actual_values = []
            available_timestamps = []
            
            for i, ts in enumerate(forecast_timestamps):
                # Find closest actual timestamp
                if ts in actual_data.index:
                    actual_values.append(actual_data.loc[ts, 'Close'])
                    available_timestamps.append(ts)
                elif ts < actual_data.index[-1]:
                    # Find nearest timestamp
                    idx = actual_data.index.get_indexer([ts], method='nearest')[0]
                    actual_values.append(actual_data.iloc[idx]['Close'])
                    available_timestamps.append(ts)
            
            # Only evaluate if we have at least some actual data
            if len(actual_values) >= len(predicted_values) * 0.5:  # At least 50% coverage
                actual_values = np.array(actual_values[:len(predicted_values)])
                predicted_subset = predicted_values[:len(actual_values)]
                
                # Calculate metrics
                metrics = self.calculate_metrics(actual_values, predicted_subset)
                
                # Calculate point-wise errors
                errors = actual_values - predicted_subset
                percent_errors = (errors / actual_values) * 100
                
                evaluation_result = {
                    'symbol': symbol,
                    'prediction_timestamp': prediction['prediction_timestamp'],
                    'evaluation_timestamp': datetime.now().isoformat(),
                    'model_type': prediction['model_type'],
                    'horizon': prediction['horizon'],
                    'metrics': metrics,
                    'forecast_timestamps': [str(ts) for ts in available_timestamps[:len(actual_values)]],
                    'predicted_values': predicted_subset.tolist(),
                    'actual_values': actual_values.tolist(),
                    'errors': errors.tolist(),
                    'percent_errors': percent_errors.tolist(),
                    'data_coverage': len(actual_values) / len(predicted_values)
                }
                
                evaluation_results.append(evaluation_result)
                prediction['evaluated'] = True
                
                # Store evaluation
                self.store_evaluation(evaluation_result)
                
                # Check for alerts
                self.check_alerts(symbol, metrics)
                
                print(f"  ✓ Evaluated {prediction['model_type']} - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.2f}%")
        
        return evaluation_results
    
    
    def calculate_metrics(self, actual, predicted):
        """
        Calculate evaluation metrics
        
        Args:
            actual: Actual values
            predicted: Predicted values
        
        Returns:
            Dictionary of metrics
        """
        actual = np.array(actual).flatten()
        predicted = np.array(predicted).flatten()
        
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        mae = mean_absolute_error(actual, predicted)
        
        # MAPE with zero handling
        mask = actual != 0
        if mask.any():
            mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
        else:
            mape = 0.0
        
        # Additional metrics
        mean_error = np.mean(predicted - actual)  # Bias
        std_error = np.std(predicted - actual)    # Error variance
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'mean_error': float(mean_error),
            'std_error': float(std_error),
            'max_error': float(np.max(np.abs(predicted - actual))),
            'min_error': float(np.min(np.abs(predicted - actual)))
        }
    
    
    def store_evaluation(self, evaluation_result):
        """
        Store evaluation result to file
        
        Args:
            evaluation_result: Evaluation data dictionary
        """
        symbol = evaluation_result['symbol']
        
        if symbol not in self.evaluations:
            self.evaluations[symbol] = []
        
        self.evaluations[symbol].append(evaluation_result)
        
        # Save to file
        eval_file = os.path.join(self.evaluation_dir, f"{symbol}_evaluations.json")
        
        # Load existing evaluations if file exists
        if os.path.exists(eval_file):
            with open(eval_file, 'r') as f:
                existing_evals = json.load(f)
        else:
            existing_evals = []
        
        existing_evals.append(evaluation_result)
        
        # Keep only last 1000 evaluations
        if len(existing_evals) > 1000:
            existing_evals = existing_evals[-1000:]
        
        with open(eval_file, 'w') as f:
            json.dump(existing_evals, f, indent=2)
    
    
    def get_evaluations(self, symbol, limit=100):
        """
        Get evaluation history for a symbol
        
        Args:
            symbol: Financial instrument symbol
            limit: Maximum number of evaluations to return
        
        Returns:
            List of evaluation records
        """
        eval_file = os.path.join(self.evaluation_dir, f"{symbol}_evaluations.json")
        
        if os.path.exists(eval_file):
            with open(eval_file, 'r') as f:
                evaluations = json.load(f)
            return evaluations[-limit:] if len(evaluations) > limit else evaluations
        
        return self.evaluations.get(symbol, [])[-limit:]
    
    
    def get_metrics_over_time(self, symbol, model_type=None):
        """
        Get metrics evolution over time
        
        Args:
            symbol: Financial instrument symbol
            model_type: Filter by model type (optional)
        
        Returns:
            DataFrame with metrics over time
        """
        evaluations = self.get_evaluations(symbol, limit=1000)
        
        if model_type:
            evaluations = [e for e in evaluations if e['model_type'] == model_type]
        
        if not evaluations:
            return pd.DataFrame()
        
        data = []
        for eval_result in evaluations:
            data.append({
                'timestamp': eval_result['evaluation_timestamp'],
                'model_type': eval_result['model_type'],
                'rmse': eval_result['metrics']['rmse'],
                'mae': eval_result['metrics']['mae'],
                'mape': eval_result['metrics']['mape'],
                'mean_error': eval_result['metrics'].get('mean_error', 0),
                'std_error': eval_result['metrics'].get('std_error', 0)
            })
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df.sort_values('timestamp')
    
    
    def get_error_distribution(self, symbol, model_type=None, recent_n=50):
        """
        Get error distribution for analysis
        
        Args:
            symbol: Financial instrument symbol
            model_type: Filter by model type (optional)
            recent_n: Number of recent evaluations to analyze
        
        Returns:
            Dictionary with error statistics
        """
        evaluations = self.get_evaluations(symbol, limit=recent_n)
        
        if model_type:
            evaluations = [e for e in evaluations if e['model_type'] == model_type]
        
        if not evaluations:
            return {}
        
        all_errors = []
        all_percent_errors = []
        
        for eval_result in evaluations:
            all_errors.extend(eval_result['errors'])
            all_percent_errors.extend(eval_result['percent_errors'])
        
        errors = np.array(all_errors)
        percent_errors = np.array(all_percent_errors)
        
        return {
            'mean_error': float(np.mean(errors)),
            'median_error': float(np.median(errors)),
            'std_error': float(np.std(errors)),
            'mean_percent_error': float(np.mean(percent_errors)),
            'median_percent_error': float(np.median(percent_errors)),
            'error_percentiles': {
                'p25': float(np.percentile(errors, 25)),
                'p50': float(np.percentile(errors, 50)),
                'p75': float(np.percentile(errors, 75)),
                'p90': float(np.percentile(errors, 90)),
                'p95': float(np.percentile(errors, 95))
            }
        }
    
    
    def generate_monitoring_dashboard_data(self, symbol):
        """
        Generate data for monitoring dashboard visualization
        
        Args:
            symbol: Financial instrument symbol
        
        Returns:
            Dictionary with dashboard data
        """
        evaluations = self.get_evaluations(symbol, limit=100)
        
        if not evaluations:
            return {
                'error': 'No evaluation data available',
                'symbol': symbol
            }
        
        # Metrics over time
        metrics_df = self.get_metrics_over_time(symbol)
        
        # Error distribution
        error_dist = self.get_error_distribution(symbol)
        
        # Model comparison
        model_performance = {}
        for model_type in set([e['model_type'] for e in evaluations]):
            model_evals = [e for e in evaluations if e['model_type'] == model_type]
            
            avg_metrics = {
                'rmse': np.mean([e['metrics']['rmse'] for e in model_evals]),
                'mae': np.mean([e['metrics']['mae'] for e in model_evals]),
                'mape': np.mean([e['metrics']['mape'] for e in model_evals]),
                'count': len(model_evals)
            }
            
            model_performance[model_type] = avg_metrics
        
        # Recent prediction accuracy
        recent = evaluations[-10:] if len(evaluations) >= 10 else evaluations
        
        return {
            'symbol': symbol,
            'total_evaluations': len(evaluations),
            'metrics_over_time': {
                'timestamps': metrics_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                'rmse': metrics_df['rmse'].tolist(),
                'mae': metrics_df['mae'].tolist(),
                'mape': metrics_df['mape'].tolist()
            } if not metrics_df.empty else {},
            'error_distribution': error_dist,
            'model_performance': model_performance,
            'recent_evaluations': [
                {
                    'timestamp': e['evaluation_timestamp'],
                    'model_type': e['model_type'],
                    'rmse': e['metrics']['rmse'],
                    'mae': e['metrics']['mae'],
                    'mape': e['metrics']['mape']
                }
                for e in recent
            ]
        }
    
    
    def check_alerts(self, symbol, metrics):
        """
        Check if performance metrics trigger alerts
        
        Args:
            symbol: Financial instrument symbol
            metrics: Performance metrics dictionary
        
        Returns:
            List of alert messages
        """
        alerts = []
        
        for metric_name, threshold in self.thresholds.items():
            if metric_name in metrics and metrics[metric_name] > threshold:
                alert_msg = f"⚠️  ALERT: {symbol} - {metric_name.upper()} ({metrics[metric_name]:.2f}) exceeds threshold ({threshold})"
                alerts.append(alert_msg)
                print(alert_msg)
        
        return alerts
    
    
    def get_forecast_error_chart_data(self, symbol, evaluation_id=-1):
        """
        Get data for visualizing forecast errors on candlestick chart
        
        Args:
            symbol: Financial instrument symbol
            evaluation_id: Which evaluation to visualize (-1 for most recent)
        
        Returns:
            Dictionary with chart data
        """
        evaluations = self.get_evaluations(symbol)
        
        if not evaluations:
            return None
        
        eval_result = evaluations[evaluation_id]
        
        return {
            'symbol': symbol,
            'model_type': eval_result['model_type'],
            'timestamps': eval_result['forecast_timestamps'],
            'actual_values': eval_result['actual_values'],
            'predicted_values': eval_result['predicted_values'],
            'errors': eval_result['errors'],
            'percent_errors': eval_result['percent_errors'],
            'metrics': eval_result['metrics']
        }


class PerformanceMonitor:
    """
    Real-time performance monitoring and degradation detection
    """
    
    def __init__(self, alert_threshold_multiplier=1.5):
        """
        Initialize performance monitor
        
        Args:
            alert_threshold_multiplier: Multiplier for baseline to trigger alerts
        """
        self.alert_threshold_multiplier = alert_threshold_multiplier
        self.baseline_metrics = {}  # symbol -> model_type -> baseline metrics
        self.recent_metrics = {}    # symbol -> model_type -> recent metrics
    
    
    def set_baseline(self, symbol, model_type, metrics):
        """
        Set baseline performance metrics
        
        Args:
            symbol: Financial instrument symbol
            model_type: Model type
            metrics: Baseline metrics dictionary
        """
        if symbol not in self.baseline_metrics:
            self.baseline_metrics[symbol] = {}
        
        self.baseline_metrics[symbol][model_type] = metrics
        print(f"✓ Set baseline for {symbol} - {model_type}: RMSE={metrics['rmse']:.4f}")
    
    
    def update_recent(self, symbol, model_type, metrics):
        """
        Update recent performance metrics
        
        Args:
            symbol: Financial instrument symbol
            model_type: Model type
            metrics: Recent metrics dictionary
        """
        if symbol not in self.recent_metrics:
            self.recent_metrics[symbol] = {}
        
        if model_type not in self.recent_metrics[symbol]:
            self.recent_metrics[symbol][model_type] = deque(maxlen=20)
        
        self.recent_metrics[symbol][model_type].append(metrics)
    
    
    def detect_degradation(self, symbol, model_type):
        """
        Detect performance degradation
        
        Args:
            symbol: Financial instrument symbol
            model_type: Model type
        
        Returns:
            Tuple of (is_degraded, degradation_details)
        """
        if symbol not in self.baseline_metrics or model_type not in self.baseline_metrics[symbol]:
            return False, {}
        
        if symbol not in self.recent_metrics or model_type not in self.recent_metrics[symbol]:
            return False, {}
        
        baseline = self.baseline_metrics[symbol][model_type]
        recent_list = list(self.recent_metrics[symbol][model_type])
        
        if not recent_list:
            return False, {}
        
        # Calculate average recent metrics
        avg_recent_rmse = np.mean([m['rmse'] for m in recent_list])
        avg_recent_mae = np.mean([m['mae'] for m in recent_list])
        
        # Check for degradation
        is_degraded = (
            avg_recent_rmse > baseline['rmse'] * self.alert_threshold_multiplier or
            avg_recent_mae > baseline['mae'] * self.alert_threshold_multiplier
        )
        
        degradation_details = {
            'baseline_rmse': baseline['rmse'],
            'recent_rmse': avg_recent_rmse,
            'rmse_ratio': avg_recent_rmse / baseline['rmse'],
            'baseline_mae': baseline['mae'],
            'recent_mae': avg_recent_mae,
            'mae_ratio': avg_recent_mae / baseline['mae'],
            'should_retrain': is_degraded
        }
        
        return is_degraded, degradation_details


# Test function
def test_continuous_evaluation():
    """Test continuous evaluation functionality"""
    print("\n" + "="*80)
    print("Testing Continuous Evaluation")
    print("="*80)
    
    evaluator = ContinuousEvaluator()
    
    # Create sample prediction
    prediction = {
        'timestamp': datetime.now().isoformat(),
        'forecast_timestamps': [(datetime.now() + timedelta(hours=i)).isoformat() for i in range(1, 11)],
        'predicted_values': [100 + i + np.random.randn() for i in range(10)],
        'model_type': 'test_model',
        'horizon': '10hrs'
    }
    
    evaluator.register_prediction('TEST', prediction)
    
    # Create sample actual data
    dates = [(datetime.now() + timedelta(hours=i)) for i in range(1, 11)]
    actual_data = pd.DataFrame({
        'Close': [100 + i + np.random.randn() * 2 for i in range(10)]
    }, index=dates)
    
    # Evaluate
    results = evaluator.evaluate_predictions('TEST', actual_data)
    
    if results:
        print("✓ Evaluation successful")
        print(f"  Metrics: RMSE={results[0]['metrics']['rmse']:.4f}")
    
    # Generate dashboard data
    dashboard_data = evaluator.generate_monitoring_dashboard_data('TEST')
    print(f"✓ Generated dashboard data: {len(dashboard_data)} keys")
    
    print("\n" + "="*80)
    print("Continuous Evaluation Tests Complete")
    print("="*80)


if __name__ == "__main__":
    test_continuous_evaluation()