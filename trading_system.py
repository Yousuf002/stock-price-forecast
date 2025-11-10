import numpy as np
import pandas as pd
from datetime import datetime
import logging
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

class TradingSystem:
    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.positions = {}  # {symbol: {'quantity': int, 'avg_price': float, 'current_price': float}}
        self.trade_history = []
        self.portfolio_values = []
        self.model_performances = {
            'arima': {'predictions': [], 'actuals': [], 'trades': [], 'returns': []},
            'lstm': {'predictions': [], 'actuals': [], 'trades': [], 'returns': []},
            'ensemble': {'predictions': [], 'actuals': [], 'trades': [], 'returns': []}
        }
        
    def execute_trade(self, symbol: str, action: str, price: float, quantity: int, model_type: str):
        """Execute a trade and update portfolio"""
        if action == 'BUY':
            cost = price * quantity
            if cost <= self.current_capital:
                self.current_capital -= cost
                if symbol in self.positions:
                    # Update average price
                    total_qty = self.positions[symbol]['quantity'] + quantity
                    total_cost = (self.positions[symbol]['quantity'] * self.positions[symbol]['avg_price'] + cost)
                    self.positions[symbol]['quantity'] = total_qty
                    self.positions[symbol]['avg_price'] = total_cost / total_qty
                else:
                    self.positions[symbol] = {'quantity': quantity, 'avg_price': price}
                
                trade = {
                    'timestamp': datetime.now(),
                    'symbol': symbol,
                    'action': action,
                    'price': price,
                    'quantity': quantity,
                    'model': model_type,
                    'capital_after': self.current_capital
                }
                self.trade_history.append(trade)
                logging.info(f"{model_type} - BUY {quantity} {symbol} @ ${price:.2f}")
                
        elif action == 'SELL':
            if symbol in self.positions and self.positions[symbol]['quantity'] >= quantity:
                revenue = price * quantity
                self.current_capital += revenue
                self.positions[symbol]['quantity'] -= quantity
                
                # Calculate profit/loss
                profit = (price - self.positions[symbol]['avg_price']) * quantity
                
                if self.positions[symbol]['quantity'] == 0:
                    del self.positions[symbol]
                
                trade = {
                    'timestamp': datetime.now(),
                    'symbol': symbol,
                    'action': action,
                    'price': price,
                    'quantity': quantity,
                    'model': model_type,
                    'profit': profit,
                    'capital_after': self.current_capital
                }
                self.trade_history.append(trade)
                self.model_performances[model_type]['returns'].append(profit)
                logging.info(f"{model_type} - SELL {quantity} {symbol} @ ${price:.2f}, P/L: ${profit:.2f}")
    
    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate total portfolio value"""
        holdings_value = sum(
            pos['quantity'] * current_prices.get(symbol, pos['avg_price'])
            for symbol, pos in self.positions.items()
        )
        return self.current_capital + holdings_value
    
    def record_prediction(self, model_type: str, prediction: float, actual: float):
        """Record model predictions for comparison"""
        self.model_performances[model_type]['predictions'].append(prediction)
        self.model_performances[model_type]['actuals'].append(actual)
    
    def calculate_metrics(self, model_type: str) -> Dict:
        """Calculate performance metrics for a model"""
        perf = self.model_performances[model_type]
        
        if len(perf['predictions']) == 0:
            return {}
        
        predictions = np.array(perf['predictions'])
        actuals = np.array(perf['actuals'])
        
        # Prediction accuracy metrics
        mse = np.mean((predictions - actuals) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - actuals))
        mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
        
        # Directional accuracy
        pred_direction = np.diff(predictions) > 0
        actual_direction = np.diff(actuals) > 0
        directional_accuracy = np.mean(pred_direction == actual_direction) * 100 if len(pred_direction) > 0 else 0
        
        # Trading performance
        total_return = sum(perf['returns']) if perf['returns'] else 0
        num_trades = len([t for t in self.trade_history if t['model'] == model_type])
        win_trades = len([r for r in perf['returns'] if r > 0])
        win_rate = (win_trades / len(perf['returns']) * 100) if perf['returns'] else 0
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'Directional_Accuracy': directional_accuracy,
            'Total_Return': total_return,
            'Num_Trades': num_trades,
            'Win_Rate': win_rate
        }
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all models side by side"""
        comparison = {}
        
        for model_type in ['arima', 'lstm', 'ensemble']:
            metrics = self.calculate_metrics(model_type)
            comparison[model_type.upper()] = metrics
        
        return pd.DataFrame(comparison).T
    
    def plot_model_comparison(self, save_path: str = None):
        """Create comprehensive comparison visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Model Comparison Dashboard', fontsize=16, fontweight='bold')
        
        models = ['arima', 'lstm', 'ensemble']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        # 1. Prediction vs Actual (first model with data)
        ax = axes[0, 0]
        for model, color in zip(models, colors):
            perf = self.model_performances[model]
            if len(perf['predictions']) > 0:
                ax.plot(perf['actuals'][:100], label=f'{model.upper()} Actual', 
                       linestyle='--', alpha=0.7)
                ax.plot(perf['predictions'][:100], label=f'{model.upper()} Pred', 
                       color=color, linewidth=2)
        ax.set_title('Predictions vs Actual (First 100 points)')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. RMSE Comparison
        ax = axes[0, 1]
        rmse_values = [self.calculate_metrics(m).get('RMSE', 0) for m in models]
        ax.bar(models, rmse_values, color=colors)
        ax.set_title('RMSE Comparison')
        ax.set_ylabel('RMSE')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 3. Directional Accuracy
        ax = axes[0, 2]
        dir_acc = [self.calculate_metrics(m).get('Directional_Accuracy', 0) for m in models]
        ax.bar(models, dir_acc, color=colors)
        ax.set_title('Directional Accuracy (%)')
        ax.set_ylabel('Accuracy (%)')
        ax.axhline(y=50, color='r', linestyle='--', label='Random')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 4. Total Returns
        ax = axes[1, 0]
        returns = [self.calculate_metrics(m).get('Total_Return', 0) for m in models]
        bars = ax.bar(models, returns, color=colors)
        ax.set_title('Total Returns ($)')
        ax.set_ylabel('Return ($)')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Color bars based on positive/negative
        for bar, ret in zip(bars, returns):
            bar.set_color('green' if ret > 0 else 'red')
        
        # 5. Win Rate
        ax = axes[1, 1]
        win_rates = [self.calculate_metrics(m).get('Win_Rate', 0) for m in models]
        ax.bar(models, win_rates, color=colors)
        ax.set_title('Win Rate (%)')
        ax.set_ylabel('Win Rate (%)')
        ax.axhline(y=50, color='r', linestyle='--', label='Break-even')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 6. Number of Trades
        ax = axes[1, 2]
        num_trades = [self.calculate_metrics(m).get('Num_Trades', 0) for m in models]
        ax.bar(models, num_trades, color=colors)
        ax.set_title('Number of Trades')
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logging.info(f"Model comparison chart saved to {save_path}")
        
        plt.show()
    
    def plot_portfolio_performance(self, save_path: str = None):
        """Plot portfolio value over time"""
        if not self.portfolio_values:
            logging.warning("No portfolio history to plot")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Portfolio Value
        ax = axes[0]
        portfolio_df = pd.DataFrame(self.portfolio_values)
        ax.plot(portfolio_df['timestamp'], portfolio_df['value'], 
               linewidth=2, color='#2ca02c')
        ax.axhline(y=self.initial_capital, color='r', linestyle='--', 
                  label=f'Initial Capital: ${self.initial_capital:,.0f}')
        ax.set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel('Portfolio Value ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Returns
        ax = axes[1]
        returns = [(v['value'] - self.initial_capital) / self.initial_capital * 100 
                  for v in self.portfolio_values]
        ax.plot(portfolio_df['timestamp'], returns, linewidth=2, color='#1f77b4')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.fill_between(portfolio_df['timestamp'], returns, 0, 
                        where=[r >= 0 for r in returns], alpha=0.3, color='green')
        ax.fill_between(portfolio_df['timestamp'], returns, 0, 
                        where=[r < 0 for r in returns], alpha=0.3, color='red')
        ax.set_title('Portfolio Returns (%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel('Return (%)')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logging.info(f"Portfolio performance chart saved to {save_path}")
        
        plt.show()
    
    def generate_dashboard_report(self) -> str:
        """Generate comprehensive text report"""
        report = []
        report.append("=" * 80)
        report.append("TRADING SYSTEM DASHBOARD REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Portfolio Summary
        report.append("PORTFOLIO SUMMARY")
        report.append("-" * 80)
        report.append(f"Initial Capital:  ${self.initial_capital:,.2f}")
        report.append(f"Current Capital:  ${self.current_capital:,.2f}")
        
        if self.portfolio_values:
            current_value = self.portfolio_values[-1]['value']
            total_return = current_value - self.initial_capital
            return_pct = (total_return / self.initial_capital) * 100
            report.append(f"Portfolio Value:  ${current_value:,.2f}")
            report.append(f"Total Return:     ${total_return:,.2f} ({return_pct:+.2f}%)")
        
        report.append(f"Total Trades:     {len(self.trade_history)}")
        report.append("")
        
        # Current Positions
        report.append("CURRENT POSITIONS")
        report.append("-" * 80)
        if self.positions:
            for symbol, pos in self.positions.items():
                report.append(f"{symbol}: {pos['quantity']} shares @ ${pos['avg_price']:.2f}")
        else:
            report.append("No open positions")
        report.append("")
        
        # Model Comparison
        report.append("MODEL PERFORMANCE COMPARISON")
        report.append("-" * 80)
        comparison_df = self.compare_models()
        report.append(comparison_df.to_string())
        report.append("")
        
        report.append("=" * 80)
        
        return "\n".join(report)