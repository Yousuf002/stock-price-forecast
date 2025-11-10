"""
===============================================================================
ASSIGNMENT 3 COMPONENT: Portfolio Management Integration
===============================================================================
This file implements:
- Simulated portfolio management for forecasted instruments
- Trading actions (buy, sell, hold) based on predictions
- Portfolio performance tracking (returns, volatility, Sharpe ratio)
- Risk management and position sizing
- Portfolio visualization and analytics
===============================================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import os
from collections import defaultdict


class PortfolioManager:
    """
    Manages a simulated trading portfolio based on forecasting predictions
    """
    
    def __init__(self, initial_capital=100000.0, portfolio_dir='portfolio_data'):
        """
        Initialize portfolio manager
        
        Args:
            initial_capital: Starting capital in USD
            portfolio_dir: Directory to store portfolio data
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.portfolio_dir = portfolio_dir
        
        # Create portfolio directory
        os.makedirs(portfolio_dir, exist_ok=True)
        
        # Portfolio state
        self.positions = {}  # symbol -> {shares, avg_price, current_value}
        self.transaction_history = []
        self.portfolio_history = []
        
        # Risk management parameters
        self.max_position_size = 0.2  # Max 20% of portfolio in single position
        self.stop_loss_pct = 0.05     # 5% stop loss
        self.take_profit_pct = 0.10   # 10% take profit
        
        # Performance tracking
        self.daily_returns = []
        self.total_return = 0.0
        
        print(f"Portfolio initialized with ${initial_capital:,.2f}")
        self.save_portfolio_state()
    
    def get_current_price_safe(self, symbol, database):
        """
        Safely get current price for a symbol
        
        Args:
            symbol: Stock symbol
            database: Database instance
        
        Returns:
            Current price or last known price
        """
        try:
            # Try to get from database first
            data = database.get_historical_data(symbol, days=1)
            if data is not None and len(data) > 0:
                return float(data['Close'].iloc[-1])
            
            # Fallback: use a reasonable default based on symbol
            defaults = {
                'AAPL': 150.0,
                'GOOGL': 140.0,
                'MSFT': 380.0,
                'TSLA': 240.0,
                'AMZN': 145.0,
                'BTC-USD': 50000.0,
                'ETH-USD': 3000.0
            }
            return defaults.get(symbol, 100.0)
        except Exception as e:
            print(f"Error getting price for {symbol}: {e}")
            return 100.0
    def get_portfolio_value(self, current_prices):
        """
        Calculate total portfolio value
        
        Args:
            current_prices: Dictionary of {symbol: current_price}
        
        Returns:
            Total portfolio value
        """
        positions_value = 0.0
        
        for symbol, position in self.positions.items():
            if symbol in current_prices:
                position['current_value'] = position['shares'] * current_prices[symbol]
                positions_value += position['current_value']
        
        total_value = self.cash + positions_value
        return total_value
    
    
    def execute_trade(self, symbol, action, shares, price, timestamp=None, reason=""):
        """
        Execute a trade (buy or sell)
        
        Args:
            symbol: Financial instrument symbol
            action: 'buy' or 'sell'
            shares: Number of shares to trade
            price: Execution price
            timestamp: Transaction timestamp
            reason: Reason for trade
        
        Returns:
            Boolean indicating success
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        transaction_cost = shares * price
        
        if action == 'buy':
            # Check if we have enough cash
            if transaction_cost > self.cash:
                print(f"✗ Insufficient cash for {symbol} purchase: ${transaction_cost:,.2f} required, ${self.cash:,.2f} available")
                return False
            
            # Execute buy
            self.cash -= transaction_cost
            
            if symbol not in self.positions:
                self.positions[symbol] = {
                    'shares': shares,
                    'avg_price': price,
                    'current_value': transaction_cost,
                    'entry_date': timestamp.isoformat()
                }
            else:
                # Update average price for existing position
                position = self.positions[symbol]
                total_shares = position['shares'] + shares
                total_cost = (position['shares'] * position['avg_price']) + transaction_cost
                position['avg_price'] = total_cost / total_shares
                position['shares'] = total_shares
                position['current_value'] = total_shares * price
            
            print(f"✓ BUY: {shares} shares of {symbol} @ ${price:.2f} - Total: ${transaction_cost:,.2f}")
            
        elif action == 'sell':
            # Check if we have enough shares
            if symbol not in self.positions or self.positions[symbol]['shares'] < shares:
                available = self.positions.get(symbol, {}).get('shares', 0)
                print(f"✗ Insufficient shares for {symbol} sale: {shares} required, {available} available")
                return False
            
            # Execute sell
            self.cash += transaction_cost
            position = self.positions[symbol]
            position['shares'] -= shares
            
            # Calculate profit/loss
            cost_basis = shares * position['avg_price']
            profit_loss = transaction_cost - cost_basis
            profit_loss_pct = (profit_loss / cost_basis) * 100
            
            # Remove position if fully sold
            if position['shares'] == 0:
                del self.positions[symbol]
            else:
                position['current_value'] = position['shares'] * price
            
            print(f"✓ SELL: {shares} shares of {symbol} @ ${price:.2f} - P/L: ${profit_loss:,.2f} ({profit_loss_pct:+.2f}%)")
        
        else:
            print(f"✗ Invalid action: {action}")
            return False
        
        # Record transaction
        transaction = {
            'timestamp': timestamp.isoformat(),
            'symbol': symbol,
            'action': action,
            'shares': shares,
            'price': price,
            'total': transaction_cost,
            'reason': reason,
            'cash_after': self.cash
        }
        
        self.transaction_history.append(transaction)
        self.save_portfolio_state()
        
        return True
    
    
    def generate_trading_signal(self, symbol, current_price, forecast_prices, confidence=0.5):
        """
        Generate trading signal based on forecast
        
        Args:
            symbol: Financial instrument symbol
            current_price: Current market price
            forecast_prices: List of forecasted prices
            confidence: Confidence threshold for signal (0-1)
        
        Returns:
            Dictionary with signal information
        """
        if not forecast_prices or len(forecast_prices) == 0:
            return {'action': 'hold', 'reason': 'No forecast available'}
        
        # Calculate expected return
        avg_forecast = np.mean(forecast_prices)
        expected_return = (avg_forecast - current_price) / current_price
        
        # Calculate forecast trend
        if len(forecast_prices) > 1:
            trend = np.polyfit(range(len(forecast_prices)), forecast_prices, 1)[0]
        else:
            trend = 0
        
        # Generate signal
        signal = {
            'symbol': symbol,
            'current_price': current_price,
            'avg_forecast': avg_forecast,
            'expected_return': expected_return,
            'trend': trend,
            'action': 'hold',
            'confidence': 0.0,
            'reason': ''
        }
        
        # Decision logic
        if expected_return > 0.03:  # >3% expected return
            if trend > 0:  # Positive trend
                signal['action'] = 'buy'
                signal['confidence'] = min(abs(expected_return), 1.0)
                signal['reason'] = f"Strong uptrend: +{expected_return*100:.1f}% expected return"
            else:
                signal['action'] = 'hold'
                signal['reason'] = "Mixed signals: positive return but negative trend"
        
        elif expected_return < -0.03:  # <-3% expected return
            if symbol in self.positions:
                signal['action'] = 'sell'
                signal['confidence'] = min(abs(expected_return), 1.0)
                signal['reason'] = f"Downtrend: {expected_return*100:.1f}% expected decline"
            else:
                signal['action'] = 'hold'
                signal['reason'] = "No position to sell"
        
        else:
            signal['action'] = 'hold'
            signal['confidence'] = 0.0
            signal['reason'] = f"Expected return too small: {expected_return*100:.1f}%"
        
        return signal
    
    
    def execute_trading_strategy(self, symbol, current_price, forecast_prices, current_portfolio_value):
        """
        Execute automated trading strategy based on signals
        
        Args:
            symbol: Financial instrument symbol
            current_price: Current market price
            forecast_prices: List of forecasted prices
            current_portfolio_value: Current total portfolio value
        
        Returns:
            Tuple of (action_taken, details)
        """
        # Generate signal
        signal = self.generate_trading_signal(symbol, current_price, forecast_prices)
        
        if signal['action'] == 'hold':
            return 'hold', signal
        
        # Calculate position size
        max_investment = current_portfolio_value * self.max_position_size
        
        if signal['action'] == 'buy':
            # Check if we already have a large position
            if symbol in self.positions:
                position_value = self.positions[symbol]['shares'] * current_price
                if position_value >= max_investment:
                    return 'hold', {'reason': 'Maximum position size reached'}
            
            # Calculate shares to buy
            available_cash = min(self.cash, max_investment)
            shares_to_buy = int(available_cash / current_price)
            
            if shares_to_buy > 0:
                success = self.execute_trade(
                    symbol, 'buy', shares_to_buy, current_price,
                    reason=signal['reason']
                )
                
                if success:
                    return 'buy', {
                        'shares': shares_to_buy,
                        'price': current_price,
                        'reason': signal['reason']
                    }
        
        elif signal['action'] == 'sell':
            if symbol in self.positions:
                shares_to_sell = self.positions[symbol]['shares']
                
                success = self.execute_trade(
                    symbol, 'sell', shares_to_sell, current_price,
                    reason=signal['reason']
                )
                
                if success:
                    return 'sell', {
                        'shares': shares_to_sell,
                        'price': current_price,
                        'reason': signal['reason']
                    }
        
        return 'hold', signal
    
    
    def apply_risk_management(self, current_prices):
        """
        Apply stop-loss and take-profit rules
        
        Args:
            current_prices: Dictionary of {symbol: current_price}
        
        Returns:
            List of actions taken
        """
        actions = []
        
        for symbol, position in list(self.positions.items()):
            if symbol not in current_prices:
                continue
            
            current_price = current_prices[symbol]
            avg_price = position['avg_price']
            price_change_pct = (current_price - avg_price) / avg_price
            
            # Stop loss
            if price_change_pct <= -self.stop_loss_pct:
                shares = position['shares']
                success = self.execute_trade(
                    symbol, 'sell', shares, current_price,
                    reason=f"Stop loss triggered: {price_change_pct*100:.1f}% loss"
                )
                if success:
                    actions.append({
                        'type': 'stop_loss',
                        'symbol': symbol,
                        'shares': shares,
                        'loss_pct': price_change_pct * 100
                    })
            
            # Take profit
            elif price_change_pct >= self.take_profit_pct:
                shares = position['shares']
                success = self.execute_trade(
                    symbol, 'sell', shares, current_price,
                    reason=f"Take profit triggered: {price_change_pct*100:.1f}% gain"
                )
                if success:
                    actions.append({
                        'type': 'take_profit',
                        'symbol': symbol,
                        'shares': shares,
                        'gain_pct': price_change_pct * 100
                    })
        
        return actions
    
    
    def calculate_portfolio_metrics(self, current_prices):
        """
        Calculate portfolio performance metrics
        
        Args:
            current_prices: Dictionary of {symbol: current_price}
        
        Returns:
            Dictionary with performance metrics
        """
        current_value = self.get_portfolio_value(current_prices)
        
        # Total return
        total_return = (current_value - self.initial_capital) / self.initial_capital * 100
        
        # Calculate daily returns if we have history
        if len(self.portfolio_history) > 1:
            values = [h['total_value'] for h in self.portfolio_history[-30:]]
            returns = [(values[i] - values[i-1]) / values[i-1] for i in range(1, len(values))]
            
            avg_return = np.mean(returns) if returns else 0
            volatility = np.std(returns) if returns else 0
            
            # Sharpe ratio (assuming 0% risk-free rate)
            sharpe_ratio = (avg_return / volatility) if volatility > 0 else 0
        else:
            avg_return = 0
            volatility = 0
            sharpe_ratio = 0
        
        # Win rate
        profitable_trades = sum(1 for t in self.transaction_history 
                               if t['action'] == 'sell' and 'profit' in t.get('reason', '').lower())
        total_sells = sum(1 for t in self.transaction_history if t['action'] == 'sell')
        win_rate = (profitable_trades / total_sells * 100) if total_sells > 0 else 0
        
        metrics = {
            'current_value': current_value,
            'cash': self.cash,
            'positions_value': current_value - self.cash,
            'total_return': total_return,
            'total_return_dollars': current_value - self.initial_capital,
            'avg_daily_return': avg_return * 100,
            'volatility': volatility * 100,
            'sharpe_ratio': sharpe_ratio,
            'win_rate': win_rate,
            'number_of_positions': len(self.positions),
            'number_of_transactions': len(self.transaction_history)
        }
        
        return metrics
    
    def simulate_price_change(self, symbol, current_price, change_percent):
        """
        Simulate price movement for demonstration
        
        Args:
            symbol: Stock symbol
            current_price: Current price
            change_percent: Percentage change (e.g., 5 for +5%, -3 for -3%)
        
        Returns:
            New simulated price
        """
        new_price = current_price * (1 + change_percent / 100)
        print(f"📊 Simulated price change: {symbol} ${current_price:.2f} → ${new_price:.2f} ({change_percent:+.1f}%)")
        return new_price
    def record_portfolio_snapshot(self, current_prices, timestamp=None):
        """
        Record current portfolio state
        
        Args:
            current_prices: Dictionary of {symbol: current_price}
            timestamp: Snapshot timestamp
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        metrics = self.calculate_portfolio_metrics(current_prices)
        
        snapshot = {
            'timestamp': timestamp.isoformat(),
            'total_value': metrics['current_value'],
            'cash': self.cash,
            'positions': {
                symbol: {
                    'shares': pos['shares'],
                    'avg_price': pos['avg_price'],
                    'current_price': current_prices.get(symbol, 0),
                    'current_value': pos['current_value']
                }
                for symbol, pos in self.positions.items()
            },
            'metrics': metrics
        }
        
        self.portfolio_history.append(snapshot)
        self.save_portfolio_state()
    
    
    def save_portfolio_state(self):
        """Save current portfolio state to file"""
        state = {
            'initial_capital': self.initial_capital,
            'cash': self.cash,
            'positions': self.positions,
            'transaction_history': self.transaction_history[-1000:],  # Keep last 1000
            'portfolio_history': self.portfolio_history[-1000:],  # Keep last 1000
            'last_updated': datetime.now().isoformat()
        }
        
        filepath = os.path.join(self.portfolio_dir, 'portfolio_state.json')
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
    
    
    def load_portfolio_state(self):
        """Load portfolio state from file"""
        filepath = os.path.join(self.portfolio_dir, 'portfolio_state.json')
        
        if not os.path.exists(filepath):
            print("No saved portfolio state found")
            return False
        
        try:
            with open(filepath, 'r') as f:
                state = json.load(f)
            
            self.initial_capital = state['initial_capital']
            self.cash = state['cash']
            self.positions = state['positions']
            self.transaction_history = state['transaction_history']
            self.portfolio_history = state['portfolio_history']
            
            print(f"✓ Loaded portfolio state from {state['last_updated']}")
            return True
        except Exception as e:
            print(f"✗ Error loading portfolio state: {e}")
            return False
    
    
    def get_portfolio_summary(self, current_prices):
        """
        Get human-readable portfolio summary
        
        Args:
            current_prices: Dictionary of {symbol: current_price}
        
        Returns:
            Formatted string with portfolio summary
        """
        metrics = self.calculate_portfolio_metrics(current_prices)
        
        summary = f"""
{'='*80}
PORTFOLIO SUMMARY
{'='*80}
Initial Capital:      ${self.initial_capital:,.2f}
Current Value:        ${metrics['current_value']:,.2f}
Cash Available:       ${self.cash:,.2f}
Positions Value:      ${metrics['positions_value']:,.2f}

PERFORMANCE METRICS
{'='*80}
Total Return:         ${metrics['total_return_dollars']:+,.2f} ({metrics['total_return']:+.2f}%)
Avg Daily Return:     {metrics['avg_daily_return']:+.4f}%
Volatility:           {metrics['volatility']:.4f}%
Sharpe Ratio:         {metrics['sharpe_ratio']:.2f}
Win Rate:             {metrics['win_rate']:.1f}%

CURRENT POSITIONS ({len(self.positions)})
{'='*80}
"""
        
        for symbol, position in self.positions.items():
            current_price = current_prices.get(symbol, 0)
            cost_basis = position['shares'] * position['avg_price']
            current_value = position['shares'] * current_price
            pnl = current_value - cost_basis
            pnl_pct = (pnl / cost_basis * 100) if cost_basis > 0 else 0
            
            summary += f"{symbol:8s} | Shares: {position['shares']:6.0f} | Avg: ${position['avg_price']:8.2f} | Current: ${current_price:8.2f} | P/L: ${pnl:+10,.2f} ({pnl_pct:+6.2f}%)\n"
        
        summary += "=" * 80
        
        return summary
    
    
    def export_to_csv(self, filename='portfolio_report.csv'):
        """
        Export portfolio data to CSV
        
        Args:
            filename: Output filename
        """
        # Export transaction history
        if self.transaction_history:
            df_transactions = pd.DataFrame(self.transaction_history)
            trans_file = filename.replace('.csv', '_transactions.csv')
            df_transactions.to_csv(trans_file, index=False)
            print(f"✓ Exported transactions to {trans_file}")
        
        # Export portfolio history
        if self.portfolio_history:
            df_history = pd.DataFrame(self.portfolio_history)
            hist_file = filename.replace('.csv', '_history.csv')
            df_history.to_csv(hist_file, index=False)
            print(f"✓ Exported history to {hist_file}")


# Test function
def test_portfolio_manager():
    """Test portfolio manager functionality"""
    print("\n" + "="*80)
    print("Testing Portfolio Manager")
    print("="*80)
    
    # Initialize portfolio
    pm = PortfolioManager(initial_capital=100000)
    
    # Simulate some trades
    current_prices = {
        'AAPL': 150.0,
        'GOOGL': 140.0,
        'BTC-USD': 50000.0
    }
    
    # Test buy
    pm.execute_trade('AAPL', 'buy', 100, 150.0, reason="Initial purchase")
    
    # Update prices
    current_prices['AAPL'] = 165.0
    
    # Test selling at profit
    pm.execute_trade('AAPL', 'sell', 50, 165.0, reason="Take profit")
    
    # Calculate metrics
    pm.record_portfolio_snapshot(current_prices)
    metrics = pm.calculate_portfolio_metrics(current_prices)
    
    print("\n" + pm.get_portfolio_summary(current_prices))
    
    print("\n" + "="*80)
    print("Portfolio Manager Tests Complete")
    print("="*80)


if __name__ == "__main__":
    test_portfolio_manager()