import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_strategy.log'),
        logging.StreamHandler()
    ]
)

class TradingStrategyDeployment:
    """
    Live Trading Strategy Deployment and Monitoring System
    """
    
    def __init__(self, model_path='optimized_forex_model.pkl', features_path='optimized_features.pkl'):
        self.model = joblib.load(model_path)
        self.feature_info = joblib.load(features_path)
        self.selected_features = self.feature_info['selected_features']
        
        # Trading state
        self.current_positions = {}
        self.trade_history = []
        self.account_balance = 10000
        self.risk_per_trade = 0.02
        
        # Performance tracking
        self.daily_returns = []
        self.performance_metrics = {}
        
        # Market data cache
        self.market_data_cache = {}
        self.last_update = None
        
        logging.info("Trading Strategy Deployment initialized")
    
    def fetch_market_data(self, symbol='EURUSD', timeframe='4H', lookback_periods=100):
        """
        Fetch real-time market data (placeholder for actual API integration)
        """
        # This would be replaced with actual broker API calls
        # For now, we'll simulate with historical data
        
        try:
            # Load historical data as simulation
            df = pd.read_csv('EURUSD_ForexTrading_4hrs_05.05.2003_to_16.10.2021.csv')
            df['Gmt time'] = pd.to_datetime(df['Gmt time'], format='%d.%m.%Y %H:%M:%S.%f')
            
            # Get recent data
            recent_data = df.tail(lookback_periods).copy()
            
            # Simulate real-time data
            current_time = datetime.now()
            recent_data['Gmt time'] = pd.date_range(
                start=current_time - timedelta(hours=4*lookback_periods),
                end=current_time,
                periods=lookback_periods,
                freq='4H'
            )
            
            self.market_data_cache = recent_data
            self.last_update = current_time
            
            logging.info(f"Market data updated: {len(recent_data)} bars")
            return recent_data
            
        except Exception as e:
            logging.error(f"Error fetching market data: {e}")
            return None
    
    def compute_features(self, df):
        """
        Compute features for the model
        """
        features = pd.DataFrame(index=df.index)
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # RSI variations
        for period in [14, 21, 30]:
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            features[f'rsi_{period}'] = rsi
        
        # Moving averages
        for period in [20, 50, 100, 200]:
            features[f'sma_{period}'] = close.rolling(period).mean()
            features[f'ema_{period}'] = close.ewm(span=period).mean()
            features[f'sma_slope_{period}'] = features[f'sma_{period}'].diff()
        
        # Bollinger Bands
        for period in [20, 50]:
            sma = close.rolling(period).mean()
            std = close.rolling(period).std()
            features[f'bb_upper_{period}'] = sma + (std * 2)
            features[f'bb_lower_{period}'] = sma - (std * 2)
            features[f'bb_position_{period}'] = (close - features[f'bb_lower_{period}']) / (features[f'bb_upper_{period}'] - features[f'bb_lower_{period}'])
        
        # MACD
        ema_fast = close.ewm(span=12).mean()
        ema_slow = close.ewm(span=26).mean()
        features['macd'] = ema_fast - ema_slow
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_histogram'] = features['macd'] - features['macd_signal']
        
        # Stochastic
        for period in [14, 21]:
            lowest_low = low.rolling(period).min()
            highest_high = high.rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * ((close - lowest_low) / (highest_high - lowest_low))
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()
        
        # ATR and volatility
        features['atr'] = self.calculate_atr(high, low, close, 14)
        features['volatility_ratio'] = features['atr'] / close
        
        # Price action features
        features['body_size'] = abs(close - close.shift(1))
        features['upper_shadow'] = high - np.maximum(close, close.shift(1))
        features['lower_shadow'] = np.minimum(close, close.shift(1)) - low
        features['body_ratio'] = features['body_size'] / (high - low)
        
        # Support/Resistance
        features['support'] = low.rolling(20).min()
        features['resistance'] = high.rolling(20).max()
        features['distance_to_support'] = (close - features['support']) / close
        features['distance_to_resistance'] = (features['resistance'] - close) / close
        
        # Time-based features
        features['hour'] = df['Gmt time'].dt.hour
        features['day_of_week'] = df['Gmt time'].dt.dayofweek
        features['month'] = df['Gmt time'].dt.month
        features['quarter'] = df['Gmt time'].dt.quarter
        
        # Session indicators
        features['london_session'] = ((features['hour'] >= 8) & (features['hour'] <= 16)).astype(int)
        features['ny_session'] = ((features['hour'] >= 13) & (features['hour'] <= 21)).astype(int)
        features['asia_session'] = ((features['hour'] >= 22) | (features['hour'] <= 6)).astype(int)
        
        # Momentum features
        for period in [3, 5, 10, 20]:
            features[f'momentum_{period}'] = close.pct_change(period)
            features[f'roc_{period}'] = (close / close.shift(period) - 1) * 100
        
        # Volume features
        features['volume_sma'] = volume.rolling(20).mean()
        features['volume_ratio'] = volume / features['volume_sma']
        features['volume_price_trend'] = (close - close.shift(1)) * volume
        
        # Market structure
        features['higher_high'] = (high > high.shift(1)) & (high.shift(1) > high.shift(2))
        features['lower_low'] = (low < low.shift(1)) & (low.shift(1) < low.shift(2))
        features['trend_strength'] = abs(close - close.shift(20)) / features['atr']
        
        return features
    
    def calculate_atr(self, high, low, close, period=14):
        """Calculate Average True Range"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    
    def generate_signals(self, df):
        """
        Generate trading signals using the model
        """
        try:
            # Compute features
            features = self.compute_features(df)
            features = features.dropna()
            
            if len(features) == 0:
                logging.warning("No valid features computed")
                return None
            
            # Select required features
            available_features = [f for f in self.selected_features if f in features.columns]
            missing_features = set(self.selected_features) - set(available_features)
            
            if missing_features:
                logging.warning(f"Missing features: {missing_features}")
                return None
            
            # Prepare data for prediction
            X = features[available_features].iloc[-1:].copy()  # Latest data point
            
            # Generate prediction
            probability = self.model.predict_proba(X)[0, 1]
            
            # Determine signal based on probability
            signal = None
            confidence = 0
            
            if probability > 0.75:
                signal = 'BUY'
                confidence = probability
            elif probability < 0.25:
                signal = 'SELL'
                confidence = 1 - probability
            else:
                signal = 'HOLD'
                confidence = max(probability, 1 - probability)
            
            signal_info = {
                'timestamp': datetime.now(),
                'signal': signal,
                'confidence': confidence,
                'probability': probability,
                'current_price': df['close'].iloc[-1],
                'features': X.to_dict('records')[0]
            }
            
            logging.info(f"Signal generated: {signal} (confidence: {confidence:.3f})")
            return signal_info
            
        except Exception as e:
            logging.error(f"Error generating signals: {e}")
            return None
    
    def calculate_position_size(self, signal_info, risk_per_trade=0.02):
        """
        Calculate position size based on risk management
        """
        account_risk = self.account_balance * risk_per_trade
        current_price = signal_info['current_price']
        
        # Calculate stop loss distance (2 ATR)
        atr = signal_info['features'].get('atr', 0.001)  # Default ATR
        stop_loss_distance = atr * 2
        
        # Calculate position size
        pip_value = 10  # USD per pip for standard lot
        position_size = account_risk / (stop_loss_distance * 10000 * pip_value)
        
        # Cap position size
        max_position_size = self.account_balance * 0.1  # Max 10% of account
        position_size = min(position_size, max_position_size)
        
        return position_size, stop_loss_distance
    
    def execute_trade(self, signal_info, position_size, stop_loss_distance):
        """
        Execute trade (placeholder for actual broker integration)
        """
        try:
            signal = signal_info['signal']
            current_price = signal_info['current_price']
            timestamp = signal_info['timestamp']
            
            if signal == 'HOLD':
                return None
            
            # Calculate entry, stop loss, and take profit
            if signal == 'BUY':
                entry_price = current_price
                stop_loss = entry_price - stop_loss_distance
                take_profit = entry_price + stop_loss_distance
                position_type = 'LONG'
            else:  # SELL
                entry_price = current_price
                stop_loss = entry_price + stop_loss_distance
                take_profit = entry_price - stop_loss_distance
                position_type = 'SHORT'
            
            # Create trade record
            trade = {
                'id': f"TRADE_{timestamp.strftime('%Y%m%d_%H%M%S')}",
                'timestamp': timestamp,
                'signal': signal,
                'position_type': position_type,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'position_size': position_size,
                'confidence': signal_info['confidence'],
                'status': 'OPEN'
            }
            
            # Add to current positions
            self.current_positions[trade['id']] = trade
            
            # Log trade
            logging.info(f"Trade executed: {trade['id']} - {signal} at {entry_price:.5f}")
            
            return trade
            
        except Exception as e:
            logging.error(f"Error executing trade: {e}")
            return None
    
    def monitor_positions(self, current_price):
        """
        Monitor open positions and update status
        """
        closed_positions = []
        
        for trade_id, trade in self.current_positions.items():
            if trade['status'] != 'OPEN':
                continue
            
            entry_price = trade['entry_price']
            stop_loss = trade['stop_loss']
            take_profit = trade['take_profit']
            position_type = trade['position_type']
            
            # Check if position should be closed
            should_close = False
            exit_price = current_price
            exit_reason = None
            
            if position_type == 'LONG':
                if current_price <= stop_loss:
                    should_close = True
                    exit_reason = 'STOP_LOSS'
                elif current_price >= take_profit:
                    should_close = True
                    exit_reason = 'TAKE_PROFIT'
            else:  # SHORT
                if current_price >= stop_loss:
                    should_close = True
                    exit_reason = 'STOP_LOSS'
                elif current_price <= take_profit:
                    should_close = True
                    exit_reason = 'TAKE_PROFIT'
            
            if should_close:
                # Calculate PnL
                if position_type == 'LONG':
                    pnl_pips = (exit_price - entry_price) * 10000
                else:
                    pnl_pips = (entry_price - exit_price) * 10000
                
                pnl_usd = pnl_pips * trade['position_size'] * 10  # 10 USD per pip
                
                # Update trade
                trade['exit_price'] = exit_price
                trade['exit_timestamp'] = datetime.now()
                trade['pnl_pips'] = pnl_pips
                trade['pnl_usd'] = pnl_usd
                trade['exit_reason'] = exit_reason
                trade['status'] = 'CLOSED'
                
                # Update account balance
                self.account_balance += pnl_usd
                
                # Move to history
                closed_positions.append(trade)
                del self.current_positions[trade_id]
                
                logging.info(f"Position closed: {trade_id} - {exit_reason} - PnL: {pnl_usd:.2f} USD")
        
        # Add to trade history
        self.trade_history.extend(closed_positions)
        
        return closed_positions
    
    def calculate_performance_metrics(self):
        """
        Calculate comprehensive performance metrics
        """
        if not self.trade_history:
            return {}
        
        trades_df = pd.DataFrame(self.trade_history)
        
        # Basic metrics
        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl_usd'] > 0).sum()
        losing_trades = (trades_df['pnl_usd'] < 0).sum()
        win_rate = winning_trades / total_trades
        
        # PnL metrics
        total_pnl = trades_df['pnl_usd'].sum()
        avg_win = trades_df[trades_df['pnl_usd'] > 0]['pnl_usd'].mean()
        avg_loss = trades_df[trades_df['pnl_usd'] < 0]['pnl_usd'].mean()
        
        # Risk metrics
        max_drawdown = self.calculate_max_drawdown(trades_df['pnl_usd'])
        sharpe_ratio = self.calculate_sharpe_ratio(trades_df['pnl_usd'])
        
        # Time-based metrics
        trades_df['duration'] = pd.to_datetime(trades_df['exit_timestamp']) - pd.to_datetime(trades_df['timestamp'])
        avg_duration = trades_df['duration'].mean()
        
        metrics = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'avg_duration': avg_duration,
            'current_balance': self.account_balance,
            'return_on_initial': (self.account_balance - 10000) / 10000
        }
        
        return metrics
    
    def calculate_max_drawdown(self, returns):
        """Calculate maximum drawdown"""
        cumulative = returns.cumsum()
        running_max = cumulative.cummax()
        drawdown = running_max - cumulative
        return drawdown.max()
    
    def calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        if len(returns) < 2:
            return 0
        excess_returns = returns - risk_free_rate/252
        return excess_returns.mean() / excess_returns.std() * np.sqrt(252)
    
    def generate_performance_report(self):
        """
        Generate comprehensive performance report
        """
        metrics = self.calculate_performance_metrics()
        
        if not metrics:
            logging.info("No performance data available")
            return
        
        print("\n" + "="*50)
        print("TRADING STRATEGY PERFORMANCE REPORT")
        print("="*50)
        print(f"Total Trades: {metrics['total_trades']}")
        print(f"Win Rate: {metrics['win_rate']:.2%}")
        print(f"Total PnL: ${metrics['total_pnl']:.2f}")
        print(f"Current Balance: ${metrics['current_balance']:.2f}")
        print(f"Return on Initial: {metrics['return_on_initial']:.2%}")
        print(f"Max Drawdown: ${metrics['max_drawdown']:.2f}")
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"Average Win: ${metrics['avg_win']:.2f}")
        print(f"Average Loss: ${metrics['avg_loss']:.2f}")
        print("="*50)
        
        # Save report
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'open_positions': len(self.current_positions),
            'trade_history_count': len(self.trade_history)
        }
        
        with open('performance_report.json', 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        logging.info("Performance report generated and saved")
    
    def run_trading_cycle(self):
        """
        Run one complete trading cycle
        """
        try:
            # 1. Fetch market data
            market_data = self.fetch_market_data()
            if market_data is None:
                logging.error("Failed to fetch market data")
                return
            
            # 2. Monitor existing positions
            current_price = market_data['close'].iloc[-1]
            closed_positions = self.monitor_positions(current_price)
            
            # 3. Generate new signals
            signal_info = self.generate_signals(market_data)
            if signal_info is None:
                logging.info("No signal generated")
                return
            
            # 4. Execute new trades if signal is valid
            if signal_info['signal'] != 'HOLD':
                position_size, stop_loss_distance = self.calculate_position_size(signal_info)
                trade = self.execute_trade(signal_info, position_size, stop_loss_distance)
                
                if trade:
                    logging.info(f"New trade executed: {trade['id']}")
            
            # 5. Update performance metrics
            self.generate_performance_report()
            
        except Exception as e:
            logging.error(f"Error in trading cycle: {e}")
    
    def start_live_trading(self, cycle_interval_minutes=240):
        """
        Start live trading with specified cycle interval
        """
        logging.info(f"Starting live trading with {cycle_interval_minutes}-minute cycles")
        
        try:
            while True:
                self.run_trading_cycle()
                
                # Wait for next cycle
                logging.info(f"Waiting {cycle_interval_minutes} minutes for next cycle...")
                time.sleep(cycle_interval_minutes * 60)
                
        except KeyboardInterrupt:
            logging.info("Trading stopped by user")
            self.generate_performance_report()
        except Exception as e:
            logging.error(f"Error in live trading: {e}")
            self.generate_performance_report()

# Example usage
if __name__ == "__main__":
    import time
    
    # Initialize deployment
    deployment = TradingStrategyDeployment()
    
    # Run single cycle for testing
    deployment.run_trading_cycle()
    
    # Uncomment to start live trading
    # deployment.start_live_trading()
