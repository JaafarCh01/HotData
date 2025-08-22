import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AdvancedForexStrategy:
    """
    Advanced Forex Trading Strategy with Ensemble Learning and Risk Management
    """
    
    def __init__(self, model_path='improved_forex_model.pkl'):
        self.model = joblib.load(model_path)
        self.scaler = StandardScaler()
        self.ensemble_models = {}
        self.feature_importance = None
        
    def enhanced_feature_engineering(self, df):
        """
        Enhanced feature engineering with advanced technical indicators
        """
        indicators = pd.DataFrame(index=df.index)
        
        # Price data
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # === BASIC INDICATORS (existing) ===
        # RSI with multiple timeframes
        for period in [14, 21, 30]:
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            indicators[f'rsi_{period}'] = rsi
        
        # === ADVANCED FEATURES ===
        
        # 1. Price Action Patterns
        indicators['body_size'] = abs(close - close.shift(1))
        indicators['upper_shadow'] = high - np.maximum(close, close.shift(1))
        indicators['lower_shadow'] = np.minimum(close, close.shift(1)) - low
        indicators['body_ratio'] = indicators['body_size'] / (high - low)
        
        # 2. Volatility Indicators
        indicators['atr'] = self.calculate_atr(high, low, close, period=14)
        indicators['volatility_ratio'] = indicators['atr'] / close
        indicators['price_range'] = (high - low) / close
        
        # 3. Momentum Divergence
        indicators['rsi_momentum'] = indicators['rsi_14'].diff(3)
        indicators['price_momentum'] = close.pct_change(3)
        indicators['momentum_divergence'] = np.where(
            (indicators['rsi_momentum'] > 0) & (indicators['price_momentum'] < 0), 1,
            np.where((indicators['rsi_momentum'] < 0) & (indicators['price_momentum'] > 0), -1, 0)
        )
        
        # 4. Support/Resistance Levels
        indicators['support_level'] = low.rolling(20).min()
        indicators['resistance_level'] = high.rolling(20).max()
        indicators['distance_to_support'] = (close - indicators['support_level']) / close
        indicators['distance_to_resistance'] = (indicators['resistance_level'] - close) / close
        
        # 5. Volume Analysis
        indicators['volume_sma'] = volume.rolling(20).mean()
        indicators['volume_ratio'] = volume / indicators['volume_sma']
        indicators['volume_price_trend'] = (close - close.shift(1)) * volume
        
        # 6. Market Structure
        indicators['higher_high'] = (high > high.shift(1)) & (high.shift(1) > high.shift(2))
        indicators['lower_low'] = (low < low.shift(1)) & (low.shift(1) < low.shift(2))
        indicators['trend_strength'] = abs(close - close.shift(20)) / indicators['atr']
        
        # 7. Time-based Features
        indicators['hour'] = df['Gmt time'].dt.hour
        indicators['day_of_week'] = df['Gmt time'].dt.dayofweek
        indicators['month'] = df['Gmt time'].dt.month
        indicators['quarter'] = df['Gmt time'].dt.quarter
        
        # 8. Session Overlaps
        indicators['london_ny_overlap'] = ((indicators['hour'] >= 13) & (indicators['hour'] <= 16)).astype(int)
        indicators['asia_london_overlap'] = ((indicators['hour'] >= 8) & (indicators['hour'] <= 10)).astype(int)
        
        # 9. Economic Calendar Events (dummy for now)
        indicators['high_impact_news'] = 0  # Would be populated with economic calendar data
        
        # 10. Correlation Features
        indicators['eur_usd_correlation'] = close.rolling(50).corr(close.shift(1))
        
        return indicators
    
    def calculate_atr(self, high, low, close, period=14):
        """Calculate Average True Range"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    
    def create_ensemble_model(self, X_train, y_train):
        """
        Create ensemble of multiple models for better prediction
        """
        # Base models
        rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
        
        # Ensemble
        ensemble = VotingClassifier(
            estimators=[('rf', rf), ('gb', gb)],
            voting='soft'
        )
        
        # Train ensemble
        ensemble.fit(X_train, y_train)
        self.ensemble_models['voting'] = ensemble
        
        return ensemble
    
    def risk_management_system(self, signals_df, account_balance=10000, risk_per_trade=0.02):
        """
        Advanced risk management system
        """
        risk_managed_signals = signals_df.copy()
        
        # Position sizing based on Kelly Criterion
        win_rate = 0.75  # From your model performance
        avg_win = 50  # pips
        avg_loss = 50  # pips
        
        kelly_fraction = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
        kelly_fraction = max(0.01, min(0.25, kelly_fraction))  # Cap between 1% and 25%
        
        # Calculate position size
        risk_amount = account_balance * risk_per_trade
        pip_value = 10  # For standard lot (100k)
        position_size = risk_amount / (avg_loss * pip_value)
        
        risk_managed_signals['position_size'] = position_size
        risk_managed_signals['kelly_fraction'] = kelly_fraction
        risk_managed_signals['risk_amount'] = risk_amount
        
        # Dynamic stop loss based on volatility
        risk_managed_signals['dynamic_sl'] = risk_managed_signals['atr'] * 2
        
        return risk_managed_signals
    
    def market_regime_detection(self, df):
        """
        Detect market regime (trending, ranging, volatile)
        """
        close = df['close']
        
        # Trend detection
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()
        
        # Volatility regime
        volatility = close.rolling(20).std()
        vol_percentile = volatility.rolling(100).rank(pct=True)
        
        # Market regime classification
        regime = pd.Series(index=df.index, dtype=str)
        
        # Trending market
        trend_condition = (sma_20 > sma_50) & (close > sma_20)
        regime[trend_condition] = 'uptrend'
        
        trend_condition = (sma_20 < sma_50) & (close < sma_20)
        regime[trend_condition] = 'downtrend'
        
        # Ranging market
        range_condition = (vol_percentile < 0.3) & (abs(sma_20 - sma_50) / close < 0.001)
        regime[range_condition] = 'ranging'
        
        # Volatile market
        volatile_condition = vol_percentile > 0.8
        regime[volatile_condition] = 'volatile'
        
        # Default to ranging
        regime = regime.fillna('ranging')
        
        return regime
    
    def adaptive_thresholds(self, probabilities, market_regime):
        """
        Adaptive confidence thresholds based on market regime
        """
        thresholds = pd.Series(index=probabilities.index, dtype=float)
        
        # Higher threshold for volatile markets
        thresholds[market_regime == 'volatile'] = 0.85
        thresholds[market_regime == 'ranging'] = 0.75
        thresholds[market_regime == 'uptrend'] = 0.80
        thresholds[market_regime == 'downtrend'] = 0.80
        
        return thresholds
    
    def backtest_with_risk_management(self, df, initial_balance=10000):
        """
        Comprehensive backtesting with risk management
        """
        # Compute enhanced features
        indicators = self.enhanced_feature_engineering(df)
        indicators = indicators.dropna()
        
        # Market regime detection
        market_regime = self.market_regime_detection(df.loc[indicators.index])
        
        # Generate predictions
        X = indicators[self.model.feature_names_in_]
        probabilities = self.model.predict_proba(X)[:, 1]
        
        # Adaptive thresholds
        thresholds = self.adaptive_thresholds(probabilities, market_regime)
        
        # Generate signals
        signals = np.where(probabilities > thresholds, 1, 
                          np.where(probabilities < (1 - thresholds), 0, np.nan))
        
        # Create signals DataFrame
        signals_df = pd.DataFrame({
            'datetime': df.loc[indicators.index, 'Gmt time'],
            'close': df.loc[indicators.index, 'close'],
            'signal': signals,
            'probability': probabilities,
            'threshold': thresholds,
            'market_regime': market_regime,
            'atr': indicators['atr']
        }).dropna()
        
        # Apply risk management
        signals_df = self.risk_management_system(signals_df, initial_balance)
        
        # Simulate trades
        trades = self.simulate_trades_advanced(signals_df, df)
        
        return trades, signals_df
    
    def simulate_trades_advanced(self, signals_df, price_df):
        """
        Advanced trade simulation with dynamic SL/TP
        """
        trades = []
        
        for idx, row in signals_df.iterrows():
            entry_price = row['close']
            signal = row['signal']
            entry_time = row['datetime']
            atr = row['atr']
            position_size = row['position_size']
            
            # Dynamic SL/TP based on ATR
            sl_distance = atr * 2
            tp_distance = atr * 2
            
            if signal == 1:  # Buy
                sl_price = entry_price - sl_distance
                tp_price = entry_price + tp_distance
            else:  # Sell
                sl_price = entry_price + sl_distance
                tp_price = entry_price - tp_distance
            
            # Look forward for exit
            future_data = price_df[price_df['Gmt time'] > entry_time].copy()
            
            hit_sl = False
            hit_tp = False
            exit_price = entry_price
            exit_time = entry_time
            bars_held = 0
            
            for _, future_row in future_data.iterrows():
                bars_held += 1
                
                if signal == 1:  # Buy
                    if future_row['high'] >= tp_price:
                        hit_tp = True
                        exit_price = tp_price
                        exit_time = future_row['Gmt time']
                        break
                    elif future_row['low'] <= sl_price:
                        hit_sl = True
                        exit_price = sl_price
                        exit_time = future_row['Gmt time']
                        break
                else:  # Sell
                    if future_row['low'] <= tp_price:
                        hit_tp = True
                        exit_price = tp_price
                        exit_time = future_row['Gmt time']
                        break
                    elif future_row['high'] >= sl_price:
                        hit_sl = True
                        exit_price = sl_price
                        exit_time = future_row['Gmt time']
                        break
                
                # Time-based exit
                if bars_held >= 20:
                    exit_price = future_row['close']
                    exit_time = future_row['Gmt time']
                    break
            
            # Calculate PnL
            if signal == 1:  # Buy
                pnl_pips = (exit_price - entry_price) * 10000
            else:  # Sell
                pnl_pips = (entry_price - exit_price) * 10000
            
            # Calculate monetary PnL
            pnl_monetary = pnl_pips * position_size * 10  # 10 USD per pip for standard lot
            
            trade_result = {
                'entry_time': entry_time,
                'exit_time': exit_time,
                'signal': 'Buy' if signal == 1 else 'Sell',
                'entry_price': entry_price,
                'exit_price': exit_price,
                'pnl_pips': pnl_pips,
                'pnl_monetary': pnl_monetary,
                'hit_tp': hit_tp,
                'hit_sl': hit_sl,
                'bars_held': bars_held,
                'confidence': row['probability'],
                'market_regime': row['market_regime'],
                'position_size': position_size,
                'atr': atr
            }
            
            trades.append(trade_result)
        
        return pd.DataFrame(trades)
    
    def performance_analysis(self, trades_df):
        """
        Comprehensive performance analysis
        """
        print("=== ADVANCED PERFORMANCE ANALYSIS ===")
        
        # Basic metrics
        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl_pips'] > 0).sum()
        losing_trades = (trades_df['pnl_pips'] < 0).sum()
        win_rate = winning_trades / total_trades
        
        print(f"Total Trades: {total_trades}")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Total PnL: {trades_df['pnl_monetary'].sum():.2f} USD")
        print(f"Average PnL per Trade: {trades_df['pnl_monetary'].mean():.2f} USD")
        
        # Risk metrics
        max_drawdown = self.calculate_max_drawdown(trades_df['pnl_monetary'])
        sharpe_ratio = self.calculate_sharpe_ratio(trades_df['pnl_monetary'])
        
        print(f"Max Drawdown: {max_drawdown:.2f} USD")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        
        # Performance by market regime
        regime_performance = trades_df.groupby('market_regime').agg({
            'pnl_monetary': ['count', 'sum', 'mean'],
            'pnl_pips': 'mean'
        }).round(2)
        
        print("\n=== PERFORMANCE BY MARKET REGIME ===")
        print(regime_performance)
        
        # Confidence analysis
        confidence_bins = pd.cut(trades_df['confidence'], 
                                bins=[0.7, 0.8, 0.85, 0.9, 0.95, 1.0],
                                labels=['70-80%', '80-85%', '85-90%', '90-95%', '95-100%'])
        
        confidence_performance = trades_df.groupby(confidence_bins).agg({
            'pnl_monetary': ['count', 'sum', 'mean'],
            'pnl_pips': 'mean'
        }).round(2)
        
        print("\n=== PERFORMANCE BY CONFIDENCE LEVEL ===")
        print(confidence_performance)
        
        return {
            'total_trades': total_trades,
            'win_rate': win_rate,
            'total_pnl': trades_df['pnl_monetary'].sum(),
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio
        }
    
    def calculate_max_drawdown(self, returns):
        """Calculate maximum drawdown"""
        cumulative = returns.cumsum()
        running_max = cumulative.cummax()
        drawdown = running_max - cumulative
        return drawdown.max()
    
    def calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        excess_returns = returns - risk_free_rate/252  # Daily risk-free rate
        return excess_returns.mean() / excess_returns.std() * np.sqrt(252)

# Usage example
if __name__ == "__main__":
    # Load data
    df = pd.read_csv('EURUSD_ForexTrading_4hrs_05.05.2003_to_16.10.2021.csv')
    df['Gmt time'] = pd.to_datetime(df['Gmt time'], format='%d.%m.%Y %H:%M:%S.%f')
    df = df.sort_values('Gmt time').reset_index(drop=True)
    
    # Initialize strategy
    strategy = AdvancedForexStrategy()
    
    # Run backtest
    trades_df, signals_df = strategy.backtest_with_risk_management(df)
    
    # Performance analysis
    performance = strategy.performance_analysis(trades_df)
    
    # Save results
    trades_df.to_csv('advanced_trading_results.csv', index=False)
    signals_df.to_csv('advanced_signals.csv', index=False)
    
    print("\nResults saved to 'advanced_trading_results.csv' and 'advanced_signals.csv'")
