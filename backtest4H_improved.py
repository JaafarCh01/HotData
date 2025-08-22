import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime

# Load the original winning-patterns model
print("Loading the winning-patterns model...")
model = joblib.load('improved_forex_model.pkl')

# Get the feature names from the model
if hasattr(model, 'feature_names_in_'):
    model_feature_names = model.feature_names_in_
    print(f"Model expects {len(model_feature_names)} features")
else:
    # Fallback to the known feature order from feature importance
    model_feature_names = [
        'ema200Slope1', 'close1', 'close2', 'close4', 'close5', 'close3', 'close6', 'std6', 'macd6', 'std5',
        'rsi_volatility', 'std3', 'std1', 'ema200Slope5', 'ema200Slope6', 'std4', 'macd5', 'std2', 'ema200Slope2',
        'stoch6', 'macd4', 'BB_up_percen1', 'macd2', 'macd_change', 'force6', 'mom6', 'force1', 'bearsPower1',
        'rsi1', 'ema200Slope4', 'WPR1', 'force3', 'WPR6', 'mom5', 'macd1', 'cci6', 'ema200Slope3', 'rsi6',
        'bullsPower6', 'stoch5', 'force5', 'ema100Slope6', 'macd3', 'rsi4', 'rsi2', 'cci1', 'force4', 'rsi_change',
        'ema20Slope1', 'stoch3', 'stoch2', 'cci5', 'WPR5', 'mom1', 'bullsPower3', 'bearsPower6', 'stoch4',
        'force2', 'WPR4', 'stoch1', 'bullsPower2', 'mom2', 'mom3', 'ema50Slope1', 'bearsPower3', 'ema100Slope1',
        'rsi5', 'cci3', 'WPR3', 'bearsPower5', 'WPR2', 'mom4', 'ema100Slope2', 'rsi3', 'cci4', 'ema100Slope5',
        'bullsPower1', 'bullsPower5', 'ema50Slope6', 'bullsPower4', 'bearsPower4', 'cci2', 'ema100Slope4',
        'bearsPower2', 'ema50Slope3', 'BB_up_percen6', 'ema50Slope2', 'ema100Slope3', 'ema50Slope5', 'ema20Slope6',
        'ema20Slope2', 'BB_up_percen4', 'ema50Slope4', 'ema20Slope3', 'BB_up_percen3', 'BB_up_percen2',
        'ema20Slope4', 'BB_up_percen5', 'ema20Slope5', 'dayOfWeek', 'hour', 'is_asia_session', 'is_london_session',
        'is_ny_session', 'rsi_overbought', 'ema20_50_cross', 'ema50_200_cross', 'rsi_oversold', 'price_volatility',
        'close_change'
    ]

# Load the new dataset
print("Loading new dataset...")
new_df = pd.read_csv('EURUSD_ForexTrading_4hrs_05.05.2003_to_16.10.2021.csv')
new_df['Gmt time'] = pd.to_datetime(new_df['Gmt time'], format='%d.%m.%Y %H:%M:%S.%f')
new_df = new_df.sort_values('Gmt time').reset_index(drop=True)

print(f"Dataset shape: {new_df.shape}")
print(f"Date range: {new_df['Gmt time'].min()} to {new_df['Gmt time'].max()}")

def compute_technical_indicators(df):
    """Compute all technical indicators needed for the model"""
    indicators = pd.DataFrame(index=df.index)
    
    # Price data
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # RSI
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    for i in range(6):
        indicators[f'rsi{i+1}'] = rsi.shift(i)
    
    # Stochastic
    lowest_low = low.rolling(window=14).min()
    highest_high = high.rolling(window=14).max()
    k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
    
    for i in range(6):
        indicators[f'stoch{i+1}'] = k_percent.shift(i)
    
    # EMA slopes
    for period in [20, 50, 100, 200]:
        ema = close.ewm(span=period, adjust=False).mean()
        ema_slope = ema.diff()
        for i in range(6):
            indicators[f'ema{period}Slope{i+1}'] = ema_slope.shift(i)
    
    # Standard Deviation
    std = close.rolling(window=20).std()
    for i in range(6):
        indicators[f'std{i+1}'] = std.shift(i)
    
    # Momentum
    mom = close.diff(10)
    for i in range(6):
        indicators[f'mom{i+1}'] = mom.shift(i)
    
    # Bollinger Bands
    sma = close.rolling(window=20).mean()
    std_bb = close.rolling(window=20).std()
    upper_band = sma + (std_bb * 2)
    lower_band = sma - (std_bb * 2)
    bb_percent = (close - lower_band) / (upper_band - lower_band) * 100
    
    for i in range(6):
        indicators[f'BB_up_percen{i+1}'] = bb_percent.shift(i)
    
    # CCI
    tp = (high + low + close) / 3
    sma_cci = tp.rolling(window=14).mean()
    mad = tp.rolling(window=14).apply(lambda x: np.fabs(x - x.mean()).mean())
    cci = (tp - sma_cci) / (0.015 * mad)
    
    for i in range(6):
        indicators[f'cci{i+1}'] = cci.shift(i)
    
    # Force Index
    force = (close.diff(1)) * volume
    force_smooth = force.rolling(window=13).mean()
    
    for i in range(6):
        indicators[f'force{i+1}'] = force_smooth.shift(i)
    
    # MACD
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    
    for i in range(6):
        indicators[f'macd{i+1}'] = macd_line.shift(i)
    
    # Bears/Bulls Power (using Force Index as approximation)
    for i in range(6):
        indicators[f'bearsPower{i+1}'] = (-force_smooth).shift(i)
        indicators[f'bullsPower{i+1}'] = force_smooth.shift(i)
    
    # Williams %R
    highest_high_wr = high.rolling(window=14).max()
    lowest_low_wr = low.rolling(window=14).min()
    wr = -100 * (highest_high_wr - close) / (highest_high_wr - lowest_low_wr)
    
    for i in range(6):
        indicators[f'WPR{i+1}'] = wr.shift(i)
    
    # Close prices
    for i in range(6):
        indicators[f'close{i+1}'] = close.shift(i)
    
    # Hour and day of week
    indicators['hour'] = df['Gmt time'].dt.hour
    indicators['dayOfWeek'] = df['Gmt time'].dt.dayofweek
    
    # Add tipo column (dummy values for compatibility)
    indicators['tipo'] = 0
    
    return indicators

# Compute indicators
print("\nComputing technical indicators...")
indicators_df = compute_technical_indicators(new_df)

# Remove rows with NaN values
indicators_df = indicators_df.dropna()
print(f"Data after removing NaN: {indicators_df.shape}")
print(f"Available columns: {list(indicators_df.columns)}")

# Feature engineering
print("\nApplying feature engineering...")
indicators_df = indicators_df.copy()

indicators_df = indicators_df.assign(
    rsi_change = indicators_df['rsi1'] - indicators_df['rsi6'],
    macd_change = indicators_df['macd1'] - indicators_df['macd6'],
    close_change = indicators_df['close1'] - indicators_df['close6'],
    price_volatility = indicators_df[['close1', 'close2', 'close3', 'close4', 'close5', 'close6']].std(axis=1),
    rsi_volatility = indicators_df[['rsi1', 'rsi2', 'rsi3', 'rsi4', 'rsi5', 'rsi6']].std(axis=1),
    ema20_50_cross = (indicators_df['ema20Slope1'] > 0) & (indicators_df['ema50Slope1'] < 0),
    ema50_200_cross = (indicators_df['ema50Slope1'] > 0) & (indicators_df['ema200Slope1'] < 0),
    rsi_overbought = indicators_df['rsi1'] > 70,
    rsi_oversold = indicators_df['rsi1'] < 30,
    is_london_session = indicators_df['hour'].between(8, 16),
    is_ny_session = indicators_df['hour'].between(13, 21),
    is_asia_session = indicators_df['hour'].between(22, 24) | (indicators_df['hour'] <= 6)
)

# Convert boolean columns to int
bool_cols = ['ema20_50_cross', 'ema50_200_cross', 'rsi_overbought', 'rsi_oversold', 
             'is_london_session', 'is_ny_session', 'is_asia_session']
indicators_df[bool_cols] = indicators_df[bool_cols].astype(int)

# Prepare data for prediction - ensure correct feature order
print(f"\nAvailable features in dataset: {len(indicators_df.columns)}")
print(f"Required features: {len(model_feature_names)}")

# Check for missing features
missing_features = set(model_feature_names) - set(indicators_df.columns)
if missing_features:
    print(f"Missing features: {missing_features}")
    raise ValueError(f"Missing required features: {missing_features}")

# Check for extra features
extra_features = set(indicators_df.columns) - set(model_feature_names) - {'tipo'}
if extra_features:
    print(f"Extra features (will be ignored): {extra_features}")

# Select features in the exact order expected by the model
X_new = indicators_df[model_feature_names]

# Make predictions
print("\nGenerating predictions...")
probabilities = model.predict_proba(X_new)[:, 1]

# Define the simulate_trades function first
def simulate_trades(signals_df, sl_pips=50, tp_pips=50, max_bars=10):
    """Simulate trades with proper SL/TP management"""
    trades = []
    
    for idx, row in signals_df.iterrows():
        entry_price = row['close']
        signal = row['signal']
        entry_time = row['datetime']
        
        if signal == 1:  # Buy signal
            sl_price = entry_price - (sl_pips / 10000)
            tp_price = entry_price + (tp_pips / 10000)
        else:  # Sell signal
            sl_price = entry_price + (sl_pips / 10000)
            tp_price = entry_price - (tp_pips / 10000)
        
        # Look forward to see if SL or TP is hit
        future_data = new_df[new_df['Gmt time'] > entry_time].copy()
        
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
            
            # If trade doesn't hit SL/TP within max_bars, close it
            if bars_held >= max_bars:
                exit_price = future_row['close']
                exit_time = future_row['Gmt time']
                break
        
        # Calculate PnL
        if signal == 1:  # Buy
            pnl_pips = (exit_price - entry_price) * 10000
        else:  # Sell
            pnl_pips = (entry_price - exit_price) * 10000
        
        trade_result = {
            'entry_time': entry_time,
            'exit_time': exit_time,
            'signal': 'Buy' if signal == 1 else 'Sell',
            'entry_price': entry_price,
            'exit_price': exit_price,
            'pnl_pips': pnl_pips,
            'hit_tp': hit_tp,
            'hit_sl': hit_sl,
            'bars_held': bars_held,
            'confidence': row['buy_probability'] if signal == 1 else 1 - row['buy_probability']
        }
        
        trades.append(trade_result)
    
    return pd.DataFrame(trades)

# Test multiple thresholds and risk management strategies
print("\nTesting different strategies...")

strategies = [
    {'threshold': 0.75, 'sl_pips': 50, 'tp_pips': 50, 'max_bars': 10},
    {'threshold': 0.80, 'sl_pips': 50, 'tp_pips': 50, 'max_bars': 10},
    {'threshold': 0.85, 'sl_pips': 50, 'tp_pips': 50, 'max_bars': 10},
    {'threshold': 0.75, 'sl_pips': 30, 'tp_pips': 60, 'max_bars': 8},  # Tighter SL, wider TP
    {'threshold': 0.80, 'sl_pips': 30, 'tp_pips': 60, 'max_bars': 8},
    {'threshold': 0.75, 'sl_pips': 40, 'tp_pips': 80, 'max_bars': 12},  # Wider TP
    {'threshold': 0.80, 'sl_pips': 40, 'tp_pips': 80, 'max_bars': 12},
]

best_strategy = None
best_score = -float('inf')

for i, strategy in enumerate(strategies):
    threshold = strategy['threshold']
    sl_pips = strategy['sl_pips']
    tp_pips = strategy['tp_pips']
    max_bars = strategy['max_bars']
    
    # Generate signals
    signals = np.where(probabilities > threshold, 1, 
                     np.where(probabilities < (1-threshold), 0, np.nan))
    
    # Create signals DataFrame for this strategy
    temp_signals_df = pd.DataFrame({
        'datetime': new_df.loc[indicators_df.index, 'Gmt time'],
        'close': new_df.loc[indicators_df.index, 'close'],
        'signal': signals,
        'buy_probability': probabilities,
        'high': new_df.loc[indicators_df.index, 'high'],
        'low': new_df.loc[indicators_df.index, 'low']
    }).dropna()
    
    if len(temp_signals_df) > 0:
        # Simulate trades for this strategy
        temp_trades_df = simulate_trades(temp_signals_df, sl_pips, tp_pips, max_bars)
        
        if len(temp_trades_df) > 0:
            win_rate = (temp_trades_df['pnl_pips'] > 0).mean()
            total_pnl = temp_trades_df['pnl_pips'].sum()
            avg_pnl = temp_trades_df['pnl_pips'].mean()
            
            # Calculate drawdown
            temp_trades_df['cumulative_pnl'] = temp_trades_df['pnl_pips'].cumsum()
            temp_trades_df['running_max'] = temp_trades_df['cumulative_pnl'].cummax()
            temp_trades_df['drawdown'] = temp_trades_df['running_max'] - temp_trades_df['cumulative_pnl']
            max_drawdown = temp_trades_df['drawdown'].max()
            
            # Calculate score (weighted combination of metrics)
            score = (win_rate * 0.4 + (total_pnl / 1000) * 0.3 + (avg_pnl / 10) * 0.2 - (max_drawdown / 1000) * 0.1)
            
            print(f"Strategy {i+1} (T:{threshold}, SL:{sl_pips}, TP:{tp_pips}, Bars:{max_bars}): "
                  f"{len(temp_trades_df)} trades, Win rate: {win_rate:.2%}, "
                  f"Total PnL: {total_pnl:.0f} pips, Avg: {avg_pnl:.2f} pips, "
                  f"Max DD: {max_drawdown:.0f} pips, Score: {score:.3f}")
            
            # Select best strategy based on score
            if score > best_score:
                best_score = score
                best_strategy = strategy
                best_signals_df = temp_signals_df.copy()
                best_trades_df = temp_trades_df.copy()

if best_strategy:
    print(f"\nSelected best strategy: Threshold={best_strategy['threshold']}, "
          f"SL={best_strategy['sl_pips']} pips, TP={best_strategy['tp_pips']} pips, "
          f"Max bars={best_strategy['max_bars']}")
    
    # Use the best strategy results
    signals_df = best_signals_df
    trades_df = best_trades_df
else:
    print("No valid strategies found!")
    exit()

# Print final signal summary
print(f"\nNumber of high-confidence signals identified: {len(signals_df)}")
print(f"Buy signals: {(signals_df['signal'] == 1).sum()}")
print(f"Sell signals: {(signals_df['signal'] == 0).sum()}")

# Calculate performance metrics
print(f"\n=== TRADING PERFORMANCE ===")
print(f"Total trades: {len(trades_df)}")
print(f"Winning trades: {(trades_df['pnl_pips'] > 0).sum()}")
print(f"Losing trades: {(trades_df['pnl_pips'] < 0).sum()}")
print(f"Win rate: {(trades_df['pnl_pips'] > 0).mean():.2%}")
print(f"Total PnL: {trades_df['pnl_pips'].sum():.0f} pips")
print(f"Average PnL per trade: {trades_df['pnl_pips'].mean():.2f} pips")
print(f"Max win: {trades_df['pnl_pips'].max():.0f} pips")
print(f"Max loss: {trades_df['pnl_pips'].min():.0f} pips")

# Calculate drawdown
trades_df['cumulative_pnl'] = trades_df['pnl_pips'].cumsum()
trades_df['running_max'] = trades_df['cumulative_pnl'].cummax()
trades_df['drawdown'] = trades_df['running_max'] - trades_df['cumulative_pnl']
max_drawdown = trades_df['drawdown'].max()

print(f"Max drawdown: {max_drawdown:.0f} pips")

# Additional analysis
print(f"\n=== SIGNAL ANALYSIS ===")
print(f"Average buy probability: {trades_df['confidence'].mean():.3f}")
print(f"Buy probability range: {trades_df['confidence'].min():.3f} - {trades_df['confidence'].max():.3f}")

# Analyze performance by time periods
trades_df['year'] = trades_df['entry_time'].dt.year
yearly_performance = trades_df.groupby('year').agg({
    'pnl_pips': ['count', 'sum', 'mean'],
    'hit_tp': 'mean'
}).round(2)

print(f"\n=== YEARLY PERFORMANCE ===")
print(yearly_performance)

# Plot equity curve
plt.figure(figsize=(12, 6))
plt.plot(trades_df['entry_time'], trades_df['cumulative_pnl'], linewidth=2)
plt.title('Equity Curve - Optimized Strategy')
plt.xlabel('Date')
plt.ylabel('Cumulative PnL (pips)')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('equity_curve_optimized.png', dpi=300, bbox_inches='tight')
plt.show()

# Plot drawdown
plt.figure(figsize=(12, 4))
plt.fill_between(trades_df['entry_time'], trades_df['drawdown'], color='red', alpha=0.3)
plt.plot(trades_df['entry_time'], trades_df['drawdown'], color='red', linewidth=1)
plt.title('Drawdown Chart')
plt.xlabel('Date')
plt.ylabel('Drawdown (pips)')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('drawdown_chart_optimized.png', dpi=300, bbox_inches='tight')
plt.show()

# Analyze by confidence level
trades_df['confidence_bucket'] = pd.cut(trades_df['confidence'], 
                                         bins=[0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
                                         labels=['75-80%', '80-85%', '85-90%', '90-95%', '95-100%'])

confidence_analysis = trades_df.groupby('confidence_bucket', observed=False).agg({
    'pnl_pips': ['mean', 'sum', 'count'],
    'hit_tp': 'mean'
}).round(2)

print("\n=== PERFORMANCE BY CONFIDENCE LEVEL ===")
print(confidence_analysis)

# Save results
trades_df.to_csv('optimized_trading_results.csv', index=False)
print("\nDetailed trades saved to 'optimized_trading_results.csv'")

# Additional insights
print(f"\n=== ADDITIONAL INSIGHTS ===")
print(f"Profit factor: {abs(trades_df[trades_df['pnl_pips'] > 0]['pnl_pips'].sum() / trades_df[trades_df['pnl_pips'] < 0]['pnl_pips'].sum()):.2f}")
print(f"Average winning trade: {trades_df[trades_df['pnl_pips'] > 0]['pnl_pips'].mean():.2f} pips")
print(f"Average losing trade: {trades_df[trades_df['pnl_pips'] < 0]['pnl_pips'].mean():.2f} pips")
print(f"Take profit hit rate: {trades_df['hit_tp'].mean():.2%}")
print(f"Stop loss hit rate: {trades_df['hit_sl'].mean():.2%}")
print(f"Average bars held: {trades_df['bars_held'].mean():.1f}")

# Market session analysis
trades_df['session'] = pd.cut(trades_df['entry_time'].dt.hour, 
                              bins=[0, 6, 16, 21, 24], 
                              labels=['Asia', 'London', 'NY', 'Asia'], 
                              include_lowest=True, ordered=False)

session_performance = trades_df.groupby('session').agg({
    'pnl_pips': ['count', 'sum', 'mean'],
    'hit_tp': 'mean'
}).round(2)

print(f"\n=== SESSION PERFORMANCE ===")
print(session_performance)
