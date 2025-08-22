import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime, timedelta

# Load the trained model
model = joblib.load('improved_forex_model.pkl')

def create_trading_strategy(data, model, threshold=0.65, sl_pips=50, tp_pips=50):
    """
    Create a complete trading strategy with risk management
    """
    # Feature engineering (same as training)
    data['rsi_change'] = data['rsi1'] - data['rsi6']
    data['macd_change'] = data['macd1'] - data['macd6']
    data['close_change'] = data['close1'] - data['close6']
    data['price_volatility'] = data[['close1', 'close2', 'close3', 'close4', 'close5', 'close6']].std(axis=1)
    data['rsi_volatility'] = data[['rsi1', 'rsi2', 'rsi3', 'rsi4', 'rsi5', 'rsi6']].std(axis=1)
    data['ema20_50_cross'] = (data['ema20Slope1'] > 0) & (data['ema50Slope1'] < 0)
    data['ema50_200_cross'] = (data['ema50Slope1'] > 0) & (data['ema200Slope1'] < 0)
    data['rsi_overbought'] = data['rsi1'] > 70
    data['rsi_oversold'] = data['rsi1'] < 30
    data['is_london_session'] = data['hour'].between(8, 16)
    data['is_ny_session'] = data['hour'].between(13, 21)
    data['is_asia_session'] = data['hour'].between(22, 24) | (data['hour'] <= 6)
    
    bool_cols = ['ema20_50_cross', 'ema50_200_cross', 'rsi_overbought', 'rsi_oversold', 
                 'is_london_session', 'is_ny_session', 'is_asia_session']
    data[bool_cols] = data[bool_cols].astype(int)
    
    # Get model predictions
    probabilities = model.predict_proba(data.drop('tipo', axis=1))[:, 1]
    
    # Generate signals
    data['Signal'] = np.where(probabilities > threshold, 1,
                             np.where(probabilities < (1-threshold), 0, np.nan))
    
    # Only consider rows with signals
    signals = data.dropna(subset=['Signal']).copy()
    
    if len(signals) == 0:
        return None
    
    # Calculate trade results
    signals['Correct'] = signals['Signal'] == signals['tipo']
    signals['PnL'] = signals['Correct'] * tp_pips - (~signals['Correct']) * sl_pips
    
    # Add risk management metrics
    signals['Position_Size'] = 0.01  # 1% of account per trade
    signals['Risk_Amount'] = signals['Position_Size'] * sl_pips
    signals['Reward_Amount'] = signals['Position_Size'] * tp_pips
    
    # Calculate cumulative metrics
    signals['Cumulative_PnL'] = signals['PnL'].cumsum()
    signals['Running_Max'] = signals['Cumulative_PnL'].cummax()
    signals['Drawdown'] = signals['Running_Max'] - signals['Cumulative_PnL']
    
    return signals

# Load the dataset
df = pd.read_csv('dataset01_eurusd4h.csv')

# Test different thresholds
thresholds = [0.6, 0.65, 0.7, 0.75]
results = []

for thresh in thresholds:
    strategy = create_trading_strategy(df.copy(), model, threshold=thresh)
    if strategy is not None:
        total_trades = len(strategy)
        winning_trades = strategy['Correct'].sum()
        win_rate = winning_trades / total_trades
        total_pnl = strategy['PnL'].sum()
        profit_factor = abs(strategy[strategy['Correct']]['PnL'].sum() / 
                           strategy[~strategy['Correct']]['PnL'].sum())
        max_drawdown = strategy['Drawdown'].max()
        
        results.append({
            'Threshold': thresh,
            'Trades': total_trades,
            'Win_Rate': win_rate,
            'Total_PnL': total_pnl,
            'Profit_Factor': profit_factor,
            'Max_Drawdown': max_drawdown
        })

# Display results
results_df = pd.DataFrame(results)
print("Strategy Performance by Threshold:")
print(results_df.to_string(index=False))

# Plot results
plt.figure(figsize=(15, 10))

# Win Rate vs Threshold
plt.subplot(2, 2, 1)
plt.plot(results_df['Threshold'], results_df['Win_Rate'], 'o-', linewidth=2, markersize=8)
plt.title('Win Rate vs Confidence Threshold')
plt.xlabel('Threshold')
plt.ylabel('Win Rate')
plt.grid(True)

# Total PnL vs Threshold
plt.subplot(2, 2, 2)
plt.plot(results_df['Threshold'], results_df['Total_PnL'], 'o-', linewidth=2, markersize=8, color='green')
plt.title('Total PnL vs Confidence Threshold')
plt.xlabel('Threshold')
plt.ylabel('Total PnL (pips)')
plt.grid(True)

# Profit Factor vs Threshold
plt.subplot(2, 2, 3)
plt.plot(results_df['Threshold'], results_df['Profit_Factor'], 'o-', linewidth=2, markersize=8, color='purple')
plt.title('Profit Factor vs Confidence Threshold')
plt.xlabel('Threshold')
plt.ylabel('Profit Factor')
plt.grid(True)

# Max Drawdown vs Threshold
plt.subplot(2, 2, 4)
plt.plot(results_df['Threshold'], results_df['Max_Drawdown'], 'o-', linewidth=2, markersize=8, color='red')
plt.title('Max Drawdown vs Confidence Threshold')
plt.xlabel('Threshold')
plt.ylabel('Max Drawdown (pips)')
plt.grid(True)

plt.tight_layout()
plt.show()

# Create the final strategy with optimal threshold
optimal_threshold = results_df.loc[results_df['Profit_Factor'].idxmax(), 'Threshold']
final_strategy = create_trading_strategy(df, model, threshold=optimal_threshold)

# Plot equity curve
plt.figure(figsize=(12, 6))
plt.plot(final_strategy['Cumulative_PnL'], linewidth=2)
plt.title(f'Equity Curve (Threshold={optimal_threshold})')
plt.xlabel('Trade Number')
plt.ylabel('Cumulative PnL (pips)')
plt.grid(True)
plt.show()

# Plot drawdown
plt.figure(figsize=(12, 4))
plt.fill_between(final_strategy.index, final_strategy['Drawdown'], color='red', alpha=0.3)
plt.plot(final_strategy['Drawdown'], color='red', linewidth=1)
plt.title('Drawdown Chart')
plt.xlabel('Trade Number')
plt.ylabel('Drawdown (pips)')
plt.grid(True)
plt.show()

# Save the strategy
final_strategy.to_csv('final_trading_strategy.csv', index=False)
print(f"\nFinal strategy saved with threshold {optimal_threshold}")
print(f"Expected win rate: {results_df[results_df["Threshold"] == optimal_threshold]["Win_Rate"].values[0]:.2%}")
print(f"Expected profit factor: {results_df[results_df["Threshold"] == optimal_threshold]["Profit_Factor"].values[0]:.2f}")

# Create a signal generator function
def generate_live_signal(current_data, model, threshold=optimal_threshold):
    """
    Generate a trading signal for live data
    """
    # Apply same feature engineering
    current_data['rsi_change'] = current_data['rsi1'] - current_data['rsi6']
    current_data['macd_change'] = current_data['macd1'] - current_data['macd6']
    current_data['close_change'] = current_data['close1'] - current_data['close6']
    current_data['price_volatility'] = current_data[['close1', 'close2', 'close3', 'close4', 'close5', 'close6']].std(axis=1)
    current_data['rsi_volatility'] = current_data[['rsi1', 'rsi2', 'rsi3', 'rsi4', 'rsi5', 'rsi6']].std(axis=1)
    current_data['ema20_50_cross'] = (current_data['ema20Slope1'] > 0) & (current_data['ema50Slope1'] < 0)
    current_data['ema50_200_cross'] = (current_data['ema50Slope1'] > 0) & (current_data['ema200Slope1'] < 0)
    current_data['rsi_overbought'] = current_data['rsi1'] > 70
    current_data['rsi_oversold'] = current_data['rsi1'] < 30
    current_data['is_london_session'] = current_data['hour'].between(8, 16)
    current_data['is_ny_session'] = current_data['hour'].between(13, 21)
    current_data['is_asia_session'] = current_data['hour'].between(22, 24) | (current_data['hour'] <= 6)
    
    bool_cols = ['ema20_50_cross', 'ema50_200_cross', 'rsi_overbought', 'rsi_oversold', 
                 'is_london_session', 'is_ny_session', 'is_asia_session']
    current_data[bool_cols] = current_data[bool_cols].astype(int)
    
    # Get prediction
    buy_prob = model.predict_proba(current_data.drop('tipo', axis=1))[:, 1][0]
    
    # Generate signal
    if buy_prob > threshold:
        return 'BUY', buy_prob
    elif buy_prob < (1 - threshold):
        return 'SELL', buy_prob
    else:
        return 'HOLD', buy_prob

# Example of how to use the signal generator
print("\n=== LIVE SIGNAL GENERATOR ===")
print("To generate a live signal, use:")
print("signal, probability = generate_live_signal(current_data, model)")
print("Where current_data is a DataFrame with the same structure as your training data")
