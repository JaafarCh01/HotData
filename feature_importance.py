import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load the dataset
df = pd.read_csv('dataset01_eurusd4h.csv')

# Feature Engineering (same as before)
print("Creating features...")
df['rsi_change'] = df['rsi1'] - df['rsi6']
df['macd_change'] = df['macd1'] - df['macd6']
df['close_change'] = df['close1'] - df['close6']
df['price_volatility'] = df[['close1', 'close2', 'close3', 'close4', 'close5', 'close6']].std(axis=1)
df['rsi_volatility'] = df[['rsi1', 'rsi2', 'rsi3', 'rsi4', 'rsi5', 'rsi6']].std(axis=1)
df['ema20_50_cross'] = (df['ema20Slope1'] > 0) & (df['ema50Slope1'] < 0)
df['ema50_200_cross'] = (df['ema50Slope1'] > 0) & (df['ema200Slope1'] < 0)
df['rsi_overbought'] = df['rsi1'] > 70
df['rsi_oversold'] = df['rsi1'] < 30
df['is_london_session'] = df['hour'].between(8, 16)
df['is_ny_session'] = df['hour'].between(13, 21)
df['is_asia_session'] = df['hour'].between(22, 24) | (df['hour'] <= 6)

bool_cols = ['ema20_50_cross', 'ema50_200_cross', 'rsi_overbought', 'rsi_oversold', 
             'is_london_session', 'is_ny_session', 'is_asia_session']
df[bool_cols] = df[bool_cols].astype(int)

# Prepare data
X = df.drop('tipo', axis=1)
y = df['tipo']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train model with best parameters
print("\nTraining model with best parameters...")
model = RandomForestClassifier(
    n_estimators=200, 
    max_depth=None, 
    min_samples_split=2, 
    min_samples_leaf=1, 
    random_state=42
)
model.fit(X_train, y_train)

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 15 Most Important Features:")
print(feature_importance.head(15))

# Plot feature importance
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(15)
sns.barplot(x='Importance', y='Feature', data=top_features)
plt.title('Top 15 Important Features')
plt.tight_layout()
plt.show()

# Backtesting Framework
print("\n=== BACKTESTING RESULTS ===")

def backtest_strategy(model, X, y, threshold=0.6, sl_pips=50, tp_pips=50):
    """Backtest the trading strategy"""
    # Get probabilities
    probabilities = model.predict_proba(X)[:, 1]
    
    # Create signals DataFrame
    signals = pd.DataFrame({
        'Actual': y.values,
        'Buy_Prob': probabilities,
        'Signal': np.where(probabilities > threshold, 1,
                          np.where(probabilities < (1-threshold), 0, np.nan))
    })
    
    # Remove rows with no signal
    signals = signals.dropna()
    
    if len(signals) == 0:
        return None
    
    # Calculate trade results
    signals['Correct'] = signals['Actual'] == signals['Signal']
    signals['PnL'] = signals['Correct'] * tp_pips - (~signals['Correct']) * sl_pips
    
    # Calculate metrics
    total_trades = len(signals)
    winning_trades = signals['Correct'].sum()
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    total_pnl = signals['PnL'].sum()
    avg_win = signals[signals['Correct']]['PnL'].mean() if winning_trades > 0 else 0
    avg_loss = signals[~signals['Correct']]['PnL'].mean() if (total_trades - winning_trades) > 0 else 0
    profit_factor = abs(signals[signals['Correct']]['PnL'].sum() / signals[~signals['Correct']]['PnL'].sum()) if signals[~signals['Correct']]['PnL'].sum() != 0 else float('inf')
    
    # Calculate drawdown
    signals['Cumulative_PnL'] = signals['PnL'].cumsum()
    signals['Running_Max'] = signals['Cumulative_PnL'].cummax()
    signals['Drawdown'] = signals['Running_Max'] - signals['Cumulative_PnL']
    max_drawdown = signals['Drawdown'].max()
    
    results = {
        'Total Trades': total_trades,
        'Win Rate': win_rate,
        'Total PnL (pips)': total_pnl,
        'Avg Win (pips)': avg_win,
        'Avg Loss (pips)': avg_loss,
        'Profit Factor': profit_factor,
        'Max Drawdown (pips)': max_drawdown,
        'Signals': signals
    }
    
    return results

# Backtest on training set
print("\nBacktesting on Training Set:")
train_results = backtest_strategy(model, X_train, y_train, threshold=0.6)
if train_results:
    print(f"Total Trades: {train_results['Total Trades']}")
    print(f"Win Rate: {train_results['Win Rate']:.2%}")
    print(f"Total PnL: {train_results['Total PnL (pips)']:.1f} pips")
    print(f"Profit Factor: {train_results['Profit Factor']:.2f}")
    print(f"Max Drawdown: {train_results['Max Drawdown (pips)']:.1f} pips")

# Backtest on test set
print("\nBacktesting on Test Set:")
test_results = backtest_strategy(model, X_test, y_test, threshold=0.6)
if test_results:
    print(f"Total Trades: {test_results['Total Trades']}")
    print(f"Win Rate: {test_results['Win Rate']:.2%}")
    print(f"Total PnL: {test_results['Total PnL (pips)']:.1f} pips")
    print(f"Profit Factor: {test_results['Profit Factor']:.2f}")
    print(f"Max Drawdown: {test_results['Max Drawdown (pips)']:.1f} pips")

# Plot equity curve for test set
if test_results:
    plt.figure(figsize=(12, 6))
    test_results['Signals']['Cumulative_PnL'].plot()
    plt.title('Equity Curve - Test Set')
    plt.xlabel('Trade Number')
    plt.ylabel('Cumulative PnL (pips)')
    plt.grid(True)
    plt.show()

# Analyze different probability thresholds
print("\n=== THRESHOLD ANALYSIS ===")
thresholds = [0.55, 0.6, 0.65, 0.7, 0.75]
threshold_results = []

for thresh in thresholds:
    results = backtest_strategy(model, X_test, y_test, threshold=thresh)
    if results:
        threshold_results.append({
            'Threshold': thresh,
            'Trades': results['Total Trades'],
            'Win Rate': results['Win Rate'],
            'Total PnL': results['Total PnL (pips)'],
            'Profit Factor': results['Profit Factor']
        })

threshold_df = pd.DataFrame(threshold_results)
print("\nThreshold Analysis Results:")
print(threshold_df.to_string(index=False))

# Plot threshold analysis
plt.figure(figsize=(12, 8))
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

ax1.plot(threshold_df['Threshold'], threshold_df['Trades'], 'o-')
ax1.set_title('Number of Trades vs Threshold')
ax1.set_xlabel('Probability Threshold')
ax1.set_ylabel('Number of Trades')

ax2.plot(threshold_df['Threshold'], threshold_df['Win Rate'], 'o-')
ax2.set_title('Win Rate vs Threshold')
ax2.set_xlabel('Probability Threshold')
ax2.set_ylabel('Win Rate')

ax3.plot(threshold_df['Threshold'], threshold_df['Total PnL'], 'o-')
ax3.set_title('Total PnL vs Threshold')
ax3.set_xlabel('Probability Threshold')
ax3.set_ylabel('Total PnL (pips)')

ax4.plot(threshold_df['Threshold'], threshold_df['Profit Factor'], 'o-')
ax4.set_title('Profit Factor vs Threshold')
ax4.set_xlabel('Probability Threshold')
ax4.set_ylabel('Profit Factor')

plt.tight_layout()
plt.show()

# Save the model
joblib.dump(model, 'final_forex_model.pkl')
print("\nFinal model saved as 'final_forex_model.pkl'")
