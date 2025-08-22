import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load the dataset
df = pd.read_csv('dataset01_eurusd4h.csv')

# Feature Engineering
print("Creating new features...")

# 1. Create momentum change features
df['rsi_change'] = df['rsi1'] - df['rsi6']
df['macd_change'] = df['macd1'] - df['macd6']
df['close_change'] = df['close1'] - df['close6']

# 2. Create volatility features
df['price_volatility'] = df[['close1', 'close2', 'close3', 'close4', 'close5', 'close6']].std(axis=1)
df['rsi_volatility'] = df[['rsi1', 'rsi2', 'rsi3', 'rsi4', 'rsi5', 'rsi6']].std(axis=1)

# 3. Create EMA crossover signals
df['ema20_50_cross'] = (df['ema20Slope1'] > 0) & (df['ema50Slope1'] < 0)
df['ema50_200_cross'] = (df['ema50Slope1'] > 0) & (df['ema200Slope1'] < 0)

# 4. Create overbought/oversold signals
df['rsi_overbought'] = df['rsi1'] > 70
df['rsi_oversold'] = df['rsi1'] < 30

# 5. Create time-based features
df['is_london_session'] = df['hour'].between(8, 16)
df['is_ny_session'] = df['hour'].between(13, 21)
df['is_asia_session'] = df['hour'].between(22, 24) | (df['hour'] <= 6)

# Convert boolean features to int
bool_cols = ['ema20_50_cross', 'ema50_200_cross', 'rsi_overbought', 'rsi_oversold', 
             'is_london_session', 'is_ny_session', 'is_asia_session']
df[bool_cols] = df[bool_cols].astype(int)

# Separate features and target
X = df.drop('tipo', axis=1)
y = df['tipo']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Hyperparameter tuning
print("\nPerforming hyperparameter tuning...")
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

# Best model
best_rf = grid_search.best_estimator_
print(f"Best parameters: {grid_search.best_params_}")

# Evaluate best model
y_pred = best_rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nImproved Model Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance for improved model
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

# Plot top 20 features
plt.figure(figsize=(12, 10))
top_features = feature_importance.head(20)
sns.barplot(x='Importance', y='Feature', data=top_features)
plt.title('Top 20 Important Features (Improved Model)')
plt.tight_layout()
plt.show()

# Save the improved model
joblib.dump(best_rf, 'improved_forex_model.pkl')
print("\nImproved model saved as 'improved_forex_model.pkl'")

# Save feature importance
feature_importance.to_csv('improved_feature_importance.csv', index=False)

# Create a simple trading strategy based on model predictions
def generate_signals(model, data, threshold=0.6):
    """Generate trading signals based on model predictions"""
    probabilities = model.predict_proba(data)[:, 1]  # Probability of buy signal
    signals = pd.DataFrame({
        'Actual': data.index.map(lambda x: y.iloc[x] if x < len(y) else None),
        'Buy_Probability': probabilities,
        'Signal': np.where(probabilities > threshold, 1, 
                          np.where(probabilities < (1-threshold), 0, np.nan))
    })
    return signals

# Generate signals for test set
test_signals = generate_signals(best_rf, X_test)
print("\nSample Trading Signals:")
print(test_signals.head(10))

# Analyze signal quality
signal_accuracy = test_signals.dropna().copy()
signal_accuracy['Correct'] = signal_accuracy['Actual'] == signal_accuracy['Signal']
print(f"\nSignal Accuracy (when signal is generated): {signal_accuracy['Correct'].mean():.2%}")
print(f"Number of signals generated: {len(signal_accuracy)}")
print(f"Buy signals: {len(signal_accuracy[signal_accuracy['Signal']==1])}")
print(f"Sell signals: {len(signal_accuracy[signal_accuracy['Signal']==0])}")