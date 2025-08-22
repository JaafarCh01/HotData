import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime, timedelta
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import optuna
import warnings
warnings.filterwarnings('ignore')

class StrategyOptimizer:
    """
    Advanced Strategy Optimization with Walk-Forward Analysis
    """
    
    def __init__(self, data_path='EURUSD_ForexTrading_4hrs_05.05.2003_to_16.10.2021.csv'):
        self.data_path = data_path
        self.df = None
        self.optimization_results = {}
        
    def load_and_prepare_data(self):
        """Load and prepare data for optimization"""
        print("Loading and preparing data...")
        
        # Load data
        self.df = pd.read_csv(self.data_path)
        self.df['Gmt time'] = pd.to_datetime(self.df['Gmt time'], format='%d.%m.%Y %H:%M:%S.%f')
        self.df = self.df.sort_values('Gmt time').reset_index(drop=True)
        
        # Add basic features
        self.df['returns'] = self.df['close'].pct_change()
        self.df['volatility'] = self.df['returns'].rolling(20).std()
        
        print(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        print(f"Date range: {self.df['Gmt time'].min()} to {self.df['Gmt time'].max()}")
        
        return self.df
    
    def safe_division(self, numerator, denominator, fill_value=0.0):
        """Safe division that handles division by zero and infinity"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.divide(numerator, denominator)
            result = np.where(np.isfinite(result), result, fill_value)
        return result
    
    def clean_feature_values(self, feature_series, method='clip'):
        """Clean feature values by handling infinity and extreme values"""
        # Convert to pandas Series if it's a numpy array
        if isinstance(feature_series, np.ndarray):
            feature_series = pd.Series(feature_series)
        
        if method == 'clip':
            # Clip extreme values to 99th percentile
            lower_bound = feature_series.quantile(0.01)
            upper_bound = feature_series.quantile(0.99)
            cleaned = np.clip(feature_series, lower_bound, upper_bound)
        elif method == 'remove':
            # Remove infinite and extreme values
            cleaned = feature_series.replace([np.inf, -np.inf], np.nan)
            cleaned = cleaned.fillna(method='ffill').fillna(method='bfill')
        else:
            cleaned = feature_series
        
        # Replace any remaining infinite values with 0
        cleaned = cleaned.replace([np.inf, -np.inf], 0.0)
        
        return cleaned
    
    def create_features_for_optimization(self, df):
        """Create comprehensive feature set for optimization with proper data cleaning"""
        features = pd.DataFrame(index=df.index)
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # === TECHNICAL INDICATORS ===
        
        # RSI variations
        for period in [14, 21, 30]:
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            
            # Safe division for RSI calculation
            rs = self.safe_division(gain, loss, fill_value=1.0)
            rsi = 100 - (100 / (1 + rs))
            # Ensure rsi is a pandas Series
            rsi = pd.Series(rsi, index=close.index)
            features[f'rsi_{period}'] = self.clean_feature_values(rsi)
        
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
            
            # Safe division for BB position
            bb_range = features[f'bb_upper_{period}'] - features[f'bb_lower_{period}']
            bb_position = self.safe_division(close - features[f'bb_lower_{period}'], bb_range, fill_value=0.5)
            # Ensure bb_position is a pandas Series
            bb_position = pd.Series(bb_position, index=close.index)
            features[f'bb_position_{period}'] = self.clean_feature_values(bb_position)
        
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
            
            # Safe division for stochastic
            stoch_range = highest_high - lowest_low
            stoch_k = self.safe_division(close - lowest_low, stoch_range, fill_value=50.0) * 100
            # Ensure stoch_k is a pandas Series
            stoch_k = pd.Series(stoch_k, index=close.index)
            features[f'stoch_k_{period}'] = self.clean_feature_values(stoch_k)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()
        
        # ATR and volatility
        features['atr'] = self.calculate_atr(high, low, close, 14)
        volatility_ratio = self.safe_division(features['atr'], close, fill_value=0.001)
        features['volatility_ratio'] = pd.Series(volatility_ratio, index=close.index)
        
        # === PRICE ACTION FEATURES ===
        
        # Candlestick patterns
        features['body_size'] = abs(close - close.shift(1))
        features['upper_shadow'] = high - np.maximum(close, close.shift(1))
        features['lower_shadow'] = np.minimum(close, close.shift(1)) - low
        
        # Safe division for body ratio
        candle_range = high - low
        body_ratio = self.safe_division(features['body_size'], candle_range, fill_value=0.5)
        # Ensure body_ratio is a pandas Series
        body_ratio = pd.Series(body_ratio, index=close.index)
        features['body_ratio'] = self.clean_feature_values(body_ratio)
        
        # Support/Resistance
        features['support'] = low.rolling(20).min()
        features['resistance'] = high.rolling(20).max()
        
        # Safe division for distance calculations
        distance_to_support = self.safe_division(close - features['support'], close, fill_value=0.0)
        distance_to_resistance = self.safe_division(features['resistance'] - close, close, fill_value=0.0)
        features['distance_to_support'] = pd.Series(distance_to_support, index=close.index)
        features['distance_to_resistance'] = pd.Series(distance_to_resistance, index=close.index)
        
        # === TIME-BASED FEATURES ===
        
        features['hour'] = df['Gmt time'].dt.hour
        features['day_of_week'] = df['Gmt time'].dt.dayofweek
        features['month'] = df['Gmt time'].dt.month
        features['quarter'] = df['Gmt time'].dt.quarter
        
        # Session indicators
        features['london_session'] = ((features['hour'] >= 8) & (features['hour'] <= 16)).astype(int)
        features['ny_session'] = ((features['hour'] >= 13) & (features['hour'] <= 21)).astype(int)
        features['asia_session'] = ((features['hour'] >= 22) | (features['hour'] <= 6)).astype(int)
        
        # === MOMENTUM FEATURES ===
        
        for period in [3, 5, 10, 20]:
            features[f'momentum_{period}'] = close.pct_change(period)
            
            # Safe division for ROC
            roc = self.safe_division(close, close.shift(period), fill_value=1.0) - 1
            roc_series = pd.Series(roc * 100, index=close.index)
            features[f'roc_{period}'] = self.clean_feature_values(roc_series)
        
        # === VOLUME FEATURES ===
        
        features['volume_sma'] = volume.rolling(20).mean()
        volume_ratio = self.safe_division(volume, features['volume_sma'], fill_value=1.0)
        features['volume_ratio'] = pd.Series(volume_ratio, index=close.index)
        features['volume_price_trend'] = (close - close.shift(1)) * volume
        
        # === MARKET STRUCTURE ===
        
        features['higher_high'] = (high > high.shift(1)) & (high.shift(1) > high.shift(2))
        features['lower_low'] = (low < low.shift(1)) & (low.shift(1) < low.shift(2))
        
        # Safe division for trend strength
        trend_strength = self.safe_division(abs(close - close.shift(20)), features['atr'], fill_value=0.0)
        trend_strength_series = pd.Series(trend_strength, index=close.index)
        features['trend_strength'] = self.clean_feature_values(trend_strength_series)
        
        # Clean all features
        for col in features.columns:
            if features[col].dtype in ['float64', 'float32']:
                features[col] = self.clean_feature_values(features[col])
        
        return features
    
    def calculate_atr(self, high, low, close, period=14):
        """Calculate Average True Range with proper error handling"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        return self.clean_feature_values(atr, method='clip')
    
    def create_target_variable(self, df, lookforward_periods=3, threshold_pips=50):
        """
        Create target variable for optimization
        Returns 1 for buy signal, 0 for sell signal, -1 for no signal
        """
        close = df['close']
        target = pd.Series(index=df.index, dtype=int)
        
        for i in range(len(df) - lookforward_periods):
            current_price = close.iloc[i]
            future_prices = close.iloc[i+1:i+lookforward_periods+1]
            
            # Calculate potential profit/loss
            max_profit = (future_prices.max() - current_price) * 10000  # in pips
            max_loss = (current_price - future_prices.min()) * 10000   # in pips
            
            # Determine signal based on threshold
            if max_profit >= threshold_pips and max_profit > max_loss:
                target.iloc[i] = 1  # Buy signal
            elif max_loss >= threshold_pips and max_loss > max_profit:
                target.iloc[i] = 0  # Sell signal
            else:
                target.iloc[i] = -1  # No signal
        
        return target
    
    def walk_forward_analysis(self, features, target, train_months=12, test_months=3, step_months=1):
        """
        Perform walk-forward analysis for robust validation
        """
        print("Performing walk-forward analysis...")
        
        # Convert to datetime index
        features = features.copy()
        features['datetime'] = pd.to_datetime(self.df['Gmt time'])
        features = features.set_index('datetime')
        target = target.set_index(features.index)
        
        # Remove NaN values
        features = features.dropna()
        target = target[features.index]
        
        # Filter for valid targets (remove -1)
        valid_mask = target != -1
        features = features[valid_mask]
        target = target[valid_mask]
        
        # Initialize results storage
        results = []
        models = []
        
        # Get date range
        start_date = features.index.min()
        end_date = features.index.max()
        
        current_date = start_date + pd.DateOffset(months=train_months)
        
        fold = 0
        while current_date + pd.DateOffset(months=test_months) <= end_date:
            fold += 1
            
            # Define train/test split
            train_end = current_date
            test_start = current_date
            test_end = current_date + pd.DateOffset(months=test_months)
            
            # Split data
            train_mask = features.index <= train_end
            test_mask = (features.index >= test_start) & (features.index < test_end)
            
            X_train = features[train_mask].drop(['datetime'], axis=1, errors='ignore')
            y_train = target[train_mask]
            X_test = features[test_mask].drop(['datetime'], axis=1, errors='ignore')
            y_test = target[test_mask]
            
            if len(X_train) < 1000 or len(X_test) < 100:  # Skip if insufficient data
                current_date += pd.DateOffset(months=step_months)
                continue
            
            print(f"Fold {fold}: Train: {len(X_train)}, Test: {len(X_test)}")
            
            # Train model
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = (y_pred == y_test).mean()
            auc = roc_auc_score(y_test, y_prob)
            
            # Calculate trading metrics
            trading_metrics = self.calculate_trading_metrics(X_test, y_test, y_prob)
            
            # Store results
            fold_result = {
                'fold': fold,
                'train_start': X_train.index.min(),
                'train_end': X_train.index.max(),
                'test_start': X_test.index.min(),
                'test_end': X_test.index.max(),
                'accuracy': accuracy,
                'auc': auc,
                'trading_metrics': trading_metrics,
                'model': model
            }
            
            results.append(fold_result)
            models.append(model)
            
            # Move to next fold
            current_date += pd.DateOffset(months=step_months)
        
        return results, models
    
    def calculate_trading_metrics(self, X_test, y_test, probabilities, threshold=0.75):
        """Calculate trading-specific metrics"""
        # Generate signals
        signals = np.where(probabilities > threshold, 1, 
                          np.where(probabilities < (1 - threshold), 0, np.nan))
        
        # Filter valid signals
        valid_signals = ~np.isnan(signals)
        if not valid_signals.any():
            return {'win_rate': 0, 'total_trades': 0, 'avg_return': 0}
        
        signals = signals[valid_signals]
        actual_returns = y_test[valid_signals]
        
        # Calculate metrics
        total_trades = len(signals)
        winning_trades = (signals == actual_returns).sum()
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        return {
            'win_rate': win_rate,
            'total_trades': total_trades,
            'avg_return': win_rate * 50 - (1 - win_rate) * 50  # Assuming 50 pip TP/SL
        }
    
    def optimize_hyperparameters(self, features, target):
        """
        Optimize hyperparameters using Optuna
        """
        print("Optimizing hyperparameters...")
        
        def objective(trial):
            # Define hyperparameter search space
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
            }
            
            # Create model
            model = RandomForestClassifier(**params, random_state=42)
            
            # Perform time series cross-validation
            tscv = TimeSeriesSplit(n_splits=5)
            scores = []
            
            for train_idx, val_idx in tscv.split(features):
                X_train, X_val = features.iloc[train_idx], features.iloc[val_idx]
                y_train, y_val = target.iloc[train_idx], target.iloc[val_idx]
                
                # Remove NaN values
                train_mask = ~(X_train.isna().any(axis=1) | y_train.isna())
                val_mask = ~(X_val.isna().any(axis=1) | y_val.isna())
                
                if train_mask.sum() < 100 or val_mask.sum() < 20:
                    continue
                
                X_train_clean = X_train[train_mask]
                y_train_clean = y_train[train_mask]
                X_val_clean = X_val[val_mask]
                y_val_clean = y_val[val_mask]
                
                # Train and evaluate
                model.fit(X_train_clean, y_train_clean)
                y_pred = model.predict(X_val_clean)
                accuracy = (y_pred == y_val_clean).mean()
                scores.append(accuracy)
            
            return np.mean(scores) if scores else 0.0
        
        # Create study
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=50)
        
        print(f"Best parameters: {study.best_params}")
        print(f"Best score: {study.best_value:.4f}")
        
        return study.best_params
    
    def feature_selection_optimization(self, features, target):
        """
        Optimize feature selection with proper data cleaning
        """
        print("Performing feature selection...")
        
        # Train base model to get feature importance
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Remove NaN values and clean data
        mask = ~(features.isna().any(axis=1) | target.isna())
        X_clean = features[mask]
        y_clean = target[mask]
        
        # Additional cleaning for infinite values
        for col in X_clean.columns:
            if X_clean[col].dtype in ['float64', 'float32']:
                X_clean[col] = self.clean_feature_values(X_clean[col])
        
        # Remove any remaining NaN values after cleaning
        mask = ~(X_clean.isna().any(axis=1))
        X_clean = X_clean[mask]
        y_clean = y_clean[mask]
        
        print(f"Clean data shape: {X_clean.shape}")
        print(f"Target distribution: {y_clean.value_counts()}")
        
        # Check for any remaining issues
        if X_clean.isna().any().any():
            print("Warning: Still have NaN values after cleaning")
            X_clean = X_clean.fillna(0)
        
        # Check for infinite values only in numeric columns
        numeric_columns = X_clean.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            numeric_data = X_clean[numeric_columns]
            if np.isinf(numeric_data.values).any():
                print("Warning: Still have infinite values after cleaning")
                X_clean[numeric_columns] = numeric_data.replace([np.inf, -np.inf], 0)
        
        # Train model
        model.fit(X_clean, y_clean)
        
        # Get feature importance
        importance_df = pd.DataFrame({
            'feature': X_clean.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Select top features
        top_features = importance_df.head(50)['feature'].tolist()
        
        print(f"Selected top {len(top_features)} features")
        print("Top 10 features:")
        print(importance_df.head(10))
        
        return top_features
    
    def create_optimized_strategy(self, features, target, best_params, selected_features):
        """
        Create optimized trading strategy
        """
        print("Creating optimized strategy...")
        
        # Use selected features
        X = features[selected_features]
        
        # Remove NaN values and clean data
        mask = ~(X.isna().any(axis=1) | target.isna())
        X_clean = X[mask]
        y_clean = target[mask]
        
        # Additional cleaning
        for col in X_clean.columns:
            if X_clean[col].dtype in ['float64', 'float32']:
                X_clean[col] = self.clean_feature_values(X_clean[col])
        
        # Final cleaning
        mask = ~(X_clean.isna().any(axis=1))
        X_clean = X_clean[mask]
        y_clean = y_clean[mask]
        
        # Replace any remaining infinite values
        numeric_columns = X_clean.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            X_clean[numeric_columns] = X_clean[numeric_columns].replace([np.inf, -np.inf], 0)
        
        print(f"Final clean data shape: {X_clean.shape}")
        
        # Train optimized model
        optimized_model = RandomForestClassifier(**best_params, random_state=42)
        optimized_model.fit(X_clean, y_clean)
        
        # Save optimized model
        joblib.dump(optimized_model, 'optimized_forex_model.pkl')
        
        # Save feature list
        feature_info = {
            'selected_features': selected_features,
            'feature_importance': dict(zip(selected_features, optimized_model.feature_importances_))
        }
        joblib.dump(feature_info, 'optimized_features.pkl')
        
        print("Optimized model saved as 'optimized_forex_model.pkl'")
        
        return optimized_model
    
    def run_complete_optimization(self):
        """
        Run complete optimization pipeline
        """
        print("=== STARTING COMPLETE OPTIMIZATION PIPELINE ===")
        
        # 1. Load and prepare data
        self.load_and_prepare_data()
        
        # 2. Create features
        print("Creating features...")
        features = self.create_features_for_optimization(self.df)
        
        # 3. Create target variable
        print("Creating target variable...")
        target = self.create_target_variable(self.df)
        
        # 4. Feature selection
        selected_features = self.feature_selection_optimization(features, target)
        
        # 5. Hyperparameter optimization
        best_params = self.optimize_hyperparameters(features[selected_features], target)
        
        # 6. Walk-forward analysis
        results, models = self.walk_forward_analysis(features[selected_features], target)
        
        # 7. Create optimized strategy
        optimized_model = self.create_optimized_strategy(features, target, best_params, selected_features)
        
        # 8. Analyze results
        self.analyze_optimization_results(results)
        
        return optimized_model, results
    
    def analyze_optimization_results(self, results):
        """
        Analyze and visualize optimization results
        """
        print("\n=== OPTIMIZATION RESULTS ANALYSIS ===")
        
        # Extract metrics
        accuracies = [r['accuracy'] for r in results]
        aucs = [r['auc'] for r in results]
        win_rates = [r['trading_metrics']['win_rate'] for r in results]
        total_trades = [r['trading_metrics']['total_trades'] for r in results]
        
        print(f"Average Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
        print(f"Average AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f"Average Win Rate: {np.mean(win_rates):.4f} ± {np.std(win_rates):.4f}")
        print(f"Total Trades Across Folds: {sum(total_trades)}")
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy over time
        axes[0, 0].plot(accuracies, marker='o')
        axes[0, 0].set_title('Accuracy Over Time')
        axes[0, 0].set_xlabel('Fold')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].grid(True)
        
        # AUC over time
        axes[0, 1].plot(aucs, marker='o', color='orange')
        axes[0, 1].set_title('AUC Over Time')
        axes[0, 1].set_xlabel('Fold')
        axes[0, 1].set_ylabel('AUC')
        axes[0, 1].grid(True)
        
        # Win rate over time
        axes[1, 0].plot(win_rates, marker='o', color='green')
        axes[1, 0].set_title('Win Rate Over Time')
        axes[1, 0].set_xlabel('Fold')
        axes[1, 0].set_ylabel('Win Rate')
        axes[1, 0].grid(True)
        
        # Total trades per fold
        axes[1, 1].bar(range(len(total_trades)), total_trades, color='blue', alpha=0.7)
        axes[1, 1].set_title('Total Trades Per Fold')
        axes[1, 1].set_xlabel('Fold')
        axes[1, 1].set_ylabel('Number of Trades')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('optimization_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save detailed results
        results_df = pd.DataFrame(results)
        results_df.to_csv('optimization_results.csv', index=False)
        print("Detailed results saved to 'optimization_results.csv'")

# Usage
if __name__ == "__main__":
    optimizer = StrategyOptimizer()
    optimized_model, results = optimizer.run_complete_optimization()
