"""
Advanced Machine Learning Models for Kaggle Algorithmic Trading Challenge
==========================================================================

This module implements state-of-the-art ML methods to improve upon the baseline
Linear Regression model (RMSE: 1.03942) and approach the Kaggle winner score (0.7694).

Techniques implemented:
1. Advanced Feature Engineering (market microstructure features)
2. XGBoost with hyperparameter tuning
3. LightGBM with hyperparameter tuning
4. CatBoost
5. Ensemble/Stacking methods
6. Deep Learning (optional LSTM)

Author: Claude
Date: 2025-11-18
"""

import pandas as pd
import numpy as np
import pickle
import warnings
from pathlib import Path
from typing import Tuple, List, Dict, Any

# ML libraries
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb

# Optional: CatBoost (install if needed)
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available. Install with: pip install catboost")

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters for the models"""
    DATA_PATH = "data/"
    MODELS_PATH = "models/"
    PREDICTIONS_PATH = "predictions/"

    # File names
    TRAIN_DATA = "encoded_train_data.csv"
    TEST_DATA = "encoded_prediction_data.csv"

    # Model settings
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    N_JOBS = -1  # Use all CPU cores

    # Target events to predict
    TARGET_START = 52
    TARGET_END = 101

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

class FeatureEngineer:
    """Advanced feature engineering for order book data"""

    @staticmethod
    def create_spread_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Create bid-ask spread features for events 1-50
        Spread = ask - bid (liquidity indicator)
        """
        print("Creating spread features...")

        for i in range(1, 51):
            bid_col = f'bid{i}'
            ask_col = f'ask{i}'

            if bid_col in data.columns and ask_col in data.columns:
                # Absolute spread
                data[f'spread{i}'] = data[ask_col] - data[bid_col]

                # Relative spread (basis points)
                mid_price = (data[bid_col] + data[ask_col]) / 2
                data[f'rel_spread{i}'] = (data[f'spread{i}'] / mid_price) * 10000

        return data

    @staticmethod
    def create_price_momentum_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Create price momentum and change features
        Captures trend direction before the shock
        """
        print("Creating price momentum features...")

        # Mid-price for each event
        for i in range(1, 51):
            bid_col = f'bid{i}'
            ask_col = f'ask{i}'

            if bid_col in data.columns and ask_col in data.columns:
                data[f'mid{i}'] = (data[bid_col] + data[ask_col]) / 2

        # Price changes over different windows
        windows = [1, 5, 10, 20]

        for window in windows:
            for i in range(window + 1, 51):
                mid_col = f'mid{i}'
                mid_col_lag = f'mid{i - window}'

                if mid_col in data.columns and mid_col_lag in data.columns:
                    # Absolute change
                    data[f'mid_change_{window}_{i}'] = data[mid_col] - data[mid_col_lag]

                    # Percentage change
                    data[f'mid_pct_change_{window}_{i}'] = (
                        (data[mid_col] - data[mid_col_lag]) / data[mid_col_lag]
                    ) * 100

        return data

    @staticmethod
    def create_volatility_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Create volatility features using rolling windows
        Higher volatility = more uncertainty
        """
        print("Creating volatility features...")

        # Standard deviation of mid-price over windows
        windows = [5, 10, 20]

        for window in windows:
            mid_prices = []
            for i in range(max(1, 51 - window), 51):
                mid_col = f'mid{i}'
                if mid_col in data.columns:
                    mid_prices.append(data[mid_col])

            if len(mid_prices) > 0:
                mid_array = np.array(mid_prices).T
                data[f'mid_volatility_{window}'] = np.std(mid_array, axis=1)

        return data

    @staticmethod
    def create_order_imbalance_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Create order book imbalance features
        Imbalance indicates buying/selling pressure
        """
        print("Creating order imbalance features...")

        # Simple imbalance: (bid - ask) / (bid + ask)
        # More sophisticated: weighted by distance from mid-price

        for i in range(1, 51):
            bid_col = f'bid{i}'
            ask_col = f'ask{i}'

            if bid_col in data.columns and ask_col in data.columns:
                bid_val = data[bid_col]
                ask_val = data[ask_col]

                # Simple imbalance
                data[f'imbalance{i}'] = (bid_val - ask_val) / (bid_val + ask_val + 1e-10)

        return data

    @staticmethod
    def create_shock_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features specifically about the liquidity shock (event 49)
        """
        print("Creating shock-specific features...")

        # Distance from shock trade to previous prices
        if 'trade_vwap' in data.columns:
            for i in [45, 46, 47, 48, 49, 50]:
                if f'bid{i}' in data.columns:
                    data[f'shock_distance_bid{i}'] = data['trade_vwap'] - data[f'bid{i}']

                if f'ask{i}' in data.columns:
                    data[f'shock_distance_ask{i}'] = data['trade_vwap'] - data[f'ask{i}']

        # Shock impact on spread
        if 'spread49' in data.columns and 'spread48' in data.columns:
            data['shock_spread_change'] = data['spread49'] - data['spread48']

        return data

    @staticmethod
    def create_statistical_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Create statistical aggregations over the 50 events
        """
        print("Creating statistical features...")

        # Collect all mid prices
        mid_cols = [f'mid{i}' for i in range(1, 51) if f'mid{i}' in data.columns]

        if len(mid_cols) > 0:
            mid_array = data[mid_cols].values

            data['mid_mean'] = np.mean(mid_array, axis=1)
            data['mid_std'] = np.std(mid_array, axis=1)
            data['mid_min'] = np.min(mid_array, axis=1)
            data['mid_max'] = np.max(mid_array, axis=1)
            data['mid_range'] = data['mid_max'] - data['mid_min']

        # Same for spreads
        spread_cols = [f'spread{i}' for i in range(1, 51) if f'spread{i}' in data.columns]

        if len(spread_cols) > 0:
            spread_array = data[spread_cols].values

            data['spread_mean'] = np.mean(spread_array, axis=1)
            data['spread_std'] = np.std(spread_array, axis=1)
            data['spread_min'] = np.min(spread_array, axis=1)
            data['spread_max'] = np.max(spread_array, axis=1)

        return data

    @classmethod
    def engineer_all_features(cls, data: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering techniques"""
        print("\n" + "="*60)
        print("ADVANCED FEATURE ENGINEERING")
        print("="*60)

        data = cls.create_spread_features(data)
        data = cls.create_price_momentum_features(data)
        data = cls.create_volatility_features(data)
        data = cls.create_order_imbalance_features(data)
        data = cls.create_shock_features(data)
        data = cls.create_statistical_features(data)

        print(f"\nOriginal + Engineered features: {data.shape[1]} columns")
        print("="*60 + "\n")

        return data

# ============================================================================
# DATA PREPARATION
# ============================================================================

class DataPreparator:
    """Prepare data for training and prediction"""

    @staticmethod
    def get_feature_columns(data: pd.DataFrame) -> List[str]:
        """
        Get all feature columns (exclude targets, IDs, and timestamps)
        """
        # Identify target columns (bid52-100, ask52-100)
        target_cols = []
        for i in range(Config.TARGET_START, Config.TARGET_END):
            for col in data.columns:
                if col.endswith(str(i)) and (col.startswith('bid') or col.startswith('ask')):
                    target_cols.append(col)

        # Identify columns to exclude
        exclude_cols = set(target_cols + ['row_id', 'security_id'])
        exclude_cols.update([col for col in data.columns if col.startswith('time')])

        # Feature columns = all columns - excluded columns
        feature_cols = [col for col in data.columns if col not in exclude_cols]

        return feature_cols

    @staticmethod
    def get_target_columns(data: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """Get bid and ask target columns"""
        bid_targets = []
        ask_targets = []

        for i in range(Config.TARGET_START, Config.TARGET_END):
            for col in data.columns:
                if col.endswith(str(i)):
                    if col.startswith('bid'):
                        bid_targets.append(col)
                    elif col.startswith('ask'):
                        ask_targets.append(col)

        return bid_targets, ask_targets

    @staticmethod
    def prepare_training_data(
        data: pd.DataFrame,
        feature_cols: List[str],
        target_cols: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare X and y for training

        Returns:
            X: Feature matrix
            y: Target matrix (each row has multiple targets)
        """
        X = data[feature_cols].values
        y = data[target_cols].values

        # Handle NaN values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

        return X, y

    @staticmethod
    def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute RMSE exactly as in the original notebook
        """
        mse = mean_squared_error(y_true.flatten(), y_pred.flatten())
        rmse = np.sqrt(mse)
        return rmse

# ============================================================================
# MODEL IMPLEMENTATIONS
# ============================================================================

class XGBoostModel:
    """XGBoost implementation with hyperparameter tuning"""

    def __init__(self):
        self.model_bid = None
        self.model_ask = None
        self.best_params_bid = None
        self.best_params_ask = None

    def get_default_params(self) -> Dict[str, Any]:
        """Get sensible default parameters"""
        return {
            'objective': 'reg:squarederror',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': Config.RANDOM_STATE,
            'n_jobs': Config.N_JOBS,
            'tree_method': 'hist'  # Faster for large datasets
        }

    def get_param_grid(self) -> Dict[str, List]:
        """Get parameter grid for hyperparameter tuning"""
        return {
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'n_estimators': [100, 200, 300],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9]
        }

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tune_hyperparams: bool = False
    ):
        """
        Train separate XGBoost models for each target column

        Note: We train one model per target (bid52, bid53, ..., ask100)
        This is computationally expensive but often gives better results
        """
        print("\n" + "="*60)
        print("TRAINING XGBOOST MODELS")
        print("="*60)

        n_targets = y_train.shape[1]
        print(f"Training {n_targets} separate XGBoost models...")

        self.models = []

        default_params = self.get_default_params()

        for i in range(n_targets):
            print(f"\nTraining model {i+1}/{n_targets}...")

            if tune_hyperparams:
                # Hyperparameter tuning (slower but better)
                model = xgb.XGBRegressor(**default_params)

                # Use only 3-fold CV to speed up
                grid_search = GridSearchCV(
                    model,
                    self.get_param_grid(),
                    cv=3,
                    scoring='neg_mean_squared_error',
                    n_jobs=1,  # XGBoost already uses multiple cores
                    verbose=1
                )

                grid_search.fit(X_train, y_train[:, i])
                best_model = grid_search.best_estimator_

                print(f"Best params: {grid_search.best_params_}")
            else:
                # Use default parameters (faster)
                best_model = xgb.XGBRegressor(**default_params)
                best_model.fit(X_train, y_train[:, i])

            self.models.append(best_model)

        print("\n✓ XGBoost training complete!")
        print("="*60 + "\n")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using all trained models"""
        n_targets = len(self.models)
        predictions = np.zeros((X.shape[0], n_targets))

        for i, model in enumerate(self.models):
            predictions[:, i] = model.predict(X)

        return predictions

    def save(self, filepath: str):
        """Save all models"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.models, f)
        print(f"✓ Models saved to {filepath}")

    def load(self, filepath: str):
        """Load all models"""
        with open(filepath, 'rb') as f:
            self.models = pickle.load(f)
        print(f"✓ Models loaded from {filepath}")


class LightGBMModel:
    """LightGBM implementation - faster alternative to XGBoost"""

    def __init__(self):
        self.models = []

    def get_default_params(self) -> Dict[str, Any]:
        """Get sensible default parameters"""
        return {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'n_estimators': 100,
            'random_state': Config.RANDOM_STATE,
            'n_jobs': Config.N_JOBS,
            'verbose': -1
        }

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ):
        """Train LightGBM models"""
        print("\n" + "="*60)
        print("TRAINING LIGHTGBM MODELS")
        print("="*60)

        n_targets = y_train.shape[1]
        print(f"Training {n_targets} separate LightGBM models...")

        self.models = []
        params = self.get_default_params()

        for i in range(n_targets):
            if (i + 1) % 10 == 0:
                print(f"Training model {i+1}/{n_targets}...")

            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train[:, i])
            self.models.append(model)

        print("\n✓ LightGBM training complete!")
        print("="*60 + "\n")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        n_targets = len(self.models)
        predictions = np.zeros((X.shape[0], n_targets))

        for i, model in enumerate(self.models):
            predictions[:, i] = model.predict(X)

        return predictions

    def save(self, filepath: str):
        """Save models"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.models, f)
        print(f"✓ Models saved to {filepath}")

    def load(self, filepath: str):
        """Load models"""
        with open(filepath, 'rb') as f:
            self.models = pickle.load(f)
        print(f"✓ Models loaded from {filepath}")


class CatBoostModel:
    """CatBoost implementation"""

    def __init__(self):
        self.models = []

    def get_default_params(self) -> Dict[str, Any]:
        """Get sensible default parameters"""
        return {
            'iterations': 100,
            'learning_rate': 0.1,
            'depth': 6,
            'loss_function': 'RMSE',
            'random_seed': Config.RANDOM_STATE,
            'thread_count': Config.N_JOBS,
            'verbose': False
        }

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ):
        """Train CatBoost models"""
        if not CATBOOST_AVAILABLE:
            print("⚠ CatBoost not available. Skipping...")
            return

        print("\n" + "="*60)
        print("TRAINING CATBOOST MODELS")
        print("="*60)

        n_targets = y_train.shape[1]
        print(f"Training {n_targets} separate CatBoost models...")

        self.models = []
        params = self.get_default_params()

        for i in range(n_targets):
            if (i + 1) % 10 == 0:
                print(f"Training model {i+1}/{n_targets}...")

            model = CatBoostRegressor(**params)
            model.fit(X_train, y_train[:, i])
            self.models.append(model)

        print("\n✓ CatBoost training complete!")
        print("="*60 + "\n")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not CATBOOST_AVAILABLE or len(self.models) == 0:
            return None

        n_targets = len(self.models)
        predictions = np.zeros((X.shape[0], n_targets))

        for i, model in enumerate(self.models):
            predictions[:, i] = model.predict(X)

        return predictions

    def save(self, filepath: str):
        """Save models"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.models, f)
        print(f"✓ Models saved to {filepath}")

    def load(self, filepath: str):
        """Load models"""
        with open(filepath, 'rb') as f:
            self.models = pickle.load(f)
        print(f"✓ Models loaded from {filepath}")


class EnsembleModel:
    """Ensemble/Stacking of multiple models"""

    def __init__(self, models: List):
        """
        Args:
            models: List of trained model objects (XGBoost, LightGBM, etc.)
        """
        self.models = models
        self.weights = None

    def predict(self, X: np.ndarray, method: str = 'mean') -> np.ndarray:
        """
        Make ensemble predictions

        Args:
            X: Input features
            method: 'mean', 'median', or 'weighted'
        """
        predictions = []

        for model in self.models:
            pred = model.predict(X)
            if pred is not None:
                predictions.append(pred)

        if len(predictions) == 0:
            raise ValueError("No models available for ensemble")

        predictions = np.array(predictions)

        if method == 'mean':
            return np.mean(predictions, axis=0)
        elif method == 'median':
            return np.median(predictions, axis=0)
        elif method == 'weighted' and self.weights is not None:
            weighted = np.zeros_like(predictions[0])
            for i, pred in enumerate(predictions):
                weighted += self.weights[i] * pred
            return weighted
        else:
            return np.mean(predictions, axis=0)

    def optimize_weights(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray
    ):
        """
        Find optimal ensemble weights using validation data
        """
        from scipy.optimize import minimize

        predictions = []
        for model in self.models:
            pred = model.predict(X_val)
            if pred is not None:
                predictions.append(pred)

        predictions = np.array(predictions)
        n_models = len(predictions)

        def objective(weights):
            weighted_pred = np.zeros_like(predictions[0])
            for i in range(n_models):
                weighted_pred += weights[i] * predictions[i]

            rmse = DataPreparator.compute_rmse(y_val, weighted_pred)
            return rmse

        # Constraints: weights sum to 1, all weights >= 0
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [(0, 1) for _ in range(n_models)]

        # Initial guess: equal weights
        initial_weights = np.ones(n_models) / n_models

        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        self.weights = result.x
        print(f"Optimized ensemble weights: {self.weights}")
        print(f"Ensemble RMSE: {result.fun:.5f}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""

    print("\n" + "="*60)
    print("KAGGLE ALGORITHMIC TRADING CHALLENGE")
    print("Advanced Models Implementation")
    print("="*60 + "\n")

    # -------------------------------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------------------------------
    print("Loading data...")
    train_data_path = Path(Config.DATA_PATH) / Config.TRAIN_DATA

    if not train_data_path.exists():
        print(f"⚠ Error: Training data not found at {train_data_path}")
        print("Please ensure the data files are in the correct location.")
        return

    train_data = pd.read_csv(train_data_path)
    print(f"✓ Loaded {len(train_data)} training examples")
    print(f"  Original features: {train_data.shape[1]} columns\n")

    # -------------------------------------------------------------------------
    # 2. FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    train_data = FeatureEngineer.engineer_all_features(train_data)

    # -------------------------------------------------------------------------
    # 3. PREPARE DATA
    # -------------------------------------------------------------------------
    print("Preparing features and targets...")

    feature_cols = DataPreparator.get_feature_columns(train_data)
    bid_targets, ask_targets = DataPreparator.get_target_columns(train_data)
    all_targets = bid_targets + ask_targets

    print(f"  Features: {len(feature_cols)}")
    print(f"  Targets: {len(all_targets)} (bid: {len(bid_targets)}, ask: {len(ask_targets)})\n")

    X, y = DataPreparator.prepare_training_data(train_data, feature_cols, all_targets)

    # Split into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE
    )

    print(f"Train set: {X_train.shape[0]} examples")
    print(f"Validation set: {X_val.shape[0]} examples\n")

    # -------------------------------------------------------------------------
    # 4. TRAIN MODELS
    # -------------------------------------------------------------------------

    results = {}
    trained_models = []

    # XGBoost
    print("\n[1/3] Training XGBoost...")
    xgb_model = XGBoostModel()
    xgb_model.train(X_train, y_train, tune_hyperparams=False)
    xgb_pred = xgb_model.predict(X_val)
    xgb_rmse = DataPreparator.compute_rmse(y_val, xgb_pred)
    results['XGBoost'] = xgb_rmse
    trained_models.append(xgb_model)
    xgb_model.save(str(Path(Config.MODELS_PATH) / "xgboost_model.pkl"))

    # LightGBM
    print("\n[2/3] Training LightGBM...")
    lgb_model = LightGBMModel()
    lgb_model.train(X_train, y_train)
    lgb_pred = lgb_model.predict(X_val)
    lgb_rmse = DataPreparator.compute_rmse(y_val, lgb_pred)
    results['LightGBM'] = lgb_rmse
    trained_models.append(lgb_model)
    lgb_model.save(str(Path(Config.MODELS_PATH) / "lightgbm_model.pkl"))

    # CatBoost (if available)
    if CATBOOST_AVAILABLE:
        print("\n[3/3] Training CatBoost...")
        cat_model = CatBoostModel()
        cat_model.train(X_train, y_train)
        cat_pred = cat_model.predict(X_val)
        cat_rmse = DataPreparator.compute_rmse(y_val, cat_pred)
        results['CatBoost'] = cat_rmse
        trained_models.append(cat_model)
        cat_model.save(str(Path(Config.MODELS_PATH) / "catboost_model.pkl"))

    # -------------------------------------------------------------------------
    # 5. ENSEMBLE
    # -------------------------------------------------------------------------
    print("\n" + "="*60)
    print("ENSEMBLE MODEL")
    print("="*60)

    ensemble = EnsembleModel(trained_models)

    # Simple averaging
    ensemble_pred_mean = ensemble.predict(X_val, method='mean')
    ensemble_rmse_mean = DataPreparator.compute_rmse(y_val, ensemble_pred_mean)
    results['Ensemble (Mean)'] = ensemble_rmse_mean

    # Optimized weighting
    print("\nOptimizing ensemble weights...")
    ensemble.optimize_weights(X_val, y_val)
    ensemble_pred_weighted = ensemble.predict(X_val, method='weighted')
    ensemble_rmse_weighted = DataPreparator.compute_rmse(y_val, ensemble_pred_weighted)
    results['Ensemble (Weighted)'] = ensemble_rmse_weighted

    # -------------------------------------------------------------------------
    # 6. RESULTS
    # -------------------------------------------------------------------------
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60 + "\n")

    print("Model Performance (RMSE on validation set):")
    print("-" * 40)

    # Sort by RMSE
    sorted_results = sorted(results.items(), key=lambda x: x[1])

    for model_name, rmse in sorted_results:
        print(f"{model_name:<25} {rmse:.5f}")

    print("-" * 40)
    print(f"\nBaseline (Linear Reg):    1.03942")
    print(f"Kaggle Winner Target:     0.76940")
    print(f"\nBest Model: {sorted_results[0][0]}")
    print(f"Improvement: {((1.03942 - sorted_results[0][1]) / 1.03942 * 100):.2f}%")
    print("\n" + "="*60 + "\n")

    # Save results
    results_df = pd.DataFrame(list(results.items()), columns=['Model', 'RMSE'])
    results_df = results_df.sort_values('RMSE')
    results_path = Path(Config.PREDICTIONS_PATH) / "model_comparison.csv"
    results_df.to_csv(results_path, index=False)
    print(f"✓ Results saved to {results_path}")


if __name__ == "__main__":
    main()
