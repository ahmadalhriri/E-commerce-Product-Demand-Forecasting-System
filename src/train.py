import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

try:
    from src.data_preprocessing import DataPreprocessor
    from src.feature_engineering import FeatureEngineer
except ImportError:
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer

class DemandForecastingModel:
    def __init__(self, model_type: str = 'xgboost'):
        self.model_type = model_type
        self.model = None
        self.feature_columns = None
        self.feature_engineer = FeatureEngineer(n_lags=4)
        
    def prepare_data(self, features_df: pd.DataFrame, test_size: float = 0.2) -> tuple:
        features_df = features_df.sort_values(['year', 'week', 'product_id'])
        exclude_cols = [
            'product_id', 'year_week', 'year', 'week', 'demand',
            'product_category_name', 'category', 'month'
        ]
        self.feature_columns = [col for col in features_df.columns if col not in exclude_cols]
        X = features_df[self.feature_columns].copy()
        y = features_df['demand'].copy()
        split_idx = int(len(features_df) * (1 - test_size))
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        print(f"Features: {len(self.feature_columns)}")
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series):
        print(f"\nTraining {self.model_type} model...")
        if self.model_type == 'xgboost':
            self.model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
        elif self.model_type == 'lightgbm':
            self.model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        self.model.fit(X_train, y_train)
        print(f"✓ Model trained successfully")
    
    def evaluate_model(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100
        metrics = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}
        print("\nMODEL EVALUATION RESULTS")
        print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}, MAPE: {mape:.2f}%")
        return metrics
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not trained yet. Call train_model() first.")
        importances = self.model.feature_importances_ if hasattr(self.model, 'feature_importances_') else self.model.coef_
        importance_df = pd.DataFrame({'feature': self.feature_columns, 'importance': importances})
        return importance_df.sort_values('importance', ascending=False).head(top_n)
    
    def save_model(self, model_path: str = "models/demand_forecast_model.pkl"):
        if self.model is None:
            raise ValueError("Model not trained yet. Call train_model() first.")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        model_data = {
            'model': self.model,
            'feature_columns': self.feature_columns,
            'model_type': self.model_type,
            'timestamp': datetime.now().isoformat()
        }
        joblib.dump(model_data, model_path)
        print(f"✓ Model saved to {model_path}")

def main():
    print("DEMAND FORECASTING MODEL TRAINING")
    data_path = r"C:\Users\VISION\Desktop\test\data_set"
    preprocessor = DataPreprocessor(data_path=data_path)
    processed_data = preprocessor.preprocess()
    
    feature_engineer = FeatureEngineer(n_lags=4)
    features_df = feature_engineer.engineer_features(processed_data)
    
    model_trainer = DemandForecastingModel(model_type='xgboost')
    X_train, X_test, y_train, y_test = model_trainer.prepare_data(features_df, test_size=0.2)
    model_trainer.train_model(X_train, y_train)
    
    metrics = model_trainer.evaluate_model(X_test, y_test)
    
    importance_df = model_trainer.get_feature_importance(top_n=15)
    for idx, row in importance_df.iterrows():
        print(f"{row['feature']:40s} {row['importance']:.4f}")
    
    model_trainer.save_model("models/demand_forecast_model.pkl")
    importance_df.to_csv("models/feature_importance.csv", index=False)
    
    print("TRAINING COMPLETED SUCCESSFULLY!")
    return model_trainer, metrics

if __name__ == "__main__":
    model_trainer, metrics = main()
