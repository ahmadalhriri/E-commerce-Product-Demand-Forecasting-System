import pandas as pd
import numpy as np
import joblib
import os
import sys
from typing import Optional
import warnings
warnings.filterwarnings('ignore')

# تحديد مجلد المشروع الرئيسي
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# استيراد الموديولات
try:
    from src.data_preprocessing import DataPreprocessor
    from src.feature_engineering import FeatureEngineer
except ImportError:
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer

class DemandPredictor:
    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(root_dir, "models", "demand_forecast_model.pkl")
        self.model_path = os.path.abspath(model_path)
        self.model_data = None
        self.model = None
        self.feature_columns = None
        self.feature_engineer = FeatureEngineer(n_lags=4)
        
    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}. Please train the model first.")
        self.model_data = joblib.load(self.model_path)
        self.model = self.model_data['model']
        self.feature_columns = self.model_data['feature_columns']
        self.model_type = self.model_data.get('model_type', 'xgboost')
        print(f"✓ Model loaded from {self.model_path}")
        print(f"✓ Model type: {self.model_type}")
        print(f"✓ Features: {len(self.feature_columns)}")
    
    def prepare_features(self, data_path: str = None) -> pd.DataFrame:
        print("Preparing features for prediction...")
        if data_path is None:
            data_path = os.path.join(parent_dir, "data_set")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data folder not found at {data_path}")
        preprocessor = DataPreprocessor(data_path=data_path)
        processed_data = preprocessor.preprocess()
        features_df = self.feature_engineer.engineer_features(processed_data)
        return features_df
    
    def predict(self, features_df: pd.DataFrame, target_week: Optional[str] = None, target_product: Optional[str] = None) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        if target_product is not None:
            features_df = features_df[features_df['product_id'] == target_product].copy()
        if target_week is not None:
            features_df = features_df[features_df['year_week'] == target_week].copy()
        if len(features_df) == 0:
            raise ValueError("No data found for the specified filters.")
        missing_features = set(self.feature_columns) - set(features_df.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
        X = features_df[self.feature_columns].copy()
        predictions = self.model.predict(X)
        results = features_df[['product_id', 'year_week', 'category']].copy()
        # تعديل: التنبؤ كأعداد صحيحة وغير سالبة
        results['predicted_demand'] = np.clip(np.round(predictions), a_min=0, a_max=None).astype(int)
        return results
    
    def predict_next_week(self, data_path: str = None) -> pd.DataFrame:
        print("Predicting demand for next week...")
        features_df = self.prepare_features(data_path)
        latest_week = features_df['year_week'].max()
        print(f"Note: Predicting for latest available week: {latest_week}")
        predictions = self.predict(features_df, target_week=latest_week)
        return predictions
    
    def save_predictions(self, predictions: pd.DataFrame, output_path: str = None):
        if output_path is None:
            output_path = os.path.join(parent_dir, "outpot_of_predict", "predictions.csv")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        predictions.to_csv(output_path, index=False)
        print(f"✓ Predictions saved to {output_path}")

def main():
    print("=" * 50)
    print("DEMAND FORECASTING - PREDICTIONS")
    print("=" * 50)
    predictor = DemandPredictor()
    print("Checking model file exists:", os.path.exists(predictor.model_path))
    predictor.load_model()
    predictions = predictor.predict_next_week()
    print("\n" + "=" * 50)
    print("PREDICTION SUMMARY")
    print("=" * 50)
    print(f"Total predictions: {len(predictions)}")
    print(f"Average predicted demand: {predictions['predicted_demand'].mean():.2f}")
    print(f"Total predicted demand: {predictions['predicted_demand'].sum():.0f}")
    print("\nTop 10 products by predicted demand:")
    print("-" * 50)
    top_products = predictions.nlargest(10, 'predicted_demand')
    for idx, row in top_products.iterrows():
        print(f"{row['product_id']:20s} {row['category']:30s} {row['predicted_demand']:8d}")
    predictor.save_predictions(predictions)
    print("\n" + "=" * 50)
    print("PREDICTION COMPLETED!")
    print("=" * 50)
    return predictions

if __name__ == "__main__":
    predictions = main()
