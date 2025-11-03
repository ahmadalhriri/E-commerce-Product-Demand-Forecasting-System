import os
import sys
from datetime import datetime

# تحديد المسارات
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

# ✅ الاستيراد الصحيح
try:
    from src.train import DemandForecastingModel
    from src.predict import DemandPredictor
    from src.data_preprocessing import DataPreprocessor
    from src.feature_engineering import FeatureEngineer
except ImportError:
    from train import DemandForecastingModel
    from predict import DemandPredictor
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer


def run_training_and_prediction():
    print("=" * 60)
    print("🚀 DEMAND FORECASTING PIPELINE STARTED")
    print("=" * 60)

    # --- 1️⃣ تدريب النموذج ---
    print("\n📘 STEP 1: Training the Model...")
    data_path = os.path.join(root_dir, "data_set")

    # 🔹 معالجة البيانات
    preprocessor = DataPreprocessor(data_path=data_path)
    processed_data = preprocessor.preprocess()

    # 🔹 إنشاء الميزات
    feature_engineer = FeatureEngineer(n_lags=4)
    features_df = feature_engineer.engineer_features(processed_data)

    # 🔹 تدريب النموذج
    model_trainer = DemandForecastingModel(model_type="xgboost")
    X_train, X_test, y_train, y_test = model_trainer.prepare_data(features_df)
    model_trainer.train_model(X_train, y_train)
    metrics = model_trainer.evaluate_model(X_test, y_test)

    model_trainer.save_model(os.path.join(root_dir, "models", "demand_forecast_model.pkl"))

    print("\n✅ Training completed successfully!")
    print(f"📊 Model Performance: {metrics}")

    # --- 2️⃣ التنبؤ ---
    print("\n📘 STEP 2: Running Predictions...")
    predictor = DemandPredictor()
    predictor.load_model()
    predictions = predictor.predict_next_week(data_path=data_path)

    print("\n✅ Prediction process completed successfully!")
    print(f"🗓  Total Predictions: {len(predictions)}")
    print(f"📈  Total Predicted Demand: {predictions['predicted_demand'].sum():.0f}")

    # --- 3️⃣ حفظ النتائج ---
    output_dir = os.path.join(root_dir, "output_reports")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"final_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    predictions.to_csv(output_path, index=False)

    print("\n💾 Final predictions saved to:", output_path)
    print("=" * 60)
    print("🏁 PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_training_and_prediction()
