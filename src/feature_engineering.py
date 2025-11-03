import pandas as pd
import numpy as np
from typing import List, Optional
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    def __init__(self, n_lags: int = 4):
        self.n_lags = n_lags
        self.feature_names = []

    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['year'] = df['year_week'].str.split('_W').str[0].astype(int)
        df['week'] = df['year_week'].str.split('_W').str[1].astype(int)
        df['week_sin'] = np.sin(2 * np.pi * df['week'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week'] / 52)
        df['month'] = ((df['week'] - 1) // 4) + 1
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['quarter'] = ((df['month'] - 1) // 3) + 1
        self.feature_names.extend(['week_sin', 'week_cos', 'month_sin', 'month_cos', 'quarter'])
        return df

    def create_lag_features(self, df: pd.DataFrame, target_col: str = 'demand') -> pd.DataFrame:
        df = df.copy()
        df = df.sort_values(['product_id', 'year', 'week'])
        for lag in range(1, self.n_lags + 1):
            df[f'{target_col}_lag_{lag}'] = df.groupby('product_id')[target_col].shift(lag)
            self.feature_names.append(f'{target_col}_lag_{lag}')
        for window in [2, 4, 8]:
            df[f'{target_col}_rolling_mean_{window}'] = df.groupby('product_id')[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df[f'{target_col}_rolling_std_{window}'] = df.groupby('product_id')[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
            self.feature_names.extend([
                f'{target_col}_rolling_mean_{window}',
                f'{target_col}_rolling_std_{window}'
            ])
        return df

    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        product_stats = df.groupby('product_id').agg({
            'demand': ['mean', 'std', 'min', 'max', 'median'],
            'price': 'mean',
            'review_score': 'mean'
        }).reset_index()
        product_stats.columns = ['product_id'] + [
            f"{col[0]}_{col[1]}" if col[1] else col[0] for col in product_stats.columns[1:]
        ]
        df = df.merge(product_stats, on='product_id', how='left')
        stat_features = ['demand_mean', 'demand_std', 'demand_min', 'demand_max', 'demand_median',
                         'price_mean', 'review_score_mean']
        self.feature_names.extend(stat_features)
        return df

    def create_category_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'category' not in df.columns:
            return df
        category_stats = df.groupby('category').agg({'demand': 'mean', 'price': 'mean'}).reset_index()
        category_stats.columns = ['category', 'category_avg_demand', 'category_avg_price']
        df = df.merge(category_stats, on='category', how='left')
        self.feature_names.extend(['category_avg_demand', 'category_avg_price'])
        return df

    def create_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.sort_values(['product_id', 'year', 'week'])
        df['demand_trend'] = df.groupby('product_id')['demand'].diff(1)
        df['demand_trend_pct'] = df.groupby('product_id')['demand'].pct_change(1)
        df['demand_trend'].fillna(0, inplace=True)
        df['demand_trend_pct'].fillna(0, inplace=True)
        self.feature_names.extend(['demand_trend', 'demand_trend_pct'])
        return df

    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'category' in df.columns:
            top_categories = df['category'].value_counts().head(20).index.tolist()
            df['category'] = df['category'].apply(lambda x: x if x in top_categories else 'other')
            category_dummies = pd.get_dummies(df['category'], prefix='category')
            df = pd.concat([df, category_dummies], axis=1)
            self.feature_names.extend(category_dummies.columns.tolist())
        return df

    def engineer_features(self, df: pd.DataFrame, target_col: str = 'demand') -> pd.DataFrame:
        print("Starting feature engineering...")
        print("-" * 50)
        self.feature_names = []
        df = self.create_time_features(df)
        df = self.create_statistical_features(df)
        df = self.create_category_features(df)
        df = self.create_lag_features(df, target_col)
        df = self.create_trend_features(df)
        df = self.encode_categorical_features(df)
        initial_rows = len(df)
        df = df.dropna(subset=[col for col in df.columns if 'lag' in col])
        removed_rows = initial_rows - len(df)
        print(f"✓ Features created: {len(self.feature_names)} features")
        print(f"✓ Rows after feature engineering: {len(df)} (removed {removed_rows} rows with NaN)")
        print("-" * 50)
        return df

    def get_feature_names(self) -> List[str]:
        return self.feature_names


if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from data_preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess()
    feature_engineer = FeatureEngineer(n_lags=4)
    features_df = feature_engineer.engineer_features(processed_data)
    print(f"\nFeature engineering completed. Total features: {len(feature_engineer.get_feature_names())}")
