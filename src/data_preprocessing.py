import pandas as pd
import numpy as np
import os
from typing import Dict
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, data_path: str = None):
        if data_path is None:
            self.data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_set')
        else:
            self.data_path = data_path
        self.processed_data = None
        
    def load_data(self) -> Dict[str, pd.DataFrame]:
        data = {}
        try:
            data['orders'] = pd.read_csv(os.path.join(self.data_path, "olist_orders_dataset.csv"))
            data['order_items'] = pd.read_csv(os.path.join(self.data_path, "olist_order_items_dataset.csv"))
            data['products'] = pd.read_csv(os.path.join(self.data_path, "olist_products_dataset.csv"))
            data['categories'] = pd.read_csv(os.path.join(self.data_path, "product_category_name_translation.csv"))
            data['customers'] = pd.read_csv(os.path.join(self.data_path, "olist_customers_dataset.csv"))
            data['sellers'] = pd.read_csv(os.path.join(self.data_path, "olist_sellers_dataset.csv"))
            data['payments'] = pd.read_csv(os.path.join(self.data_path, "olist_order_payments_dataset.csv"))
            data['reviews'] = pd.read_csv(os.path.join(self.data_path, "olist_order_reviews_dataset.csv"))
            data['geolocation'] = pd.read_csv(os.path.join(self.data_path, "olist_geolocation_dataset.csv"))
            print("✓ All data files loaded successfully")
        except Exception as e:
            raise FileNotFoundError(f"Error loading data: {str(e)}")
        return data
    
    def clean_orders(self, orders_df: pd.DataFrame) -> pd.DataFrame:
        df = orders_df.copy()
        timestamp_cols = [
            'order_purchase_timestamp',
            'order_approved_at',
            'order_delivered_carrier_date',
            'order_delivered_customer_date',
            'order_estimated_delivery_date'
        ]
        for col in timestamp_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        df = df[df['order_status'] == 'delivered'].copy()
        df = df.dropna(subset=['order_purchase_timestamp'])
        print(f"✓ Orders cleaned: {len(df)} delivered orders")
        return df
    
    def clean_products(self, products_df: pd.DataFrame) -> pd.DataFrame:
        df = products_df.copy()
        numeric_cols = [
            'product_name_lenght', 'product_description_lenght',
            'product_photos_qty', 'product_weight_g',
            'product_length_cm', 'product_height_cm', 'product_width_cm'
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col].fillna(df[col].median(), inplace=True)
        if 'product_category_name' in df.columns:
            df['product_category_name'].fillna('unknown', inplace=True)
        print(f"✓ Products cleaned: {len(df)} products")
        return df
    
    def clean_order_items(self, order_items_df: pd.DataFrame) -> pd.DataFrame:
        df = order_items_df.copy()
        if 'shipping_limit_date' in df.columns:
            df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'], errors='coerce')
        df = df[(df['price'] > 0) & (df['freight_value'] >= 0)].copy()
        print(f"✓ Order items cleaned: {len(df)} items")
        return df
    
    def merge_datasets(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        orders = self.clean_orders(data['orders'])
        order_items = self.clean_order_items(data['order_items'])
        products = self.clean_products(data['products'])
        customers = data['customers']
        sellers = data['sellers']
        payments = data['payments']
        reviews = data['reviews']
        categories = data['categories']
        
        merged = order_items.merge(
            orders[['order_id', 'order_purchase_timestamp', 'customer_id', 'order_status']],
            on='order_id', how='inner'
        )
        merged = merged.merge(products, on='product_id', how='left')
        if 'product_category_name' in merged.columns:
            merged = merged.merge(categories, on='product_category_name', how='left')
            if 'product_category_name_english' in merged.columns:
                merged['category'] = merged['product_category_name_english'].fillna(merged['product_category_name'])
        merged = merged.merge(customers[['customer_id', 'customer_state', 'customer_city']], on='customer_id', how='left')
        merged = merged.merge(sellers[['seller_id', 'seller_state', 'seller_city']], on='seller_id', how='left')
        
        payments_agg = payments.groupby('order_id').agg({
            'payment_value': 'sum',
            'payment_installments': 'max',
            'payment_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'credit_card'
        }).reset_index()
        merged = merged.merge(payments_agg, on='order_id', how='left')
        
        reviews_agg = reviews.groupby('order_id').agg({'review_score': 'mean'}).reset_index()
        merged = merged.merge(reviews_agg, on='order_id', how='left')
        if 'review_score' in merged.columns:
            merged['review_score'].fillna(merged['review_score'].median(), inplace=True)
        
        print(f"✓ Datasets merged: {len(merged)} records")
        return merged
    
    def aggregate_weekly_demand(self, df: pd.DataFrame) -> pd.DataFrame:
        df['year'] = df['order_purchase_timestamp'].dt.year
        df['week'] = df['order_purchase_timestamp'].dt.isocalendar().week
        df['year_week'] = df['year'].astype(str) + '_W' + df['week'].astype(str).str.zfill(2)
        
        weekly_demand = df.groupby(['product_id', 'year_week']).agg({
            'order_item_id': 'count',
            'price': 'mean',
            'freight_value': 'mean',
            'review_score': 'mean',
            'payment_value': 'sum',
            'product_category_name': 'first',
            'category': 'first'
        }).reset_index()
        weekly_demand.rename(columns={'order_item_id': 'demand'}, inplace=True)
        weekly_demand['year'] = weekly_demand['year_week'].str.split('_W').str[0].astype(int)
        weekly_demand['week_num'] = weekly_demand['year_week'].str.split('_W').str[1].astype(int)
        weekly_demand = weekly_demand.sort_values(['year', 'week_num', 'product_id'])
        
        print(f"✓ Weekly demand aggregated: {len(weekly_demand)} product-week records")
        return weekly_demand
    
    def preprocess(self) -> pd.DataFrame:
        print("Starting data preprocessing...")
        data = self.load_data()
        merged = self.merge_datasets(data)
        weekly_demand = self.aggregate_weekly_demand(merged)
        self.processed_data = weekly_demand
        print("✓ Preprocessing completed successfully!")
        return weekly_demand
    
    def save_processed_data(self, output_path: str = None):
        if output_path is None:
            output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_set', 'processed_weekly_demand.csv')
        if self.processed_data is not None:
            self.processed_data.to_csv(output_path, index=False)
            print(f"✓ Processed data saved to {output_path}")
        else:
            raise ValueError("No processed data available. Run preprocess() first.")

if __name__ == "__main__":
    # ======================================
    # تحديد المجلد الرئيسي خارج src
    # ======================================
    import os
    from data_preprocessing import DataPreprocessor  # أو من src.data_preprocessing حسب مكان التشغيل

    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        current_dir = os.getcwd()

    parent_dir = os.path.dirname(current_dir)
    data_dir = os.path.join(parent_dir, "data_set")
    processed_data_dir = os.path.join(parent_dir, "processed_data")  # مجلد لحفظ البيانات المعالجة

    # إنشاء المجلد إذا لم يكن موجودًا
    os.makedirs(processed_data_dir, exist_ok=True)

    # ======================================
    # تشغيل المعالجة
    # ======================================
    preprocessor = DataPreprocessor(data_path=data_dir)  # تمرير مسار البيانات
    processed_data = preprocessor.preprocess()
    
    # حفظ البيانات المعالجة في المجلد الجديد
    preprocessor.save_processed_data(output_dir=processed_data_dir)
    print(f"✓ Processed data saved to {processed_data_dir}")

