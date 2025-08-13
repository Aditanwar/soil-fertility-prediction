"""
Data Preprocessing for Soil Fertility Prediction
Author: Your Name
Date: Today's Date
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class SoilDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = ['N', 'P', 'K', 'pH', 'temperature', 'humidity', 'rainfall']
        
    def load_data(self, file_path):
        """Load dataset from CSV file"""
        try:
            df = pd.read_csv(file_path)
            print(f"✅ Data loaded successfully! Shape: {df.shape}")
            return df
        except FileNotFoundError:
            print("❌ File not found! Check your path.")
            return None
    
    def clean_data(self, df):
        """Clean and prepare data"""
        # Remove any missing values
        df_clean = df.dropna()
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates()
        
        # Handle outliers (simple method for beginners)
        for col in self.feature_columns:
            if col in df_clean.columns:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        
        print(f"✅ Data cleaned! New shape: {df_clean.shape}")
        return df_clean
    
    def prepare_features(self, df):
        """Prepare features and target variable"""
        # Select feature columns that exist in the dataset
        available_features = [col for col in self.feature_columns if col in df.columns]
        X = df[available_features]
        
        # Prepare target variable
        if 'fertility' in df.columns:
            y = df['fertility']
        elif 'crop' in df.columns:
            # Convert crop to fertility levels (for crop recommendation dataset)
            fertility_map = {
                'rice': 'High', 'wheat': 'High', 'sugarcane': 'High',
                'cotton': 'Medium', 'maize': 'Medium', 'barley': 'Medium',
                'millet': 'Low'
            }
            y = df['crop'].map(fertility_map).fillna('Medium')
        else:
            print("❌ No suitable target column found!")
            return None, None
        
        print(f"✅ Features prepared: {X.columns.tolist()}")
        print(f"✅ Target variable: {y.name} with classes: {y.unique()}")
        
        return X, y
    
    def split_and_scale(self, X, y, test_size=0.2):
        """Split data and apply scaling"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Encode target variable
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        print(f"✅ Data split - Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
        print(f"✅ Features scaled and target encoded")
        
        return X_train_scaled, X_test_scaled, y_train_encoded, y_test_encoded

# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = SoilDataPreprocessor()
    
    # Load and preprocess data
    df = preprocessor.load_data('../data/train.csv')
    if df is not None:
        df_clean = preprocessor.clean_data(df)
        X, y = preprocessor.prepare_features(df_clean)
        if X is not None:
            X_train, X_test, y_train, y_test = preprocessor.split_and_scale(X, y)
            print("🎉 Data preprocessing complete!")