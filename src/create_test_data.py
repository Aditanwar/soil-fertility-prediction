import pandas as pd
import numpy as np
import os

def create_sample_test_data():
    """Create sample test data for prediction"""
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate 50 sample soil data points
    n_samples = 50
    
    # Generate realistic soil data ranges
    test_data = {
        'N': np.random.randint(20, 100, n_samples),
        'P': np.random.randint(10, 80, n_samples), 
        'K': np.random.randint(15, 70, n_samples),
        'pH': np.random.uniform(4.5, 8.5, n_samples).round(2),
        'temperature': np.random.uniform(10, 35, n_samples).round(1),
        'humidity': np.random.randint(30, 90, n_samples),
        'rainfall': np.random.randint(50, 300, n_samples),
        'crop': np.random.choice(['rice', 'wheat', 'cotton', 'sugarcane', 'millet', 'maize'], n_samples)
    }
    
    # Create DataFrame
    df_test = pd.DataFrame(test_data)
    
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df_test.to_csv('data/test.csv', index=False)
    
    print("✅ Sample test data created!")
    print(f"📁 Saved to: data/test.csv")
    print(f"📊 Shape: {df_test.shape}")
    print("\nSample data:")
    print(df_test.head())
    
    return df_test

if __name__ == "__main__":
    create_sample_test_data()