import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import json
import os
from datetime import datetime
import sys
sys.path.append('src')
from model_utils import evaluate_model, save_metrics

def load_and_prepare_data(data_path):
    """Load and prepare the soil fertility dataset"""
    try:
        df = pd.read_csv(data_path)
        print(f"Dataset loaded successfully. Shape: {df.shape}")
        
        # Display basic info
        print("\nDataset Info:")
        print(df.head())
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nMissing values:\n{df.isnull().sum()}")
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_data(df, target_column='fertility'):
    """Preprocess the data for training"""
    # Separate features and target
    if target_column not in df.columns:
        # Try common target column names
        possible_targets = ['fertility', 'label', 'target', 'class', 'crop']
        for col in possible_targets:
            if col in df.columns:
                target_column = col
                break
        else:
            print("Warning: Target column not found. Using last column as target.")
            target_column = df.columns[-1]
    
    print(f"Using '{target_column}' as target column")
    
    # Separate features and target
    X = df.drop([target_column], axis=1)
    y = df[target_column]
    
    # Handle categorical features in X (like 'crop')
    categorical_columns = X.select_dtypes(include=['object']).columns
    numerical_columns = X.select_dtypes(include=['number']).columns
    
    print(f"Categorical columns: {list(categorical_columns)}")
    print(f"Numerical columns: {list(numerical_columns)}")
    
    # Encode categorical features if they exist
    if len(categorical_columns) > 0:
        # Use pd.get_dummies for categorical features (one-hot encoding)
        X_categorical = pd.get_dummies(X[categorical_columns], prefix=categorical_columns)
        X_numerical = X[numerical_columns]
        X_processed = pd.concat([X_numerical, X_categorical], axis=1)
    else:
        X_processed = X[numerical_columns]
    
    # Encode target if it's categorical
    if y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y)
        # Save label encoder
        with open('models/label_encoder.pkl', 'wb') as f:
            pickle.dump(le, f)
        print(f"Target classes: {le.classes_}")
    
    # Scale only numerical features
    scaler = StandardScaler()
    if len(numerical_columns) > 0:
        X_numerical_scaled = scaler.fit_transform(X_processed[numerical_columns])
        X_scaled = X_processed.copy()
        X_scaled[numerical_columns] = X_numerical_scaled
    else:
        X_scaled = X_processed
        
    # Save scaler
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Features shape: {X_scaled.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X_scaled.columns)}")
    
    return X_scaled, y, X_scaled.columns.tolist()

def train_models(X_train, X_test, y_train, y_test, feature_names):
    """Train multiple models and compare performance"""
    
    models = {
        'RandomForest': RandomForestClassifier(random_state=42),
        'SVM': SVC(random_state=42),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='mlogloss')
    }
    
    # Hyperparameters for grid search
    param_grids = {
        'RandomForest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'SVM': {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01],
            'kernel': ['rbf', 'poly', 'sigmoid']
        },
        'XGBoost': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 6, 10],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0]
        }
    }
    
    results = {}
    best_model = None
    best_score = 0
    
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {model_name}")
        print('='*50)
        
        # Cross-validation before hyperparameter tuning
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"Cross-validation scores: {cv_scores}")
        print(f"CV Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Hyperparameter tuning
        print(f"Performing hyperparameter tuning for {model_name}...")
        grid_search = GridSearchCV(
            model, 
            param_grids[model_name], 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Best model
        best_model_variant = grid_search.best_estimator_
        
        # Predictions
        y_pred = best_model_variant.predict(X_test)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store results
        results[model_name] = {
            'model': best_model_variant,
            'best_params': grid_search.best_params_,
            'cv_score': grid_search.best_score_,
            'test_accuracy': accuracy,
            'predictions': y_pred,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        print(f"Test accuracy: {accuracy:.4f}")
        print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Update best model
        if accuracy > best_score:
            best_score = accuracy
            best_model = model_name
    
    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best_model} with accuracy: {best_score:.4f}")
    print('='*50)
    
    return results, best_model

def save_best_model(results, best_model_name, feature_names):
    """Save the best performing model"""
    best_model = results[best_model_name]['model']
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save the model
    model_path = 'models/best_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    
    # Save model metadata
    metadata = {
        'model_type': best_model_name,
        'best_params': results[best_model_name]['best_params'],
        'cv_score': results[best_model_name]['cv_score'],
        'test_accuracy': results[best_model_name]['test_accuracy'],
        'feature_names': feature_names,
        'training_date': datetime.now().isoformat(),
        'model_path': model_path
    }
    
    with open('models/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nBest model saved to: {model_path}")
    print(f"Model metadata saved to: models/model_metadata.json")
    
    return model_path

def main():
    """Main training pipeline"""
    print("Starting Soil Fertility Prediction Training Pipeline")
    print("="*60)
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('output', exist_ok=True)
    
    # Load data
    data_path = 'data/train.csv'  # Adjust path as needed
    df = load_and_prepare_data(data_path)
    
    if df is None:
        print("Failed to load data. Exiting...")
        return
    
    # Preprocess data
    X, y, feature_names = preprocess_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData split:")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Train models
    results, best_model_name = train_models(X_train, X_test, y_train, y_test, feature_names)
    
    # Save best model
    model_path = save_best_model(results, best_model_name, feature_names)
    
    # Save detailed results
    training_results = {
        'best_model': best_model_name,
        'all_results': {
            model_name: {
                'best_params': result['best_params'],
                'cv_score': result['cv_score'],
                'test_accuracy': result['test_accuracy'],
                'classification_report': result['classification_report']
            }
            for model_name, result in results.items()
        },
        'training_date': datetime.now().isoformat(),
        'data_shape': df.shape,
        'feature_names': feature_names
    }
    
    with open('output/training_results.json', 'w') as f:
        json.dump(training_results, f, indent=2)
    
    print(f"\nTraining completed!")
    print(f"Detailed results saved to: output/training_results.json")
    print(f"Best model accuracy: {results[best_model_name]['test_accuracy']:.4f}")
    
    # Check if target accuracy is met
    if results[best_model_name]['test_accuracy'] >= 0.8:
        print("🎉 SUCCESS: Target accuracy of >80% achieved!")
    else:
        print("⚠️  Target accuracy of >80% not achieved. Consider:")
        print("   - Feature engineering")
        print("   - Different algorithms")
        print("   - More data preprocessing")
        print("   - Ensemble methods")

if __name__ == "__main__":
    main()