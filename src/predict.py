import pandas as pd
import numpy as np
import pickle
import json
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_model_components():
    """Load the trained model, scaler, and metadata"""
    try:
        # Load the trained model
        with open('models/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load the scaler
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Load model metadata
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        # Load label encoder if it exists
        label_encoder = None
        if os.path.exists('models/label_encoder.pkl'):
            with open('models/label_encoder.pkl', 'rb') as f:
                label_encoder = pickle.load(f)
        
        print("✅ Model components loaded successfully!")
        print(f"Model type: {metadata['model_type']}")
        print(f"Training accuracy: {metadata['test_accuracy']:.4f}")
        print(f"Expected features: {metadata['feature_names']}")
        
        return model, scaler, label_encoder, metadata
    
    except Exception as e:
        print(f"❌ Error loading model components: {e}")
        print("Make sure you have trained the model first by running: python src/train.py")
        return None, None, None, None

def preprocess_input_data(df, scaler, expected_features):
    """Preprocess input data to match training format"""
    print(f"Input data shape: {df.shape}")
    print(f"Input columns: {list(df.columns)}")
    
    # Handle categorical features (like 'crop') if they exist
    categorical_columns = df.select_dtypes(include=['object']).columns
    numerical_columns = df.select_dtypes(include=['number']).columns
    
    if len(categorical_columns) > 0:
        print(f"Categorical columns found: {list(categorical_columns)}")
        # One-hot encode categorical features
        df_categorical = pd.get_dummies(df[categorical_columns], prefix=categorical_columns)
        df_numerical = df[numerical_columns]
        df_processed = pd.concat([df_numerical, df_categorical], axis=1)
    else:
        df_processed = df[numerical_columns]
    
    # Ensure all expected features are present
    missing_features = []
    for feature in expected_features:
        if feature not in df_processed.columns:
            missing_features.append(feature)
            df_processed[feature] = 0  # Add missing features as 0
    
    if missing_features:
        print(f"⚠️  Warning: Missing features filled with 0: {missing_features}")
    
    # Reorder columns to match training data
    df_processed = df_processed.reindex(columns=expected_features, fill_value=0)
    
    # Scale numerical features only
    original_numerical_cols = [col for col in numerical_columns if col in expected_features]
    if original_numerical_cols:
        df_scaled = df_processed.copy()
        df_scaled[original_numerical_cols] = scaler.transform(df_processed[original_numerical_cols])
    else:
        df_scaled = df_processed
    
    print(f"Processed data shape: {df_scaled.shape}")
    return df_scaled

def predict_single_sample(model, scaler, label_encoder, metadata, sample_data):
    """Make prediction for a single soil sample"""
    
    # Convert single sample to DataFrame if it's a dict
    if isinstance(sample_data, dict):
        df_sample = pd.DataFrame([sample_data])
    else:
        df_sample = sample_data
    
    # Preprocess the sample
    processed_sample = preprocess_input_data(df_sample, scaler, metadata['feature_names'])
    
    # Make prediction
    prediction = model.predict(processed_sample)[0]
    prediction_proba = model.predict_proba(processed_sample)[0]
    
    # Decode prediction if label encoder exists
    if label_encoder:
        predicted_class = label_encoder.inverse_transform([prediction])[0]
        class_names = label_encoder.classes_
    else:
        predicted_class = prediction
        class_names = None
    
    # Get prediction confidence
    confidence = np.max(prediction_proba)
    
    result = {
        'predicted_fertility': predicted_class,
        'confidence': confidence,
        'prediction_probabilities': dict(zip(class_names, prediction_proba)) if class_names is not None else None,
        'raw_prediction': int(prediction)
    }
    
    return result

def predict_batch(data_path, output_path='output/predictions.csv'):
    """Make predictions for a batch of soil samples"""
    
    print("🔮 Starting batch prediction...")
    print("="*50)
    
    # Load model components
    model, scaler, label_encoder, metadata = load_model_components()
    if model is None:
        return None
    
    # Load test data
    try:
        df_test = pd.read_csv(data_path)
        print(f"✅ Test data loaded: {df_test.shape}")
        print("Sample of test data:")
        print(df_test.head())
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return None
    
    # Preprocess test data
    df_processed = preprocess_input_data(df_test, scaler, metadata['feature_names'])
    
    # Make predictions
    print("\n🔍 Making predictions...")
    predictions = model.predict(df_processed)
    prediction_probabilities = model.predict_proba(df_processed)
    
    # Decode predictions if label encoder exists
    if label_encoder:
        predicted_classes = label_encoder.inverse_transform(predictions)
        class_names = label_encoder.classes_
    else:
        predicted_classes = predictions
        class_names = [f'Class_{i}' for i in range(len(np.unique(predictions)))]
    
    # Create results DataFrame
    results_df = df_test.copy()
    results_df['predicted_fertility'] = predicted_classes
    results_df['confidence'] = np.max(prediction_probabilities, axis=1)
    
    # Add probability columns for each class
    if label_encoder:
        for i, class_name in enumerate(class_names):
            results_df[f'prob_{class_name}'] = prediction_probabilities[:, i]
    
    # Save predictions
    os.makedirs('output', exist_ok=True)
    results_df.to_csv(output_path, index=False)
    
    # Generate summary statistics
    summary = {
        'total_predictions': len(predictions),
        'prediction_distribution': dict(zip(*np.unique(predicted_classes, return_counts=True))),
        'average_confidence': float(np.mean(np.max(prediction_probabilities, axis=1))),
        'model_used': metadata['model_type'],
        'prediction_date': datetime.now().isoformat()
    }
    
    # Save summary
    with open('output/prediction_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\n✅ Predictions completed!")
    print(f"📊 Results saved to: {output_path}")
    print(f"📈 Summary saved to: output/prediction_summary.json")
    print(f"\nPrediction Summary:")
    print(f"Total samples: {summary['total_predictions']}")
    print(f"Average confidence: {summary['average_confidence']:.4f}")
    print("Distribution of predictions:")
    for class_name, count in summary['prediction_distribution'].items():
        print(f"  {class_name}: {count}")
    
    return results_df, summary

def interactive_prediction():
    """Interactive mode for single predictions"""
    
    print("🌱 Soil Fertility Interactive Predictor")
    print("="*45)
    
    # Load model components
    model, scaler, label_encoder, metadata = load_model_components()
    if model is None:
        return
    
    print("\nEnter soil sample data:")
    
    while True:
        try:
            # Get input from user
            sample = {}
            sample['N'] = float(input("Nitrogen (N) content: "))
            sample['P'] = float(input("Phosphorus (P) content: "))
            sample['K'] = float(input("Potassium (K) content: "))
            sample['pH'] = float(input("pH level: "))
            sample['temperature'] = float(input("Temperature (°C): "))
            sample['humidity'] = float(input("Humidity (%): "))
            sample['rainfall'] = float(input("Rainfall (mm): "))
            
            crop = input("Crop type (e.g., rice, wheat, cotton): ").strip()
            if crop:
                sample['crop'] = crop
            
            # Make prediction
            result = predict_single_sample(model, scaler, label_encoder, metadata, sample)
            
            print(f"\n🔮 Prediction Result:")
            print(f"Predicted Fertility: {result['predicted_fertility']}")
            print(f"Confidence: {result['confidence']:.4f}")
            
            if result['prediction_probabilities']:
                print("Class Probabilities:")
                for class_name, prob in result['prediction_probabilities'].items():
                    print(f"  {class_name}: {prob:.4f}")
            
            # Continue or exit
            continue_pred = input("\nMake another prediction? (y/n): ").strip().lower()
            if continue_pred != 'y':
                break
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            print("Please try again with valid input.")

def main():
    """Main function to handle different prediction modes"""
    
    if len(sys.argv) > 1:
        # Command line mode
        command = sys.argv[1]
        
        if command == "batch":
            # Batch prediction mode
            if len(sys.argv) > 2:
                test_data_path = sys.argv[2]
            else:
                test_data_path = 'data/test.csv'
                
            output_path = sys.argv[3] if len(sys.argv) > 3 else 'output/predictions.csv'
            
            results, summary = predict_batch(test_data_path, output_path)
            
        elif command == "interactive":
            # Interactive mode
            interactive_prediction()
            
        elif command == "help":
            print_help()
            
        else:
            print(f"Unknown command: {command}")
            print_help()
    
    else:
        # Default: check if test data exists, otherwise go interactive
        if os.path.exists('data/test.csv'):
            print("Found test.csv, running batch prediction...")
            results, summary = predict_batch('data/test.csv')
        else:
            print("No test.csv found, starting interactive mode...")
            interactive_prediction()

def print_help():
    """Print help information"""
    print("Soil Fertility Prediction Tool")
    print("="*35)
    print("Usage:")
    print("  python src/predict.py                    # Auto-detect mode")
    print("  python src/predict.py batch [test_file]  # Batch prediction")
    print("  python src/predict.py interactive        # Interactive mode")
    print("  python src/predict.py help               # Show this help")
    print("\nExamples:")
    print("  python src/predict.py batch data/test.csv")
    print("  python src/predict.py batch data/new_samples.csv output/my_predictions.csv")

if __name__ == "__main__":
    main()