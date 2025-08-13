import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import os
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("🔍 Checking Available Files...")
print("=" * 40)

def check_file_exists(filepath, description):
    """Check if file exists and print status"""
    exists = os.path.exists(filepath)
    status = "✅" if exists else "❌"
    print(f"{status} {description}: {filepath}")
    return exists

# Check all possible files
files_status = {
    'training_results': check_file_exists('output/training_results.json', 'Training Results'),
    'model_metadata': check_file_exists('models/model_metadata.json', 'Model Metadata'),
    'best_model': check_file_exists('models/best_model.pkl', 'Best Model'),
    'scaler': check_file_exists('models/scaler.pkl', 'Scaler'),
    'label_encoder': check_file_exists('models/label_encoder.pkl', 'Label Encoder'),
    'predictions': check_file_exists('output/predictions.csv', 'Predictions'),
    'prediction_summary': check_file_exists('output/prediction_summary.json', 'Prediction Summary')
}

def safe_load_json(filepath, default=None):
    """Safely load JSON file"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️  File not found: {filepath}")
        return default
    except Exception as e:
        print(f"❌ Error loading {filepath}: {e}")
        return default

def safe_load_pickle(filepath, default=None):
    """Safely load pickle file"""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"⚠️  File not found: {filepath}")
        return default
    except Exception as e:
        print(f"❌ Error loading {filepath}: {e}")
        return default

print("\n📊 Loading Available Data...")
print("=" * 40)

# Load what's available
training_results = safe_load_json('output/training_results.json')
model_metadata = safe_load_json('models/model_metadata.json')
best_model = safe_load_pickle('models/best_model.pkl')
scaler = safe_load_pickle('models/scaler.pkl')
label_encoder = safe_load_pickle('models/label_encoder.pkl')
prediction_summary = safe_load_json('output/prediction_summary.json')

# Try to load original training data
original_data = None
if os.path.exists('data/train.csv'):
    try:
        original_data = pd.read_csv('data/train.csv')
        print("✅ Original training data loaded")
    except Exception as e:
        print(f"❌ Error loading training data: {e}")

print("\n🎯 ANALYSIS REPORT")
print("=" * 40)

# 1. Model Information
if model_metadata:
    print("📱 Model Information:")
    print(f"   Model Type: {model_metadata.get('model_type', 'Unknown')}")
    print(f"   Training Date: {model_metadata.get('training_date', 'Unknown')}")
    print(f"   Test Accuracy: {model_metadata.get('test_accuracy', 'Unknown')}")
    print(f"   Features: {len(model_metadata.get('feature_names', []))}")
    
    target_met = model_metadata.get('test_accuracy', 0) >= 0.8 if model_metadata.get('test_accuracy') else False
    print(f"   Target (>80%): {'✅ ACHIEVED' if target_met else '❌ Not achieved'}")

# 2. Training Results Summary
if training_results:
    print(f"\n📈 Training Summary:")
    best_model_name = training_results.get('best_model', 'Unknown')
    print(f"   Best Model: {best_model_name}")
    
    if 'all_results' in training_results:
        print("   Model Comparison:")
        for model_name, results in training_results['all_results'].items():
            accuracy = results.get('test_accuracy', 0)
            cv_score = results.get('cv_score', 0)
            print(f"     {model_name}: Test={accuracy:.4f}, CV={cv_score:.4f}")

# 3. Data Analysis
if original_data is not None:
    print(f"\n📊 Dataset Analysis:")
    print(f"   Dataset Shape: {original_data.shape}")
    print(f"   Columns: {list(original_data.columns)}")
    
    # Check for target column
    possible_targets = ['fertility', 'label', 'target', 'class']
    target_col = None
    for col in possible_targets:
        if col in original_data.columns:
            target_col = col
            break
    
    if target_col:
        print(f"   Target Column: {target_col}")
        print(f"   Classes: {list(original_data[target_col].unique())}")
        print(f"   Class Distribution:")
        for class_name, count in original_data[target_col].value_counts().items():
            print(f"     {class_name}: {count}")

# 4. Feature Importance (if model is available)
if best_model and hasattr(best_model, 'feature_importances_') and model_metadata:
    print(f"\n🔍 Feature Importance:")
    feature_names = model_metadata.get('feature_names', [])
    importances = best_model.feature_importances_
    
    if len(feature_names) == len(importances):
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        print("   Top 5 Features:")
        for idx, row in importance_df.head().iterrows():
            print(f"     {row['Feature']}: {row['Importance']:.4f}")
        
        # Create feature importance plot
        try:
            plt.figure(figsize=(10, 6))
            top_features = importance_df.head(10)
            sns.barplot(data=top_features, x='Importance', y='Feature', palette='viridis')
            plt.title('Top 10 Feature Importance', fontweight='bold')
            plt.tight_layout()
            
            os.makedirs('output/plots', exist_ok=True)
            plt.savefig('output/plots/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("   📊 Feature importance plot saved to: output/plots/feature_importance.png")
        except Exception as e:
            print(f"   ⚠️  Could not create feature importance plot: {e}")

# 5. Prediction Analysis
if prediction_summary:
    print(f"\n🔮 Prediction Analysis:")
    print(f"   Total Predictions: {prediction_summary.get('total_predictions', 0)}")
    print(f"   Average Confidence: {prediction_summary.get('average_confidence', 0):.4f}")
    
    if 'prediction_distribution' in prediction_summary:
        print("   Prediction Distribution:")
        for class_name, count in prediction_summary['prediction_distribution'].items():
            print(f"     {class_name}: {count}")

# 6. Recommendations
print(f"\n💡 Recommendations:")

if not files_status['training_results']:
    print("   🔄 Re-run training: python src/train.py")

if not files_status['predictions']:
    print("   🎯 Generate predictions: python src/predict.py batch")

if files_status['best_model']:
    print("   ✅ Model is ready for deployment")

if model_metadata and model_metadata.get('test_accuracy', 0) >= 0.8:
    print("   🎉 Target accuracy achieved - project successful!")
else:
    print("   ⚡ Consider model improvements if accuracy is below target")

# 7. Next Steps
print(f"\n📋 Next Steps:")
print("   1. Ensure training completed: check output/training_results.json")
print("   2. Run predictions: python src/predict.py batch")  
print("   3. Generate final metrics: python src/generate_final_metrics.py")
print("   4. Create project documentation")
print("   5. Prepare final submission ZIP")

print(f"\n✅ Analysis complete with available data!")

# Create a simple metrics file if main one doesn't exist
if not files_status['training_results'] and files_status['model_metadata']:
    print(f"\n📝 Creating basic metrics from available data...")
    
    basic_metrics = {
        "project_info": {
            "project_name": "Soil Fertility Prediction", 
            "analysis_date": pd.Timestamp.now().isoformat()
        },
        "available_files": files_status,
        "model_info": model_metadata if model_metadata else "Not available",
        "status": "Partial analysis - some training files missing"
    }
    
    os.makedirs('output', exist_ok=True)
    with open('output/basic_metrics.json', 'w') as f:
        json.dump(basic_metrics, f, indent=2, default=str)
    
    print("   📊 Basic metrics saved to: output/basic_metrics.json")