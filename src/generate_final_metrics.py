import json
import os
from datetime import datetime
import pandas as pd
import numpy as np

def generate_comprehensive_metrics():
    """Generate comprehensive metrics.json for final submission"""
    
    print("📊 Generating Final Project Metrics...")
    print("=" * 50)
    
    # Load all available results
    metrics = {
        "project_info": {
            "project_name": "Soil Fertility Prediction",
            "course": "CDS3005 - Foundations of Data Science",
            "target_accuracy": 0.8,
            "generation_date": datetime.now().isoformat(),
            "student_info": "StudentID_FirstName"
        }
    }
    
    try:
        # Load training results
        with open('output/training_results.json', 'r') as f:
            training_results = json.load(f)
        
        # Load model metadata
        with open('models/model_metadata.json', 'r') as f:
            model_metadata = json.load(f)
        
        # Extract key metrics
        best_model = training_results['best_model']
        best_results = training_results['all_results'][best_model]
        
        metrics["model_performance"] = {
            "best_model": best_model,
            "test_accuracy": best_results['test_accuracy'],
            "cv_score": best_results['cv_score'],
            "target_achieved": best_results['test_accuracy'] >= 0.8,
            "performance_rating": get_performance_rating(best_results['test_accuracy']),
            "best_hyperparameters": best_results['best_params']
        }
        
        # Add all model comparisons
        metrics["all_models_comparison"] = {}
        for model_name, results in training_results['all_results'].items():
            metrics["all_models_comparison"][model_name] = {
                "test_accuracy": results['test_accuracy'],
                "cv_score": results['cv_score'],
                "precision": results['classification_report']['weighted avg']['precision'],
                "recall": results['classification_report']['weighted avg']['recall'],
                "f1_score": results['classification_report']['weighted avg']['f1-score']
            }
        
        # Data information
        metrics["data_info"] = {
            "training_data_shape": training_results['data_shape'],
            "features_used": model_metadata['feature_names'],
            "total_features": len(model_metadata['feature_names']),
            "feature_types": categorize_features(model_metadata['feature_names'])
        }
        
        print("✅ Training results loaded successfully")
        
    except FileNotFoundError as e:
        print(f"⚠️  Some training files not found: {e}")
        metrics["model_performance"] = {"status": "Training files not found"}
    
    try:
        # Load prediction results if available
        with open('output/prediction_summary.json', 'r') as f:
            prediction_summary = json.load(f)
        
        metrics["prediction_performance"] = {
            "total_predictions_made": prediction_summary['total_predictions'],
            "average_confidence": prediction_summary['average_confidence'],
            "prediction_distribution": prediction_summary['prediction_distribution'],
            "predictions_date": prediction_summary['prediction_date']
        }
        
        print("✅ Prediction results loaded successfully")
        
    except FileNotFoundError:
        print("⚠️  Prediction results not found - run predict.py to generate")
        metrics["prediction_performance"] = {"status": "No predictions made yet"}
    
    # Project completion status
    metrics["project_status"] = analyze_project_completion()
    
    # Technical specifications
    metrics["technical_specs"] = {
        "algorithms_tested": ["RandomForest", "SVM", "XGBoost"],
        "cross_validation": "5-fold",
        "hyperparameter_tuning": "GridSearchCV",
        "preprocessing": ["StandardScaler", "OneHotEncoder", "LabelEncoder"],
        "evaluation_metrics": ["Accuracy", "Precision", "Recall", "F1-Score", "Confusion Matrix"]
    }
    
    # Save comprehensive metrics
    os.makedirs('output', exist_ok=True)
    with open('output/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    print("✅ Comprehensive metrics saved to: output/metrics.json")
    return metrics

def get_performance_rating(accuracy):
    """Get performance rating based on accuracy"""
    if accuracy >= 0.95:
        return "Excellent"
    elif accuracy >= 0.90:
        return "Very Good"
    elif accuracy >= 0.80:
        return "Good"
    elif accuracy >= 0.70:
        return "Fair"
    else:
        return "Needs Improvement"

def categorize_features(feature_names):
    """Categorize features by type"""
    soil_nutrients = [f for f in feature_names if f in ['N', 'P', 'K']]
    soil_properties = [f for f in feature_names if f in ['pH']]
    environmental = [f for f in feature_names if f in ['temperature', 'humidity', 'rainfall']]
    crop_features = [f for f in feature_names if 'crop_' in f]
    
    return {
        "soil_nutrients": soil_nutrients,
        "soil_properties": soil_properties,
        "environmental_factors": environmental,
        "crop_features": crop_features,
        "total_numerical": len(soil_nutrients) + len(soil_properties) + len(environmental),
        "total_categorical": len(crop_features)
    }

def analyze_project_completion():
    """Analyze project completion status"""
    
    required_files = {
        'src/train.py': 'Training script',
        'src/predict.py': 'Prediction script',
        'src/model_utils.py': 'Model utilities',
        'models/best_model.pkl': 'Trained model',
        'output/training_results.json': 'Training results',
        'requirements.txt': 'Dependencies'
    }
    
    completion_status = {}
    completed_tasks = 0
    total_tasks = len(required_files)
    
    for file_path, description in required_files.items():
        exists = os.path.exists(file_path)
        completion_status[description] = {
            "completed": exists,
            "file_path": file_path
        }
        if exists:
            completed_tasks += 1
    
    # Calculate completion percentage
    completion_percentage = (completed_tasks / total_tasks) * 100
    
    return {
        "completion_percentage": completion_percentage,
        "completed_tasks": completed_tasks,
        "total_tasks": total_tasks,
        "task_status": completion_status,
        "ready_for_submission": completion_percentage >= 90
    }

def generate_training_log():
    """Generate detailed training log"""
    
    log_entries = []
    
    def add_log(level, message, timestamp=None):
        log_entries.append({
            "timestamp": timestamp or datetime.now().isoformat(),
            "level": level,
            "message": message
        })
    
    try:
        # Load training results for log
        with open('output/training_results.json', 'r') as f:
            training_results = json.load(f)
        
        add_log("INFO", "Training pipeline started")
        add_log("INFO", f"Dataset shape: {training_results['data_shape']}")
        add_log("INFO", f"Features: {len(training_results['feature_names'])}")
        
        # Log each model's performance
        for model_name, results in training_results['all_results'].items():
            add_log("INFO", f"{model_name} - CV Score: {results['cv_score']:.4f}")
            add_log("INFO", f"{model_name} - Test Accuracy: {results['test_accuracy']:.4f}")
        
        best_model = training_results['best_model']
        best_accuracy = training_results['all_results'][best_model]['test_accuracy']
        
        add_log("SUCCESS", f"Best model: {best_model}")
        add_log("SUCCESS", f"Best accuracy: {best_accuracy:.4f}")
        
        if best_accuracy >= 0.8:
            add_log("SUCCESS", "Target accuracy (>80%) achieved!")
        else:
            add_log("WARNING", "Target accuracy not achieved")
        
    except FileNotFoundError:
        add_log("ERROR", "Training results not found")
    
    # Save training log
    with open('output/training_log.json', 'w') as f:
        json.dump({
            "training_log": log_entries,
            "log_generated": datetime.now().isoformat()
        }, f, indent=2)
    
    print("✅ Training log saved to: output/training_log.json")
    return log_entries

def print_final_summary():
    """Print final project summary"""
    
    print("\n" + "=" * 60)
    print("🎉 PHASE 4 COMPLETION SUMMARY")
    print("=" * 60)
    
    try:
        with open('output/metrics.json', 'r') as f:
            metrics = json.load(f)
        
        # Project status
        status = metrics['project_status']
        print(f"📊 Project Completion: {status['completion_percentage']:.1f}%")
        print(f"✅ Completed Tasks: {status['completed_tasks']}/{status['total_tasks']}")
        
        # Model performance
        if 'model_performance' in metrics and 'test_accuracy' in metrics['model_performance']:
            perf = metrics['model_performance']
            print(f"🎯 Best Model: {perf['best_model']}")
            print(f"📈 Test Accuracy: {perf['test_accuracy']:.4f}")
            print(f"🏆 Target Achieved: {'✅ YES' if perf['target_achieved'] else '❌ NO'}")
            print(f"⭐ Performance Rating: {perf['performance_rating']}")
        
        # Predictions
        if 'prediction_performance' in metrics and 'total_predictions_made' in metrics['prediction_performance']:
            pred = metrics['prediction_performance']
            print(f"🔮 Predictions Made: {pred['total_predictions_made']}")
            print(f"🎲 Average Confidence: {pred['average_confidence']:.4f}")
        
        print(f"\n📁 Key Output Files:")
        print(f"   • models/best_model.pkl - Trained model")
        print(f"   • output/metrics.json - Comprehensive metrics")
        print(f"   • output/predictions.csv - Prediction results")
        print(f"   • output/training_log.json - Training log")
        
        if status['ready_for_submission']:
            print(f"\n🎊 PROJECT READY FOR SUBMISSION!")
        else:
            print(f"\n⚠️  Complete remaining tasks before submission")
        
    except FileNotFoundError:
        print("❌ Metrics file not found")

def main():
    """Main function to generate all final metrics"""
    
    print("🔧 Phase 4 - Final Metrics Generation")
    print("=" * 50)
    
    # Generate comprehensive metrics
    metrics = generate_comprehensive_metrics()
    
    # Generate training log
    training_log = generate_training_log()
    
    # Print summary
    print_final_summary()
    
    print(f"\n✅ Phase 4 metrics generation complete!")
    print(f"📊 All files saved to output/ directory")

if __name__ == "__main__":
    main()