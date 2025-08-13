import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import learning_curve, validation_curve
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def evaluate_model(model, X_test, y_test, model_name="Model", save_plots=True):
    """
    Comprehensive model evaluation with multiple metrics
    
    Parameters:
    - model: trained model
    - X_test: test features
    - y_test: test labels
    - model_name: name of the model for plotting
    - save_plots: whether to save plots
    
    Returns:
    - dict: comprehensive evaluation metrics
    """
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)
    
    # Compile metrics
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm.tolist(),
        'classification_report': class_report,
        'evaluation_date': datetime.now().isoformat()
    }
    
    # Print results
    print(f"\n{model_name} Evaluation Results:")
    print("="*40)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Create visualizations
    if save_plots:
        create_evaluation_plots(y_test, y_pred, model, model_name, metrics)
    
    return metrics

def create_evaluation_plots(y_test, y_pred, model, model_name, metrics):
    """Create and save evaluation plots"""
    
    # Create output directory for plots
    plots_dir = 'output/plots'
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'{model_name} - Model Evaluation', fontsize=16, fontweight='bold')
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
    axes[0,0].set_title('Confusion Matrix')
    axes[0,0].set_xlabel('Predicted')
    axes[0,0].set_ylabel('Actual')
    
    # 2. Metrics Bar Plot
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metric_values = [metrics['accuracy'], metrics['precision'], 
                    metrics['recall'], metrics['f1_score']]
    
    bars = axes[0,1].bar(metric_names, metric_values, 
                        color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
    axes[0,1].set_title('Performance Metrics')
    axes[0,1].set_ylabel('Score')
    axes[0,1].set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        axes[0,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                      f'{value:.3f}', ha='center', va='bottom')
    
    # Add target line at 80%
    axes[0,1].axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='Target (80%)')
    axes[0,1].legend()
    
    # 3. Class Distribution
    unique_labels, counts_true = np.unique(y_test, return_counts=True)
    unique_labels_pred, counts_pred = np.unique(y_pred, return_counts=True)
    
    x = np.arange(len(unique_labels))
    width = 0.35
    
    axes[1,0].bar(x - width/2, counts_true, width, label='True', alpha=0.8)
    axes[1,0].bar(x + width/2, counts_pred, width, label='Predicted', alpha=0.8)
    axes[1,0].set_title('Class Distribution Comparison')
    axes[1,0].set_xlabel('Class')
    axes[1,0].set_ylabel('Count')
    axes[1,0].set_xticks(x)
    axes[1,0].set_xticklabels(unique_labels)
    axes[1,0].legend()
    
    # 4. Feature Importance (if available)
    try:
        if hasattr(model, 'feature_importances_'):
            # Load feature names from metadata
            with open('models/model_metadata.json', 'r') as f:
                metadata = json.load(f)
                feature_names = metadata.get('feature_names', [f'Feature_{i}' for i in range(len(model.feature_importances_))])
            
            # Get top 10 features
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=True).tail(10)
            
            axes[1,1].barh(importance_df['feature'], importance_df['importance'])
            axes[1,1].set_title('Top 10 Feature Importance')
            axes[1,1].set_xlabel('Importance')
        else:
            axes[1,1].text(0.5, 0.5, 'Feature importance\nnot available for this model', 
                          ha='center', va='center', transform=axes[1,1].transAxes)
            axes[1,1].set_title('Feature Importance')
    except:
        axes[1,1].text(0.5, 0.5, 'Feature importance\nnot available', 
                      ha='center', va='center', transform=axes[1,1].transAxes)
        axes[1,1].set_title('Feature Importance')
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f'{plots_dir}/{model_name.lower().replace(" ", "_")}_evaluation.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Evaluation plots saved to: {plot_filename}")

def compare_models(results_dict, save_comparison=True):
    """Compare multiple models and create comparison plots"""
    
    if len(results_dict) < 2:
        print("Need at least 2 models for comparison")
        return
    
    # Extract metrics for comparison
    models = []
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for model_name, metrics in results_dict.items():
        models.append(model_name)
        accuracies.append(metrics['test_accuracy'])
        precisions.append(metrics['classification_report']['weighted avg']['precision'])
        recalls.append(metrics['classification_report']['weighted avg']['recall'])
        f1_scores.append(metrics['classification_report']['weighted avg']['f1-score'])
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame({
        'Model': models,
        'Accuracy': accuracies,
        'Precision': precisions,
        'Recall': recalls,
        'F1-Score': f1_scores
    })
    
    if save_comparison:
        # Create comparison plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(models))
        width = 0.2
        
        ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
        ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
        ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
        ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim(0, 1)
        
        # Add target line
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='Target (80%)')
        
        plt.tight_layout()
        
        # Save comparison plot
        plots_dir = 'output/plots'
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(f'{plots_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save comparison data
        comparison_df.to_csv('output/model_comparison.csv', index=False)
        
        print("Model comparison saved to:")
        print("- output/plots/model_comparison.png")
        print("- output/model_comparison.csv")
    
    print("\nModel Comparison:")
    print("="*50)
    print(comparison_df.to_string(index=False, float_format='%.4f'))
    
    return comparison_df

def save_metrics(metrics, filename='metrics.json'):
    """Save metrics to JSON file"""
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)
    
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    print(f"Metrics saved to: {filepath}")

def load_best_model():
    """Load the best trained model and its metadata"""
    import pickle
    
    try:
        # Load model
        with open('models/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load metadata
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        # Load scaler
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        print("Model, metadata, and scaler loaded successfully!")
        
        return model, metadata, scaler
    
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None

def check_target_accuracy(accuracy, target=0.8):
    """Check if model meets target accuracy"""
    if accuracy >= target:
        print(f"🎉 SUCCESS: Model accuracy ({accuracy:.4f}) meets target ({target:.1%})!")
        return True
    else:
        print(f"⚠️  Model accuracy ({accuracy:.4f}) below target ({target:.1%})")
        print("Suggestions for improvement:")
        print("- Try different hyperparameters")
        print("- Add more features or feature engineering")
        print("- Use ensemble methods")
        print("- Collect more training data")
        return False

def generate_model_summary(results_dict):
    """Generate a comprehensive model summary"""
    summary = {
        'training_summary': {
            'total_models_trained': len(results_dict),
            'best_model': max(results_dict.keys(), 
                            key=lambda x: results_dict[x]['test_accuracy']),
            'best_accuracy': max(results_dict[x]['test_accuracy'] 
                               for x in results_dict.keys()),
            'target_met': max(results_dict[x]['test_accuracy'] 
                            for x in results_dict.keys()) >= 0.8
        },
        'individual_results': results_dict,
        'summary_date': datetime.now().isoformat()
    }
    
    # Save summary
    with open('output/model_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\nTraining Summary:")
    print("="*40)
    print(f"Models trained: {summary['training_summary']['total_models_trained']}")
    print(f"Best model: {summary['training_summary']['best_model']}")
    print(f"Best accuracy: {summary['training_summary']['best_accuracy']:.4f}")
    print(f"Target achieved: {summary['training_summary']['target_met']}")
    print("Full summary saved to: output/model_summary.json")
    
    return summary