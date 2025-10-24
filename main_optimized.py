import pandas as pd
import numpy as np
from src.feature_engineering import prepare_data
from src.models import evaluate_models, train_best_model
import os

def main():
    """Main function to run the Titanic prediction pipeline"""
    print("Titanic Survival Prediction Pipeline")
    print("=" * 50)
    
    # Prepare data
    print("Preparing data...")
    train, test, y_train, label_encoders = prepare_data('data/train.csv', 'data/test.csv')
    
    print(f"Training set shape: {train.shape}")
    print(f"Test set shape: {test.shape}")
    print(f"Features: {list(train.columns)}")
    
    # Evaluate models
    print("\nEvaluating models...")
    results = evaluate_models(train, y_train)
    
    # Find best individual model
    best_model_name = max(results.keys(), key=lambda x: results[x]['mean_score'])
    print(f"\nBest individual model: {best_model_name} ({results[best_model_name]['mean_score']:.4f})")
    
    # Train ensemble model
    print("\nTraining ensemble model...")
    ensemble_model, y_pred = train_best_model(train, y_train, test, 'ensemble')
    
    # Create submission
    print("\nCreating submission file...")
    test_data = pd.read_csv('data/test.csv')
    submission = pd.DataFrame({
        'PassengerId': test_data['PassengerId'],
        'Survived': y_pred
    })
    
    submission.to_csv('titanic_submission.csv', index=False)
    print("Submission file saved: titanic_submission.csv")
    
    # Feature importance (if available)
    if hasattr(ensemble_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': train.columns,
            'importance': ensemble_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10))
    
    print("\nPipeline completed successfully!")

if __name__ == "__main__":
    main()
