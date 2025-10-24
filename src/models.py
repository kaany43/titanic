import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings('ignore')

def get_models():
    """Get ensemble of models"""
    models = {
        'XGBoost': XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
    }
    return models

def optimize_xgboost(X, y):
    """Optimize XGBoost hyperparameters"""
    param_grid = {
        'n_estimators': [200, 300, 400],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    
    xgb = XGBClassifier(random_state=42, eval_metric='logloss')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = RandomizedSearchCV(
        xgb, param_grid, cv=cv, scoring='accuracy', 
        n_iter=20, random_state=42, n_jobs=-1
    )
    
    grid_search.fit(X, y)
    return grid_search.best_estimator_, grid_search.best_score_

def evaluate_models(X, y):
    """Evaluate all models with cross-validation"""
    models = get_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        results[name] = {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores
        }
        print(f"{name} - Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    return results

def create_ensemble(X, y):
    """Create voting ensemble"""
    models = get_models()
    
    # Create voting classifier
    ensemble = VotingClassifier(
        estimators=list(models.items()),
        voting='soft'
    )
    
    # Evaluate ensemble
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(ensemble, X, y, cv=cv, scoring='accuracy')
    
    print(f"Ensemble - Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    return ensemble

def train_best_model(X, y, test, model_type='ensemble'):
    """Train the best model and make predictions"""
    if model_type == 'ensemble':
        model = create_ensemble(X, y)
    elif model_type == 'xgboost_optimized':
        model, best_score = optimize_xgboost(X, y)
        print(f"Best XGBoost CV Score: {best_score:.4f}")
    else:
        models = get_models()
        model = models[model_type]
    
    # Train on full data
    model.fit(X, y)
    
    # Make predictions
    y_pred = model.predict(test)
    
    return model, y_pred
