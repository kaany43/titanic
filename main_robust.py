import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings('ignore')

def create_robust_features(train_df, test_df=None, learned_stats=None):
    """Create features without data leakage - train/test separation"""
    
    if learned_stats is None:
        # Training mode - create features and learn distributions
        df = train_df.copy()
        
        # Title feature
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        df['Title'] = df['Title'].replace(
            ['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir','Jonkheer', 'Dona'], 'Rare')
        df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
        
        # Family features
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['SmallFamily'] = ((df['FamilySize'] >= 2) & (df['FamilySize'] <= 4)).astype(int)
        df['LargeFamily'] = (df['FamilySize'] >= 5).astype(int)
        
        # Deck feature
        df['Deck'] = df['Cabin'].str[0].fillna('U')
        
        # Ticket frequency - ONLY on training data
        df['TicketFreq'] = df.groupby('Ticket')['Ticket'].transform('count')
        
        # Fare per person - ONLY on training data
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        
        # Age features
        df['Age'] = df['Age'].fillna(df['Age'].median())
        df['IsChild'] = (df['Age'] < 16).astype(int)
        df['IsElderly'] = (df['Age'] > 60).astype(int)
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 80], labels=[0, 1, 2, 3, 4]).fillna(2).astype(int)
        
        # Fare category
        df['FareCategory'] = pd.cut(df['Fare'], bins=[0, 7.91, 14.45, 31, 1000], labels=[0, 1, 2, 3]).fillna(1).astype(int)
        
        # Fill missing values
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        
        # Store learned distributions for test set
        learned_stats = {
            'ticket_freq': df.groupby('Ticket')['Ticket'].transform('count').to_dict(),
            'fare_per_person': (df['Fare'] / df['FamilySize']).to_dict(),
            'age_median': df['Age'].median(),
            'fare_median': df['Fare'].median(),
            'embarked_mode': df['Embarked'].mode()[0]
        }
        
        return df, learned_stats
    
    else:
        # Test mode - apply learned distributions
        df = test_df.copy()
        
        # Title feature
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        df['Title'] = df['Title'].replace(
            ['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir','Jonkheer', 'Dona'], 'Rare')
        df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
        
        # Family features
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['SmallFamily'] = ((df['FamilySize'] >= 2) & (df['FamilySize'] <= 4)).astype(int)
        df['LargeFamily'] = (df['FamilySize'] >= 5).astype(int)
        
        # Deck feature
        df['Deck'] = df['Cabin'].str[0].fillna('U')
        
        # Apply learned ticket frequency
        df['TicketFreq'] = df['Ticket'].map(learned_stats['ticket_freq']).fillna(1)
        
        # Apply learned fare per person
        df['FarePerPerson'] = df['Ticket'].map(learned_stats['fare_per_person']).fillna(df['Fare'] / df['FamilySize'])
        
        # Age features using learned median
        df['Age'] = df['Age'].fillna(learned_stats['age_median'])
        df['IsChild'] = (df['Age'] < 16).astype(int)
        df['IsElderly'] = (df['Age'] > 60).astype(int)
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 80], labels=[0, 1, 2, 3, 4]).fillna(2).astype(int)
        
        # Fare category
        df['FareCategory'] = pd.cut(df['Fare'], bins=[0, 7.91, 14.45, 31, 1000], labels=[0, 1, 2, 3]).fillna(1).astype(int)
        
        # Fill missing values using learned stats
        df['Embarked'] = df['Embarked'].fillna(learned_stats['embarked_mode'])
        df['Fare'] = df['Fare'].fillna(learned_stats['fare_median'])
        
        return df

def encode_features_robust(train_df, test_df, categorical_cols):
    """Encode categorical features using OneHotEncoder to handle unseen categories"""
    
    # Prepare categorical data
    train_cat = train_df[categorical_cols].astype(str)
    test_cat = test_df[categorical_cols].astype(str)
    
    # OneHotEncoder with handle_unknown='ignore'
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    train_encoded = encoder.fit_transform(train_cat)
    test_encoded = encoder.transform(test_cat)
    
    # Get feature names
    feature_names = encoder.get_feature_names_out(categorical_cols)
    
    # Create DataFrames
    train_encoded_df = pd.DataFrame(train_encoded, columns=feature_names, index=train_df.index)
    test_encoded_df = pd.DataFrame(test_encoded, columns=feature_names, index=test_df.index)
    
    # Combine with numerical features
    numerical_cols = [col for col in train_df.columns if col not in categorical_cols]
    
    train_final = pd.concat([train_df[numerical_cols], train_encoded_df], axis=1)
    test_final = pd.concat([test_df[numerical_cols], test_encoded_df], axis=1)
    
    return train_final, test_final, encoder

def get_conservative_models():
    """Get conservative models to reduce overfitting"""
    models = {
        'XGBoost': XGBClassifier(
            n_estimators=100,  # Reduced from 300
            learning_rate=0.1,  # Increased for faster convergence
            max_depth=3,       # Reduced from 5-6
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            eval_metric='logloss'
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=100,  # Reduced from 300
            learning_rate=0.1,  # Increased
            max_depth=3,       # Reduced
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbose=-1
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=100,  # Reduced from 300-500
            max_depth=4,       # Much more conservative
            min_samples_split=10,  # More conservative
            min_samples_leaf=5,   # More conservative
            max_features='sqrt',
            random_state=42
        )
    }
    return models

def select_features(X, y, k=15):
    """Select top k features to reduce overfitting"""
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    
    return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selector

def main():
    """Robust Titanic prediction without data leakage"""
    print("Titanic Survival Prediction - Robust Version (No Data Leakage)")
    print("=" * 65)
    
    # Load data
    print("Loading data...")
    train_data = pd.read_csv('data/train.csv')
    test_data = pd.read_csv('data/test.csv')
    
    # Create features without data leakage
    print("Creating features without data leakage...")
    train_features, learned_stats = create_robust_features(train_data)
    test_features = create_robust_features(None, test_data, learned_stats)
    
    # Drop unnecessary columns
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    train_features = train_features.drop(drop_cols, axis=1)
    test_features = test_features.drop(drop_cols, axis=1)
    
    # Add target variable
    train_features['Survived'] = train_data['Survived']
    
    # Prepare data
    X = train_features.drop('Survived', axis=1)
    y = train_features['Survived']
    
    print(f"Training set shape: {X.shape}")
    print(f"Test set shape: {test_features.shape}")
    
    # Encode categorical features robustly
    print("Encoding categorical features robustly...")
    categorical_cols = ['Sex', 'Embarked', 'Title', 'Deck']
    X_encoded, test_encoded, encoder = encode_features_robust(X, test_features, categorical_cols)
    
    print(f"After encoding - Training: {X_encoded.shape}, Test: {test_encoded.shape}")
    
    # Handle any remaining NaN values
    X_encoded = X_encoded.fillna(0)
    test_encoded = test_encoded.fillna(0)
    
    # Feature selection to reduce overfitting
    print("Selecting top features to reduce overfitting...")
    X_selected, feature_selector = select_features(X_encoded, y, k=15)
    test_selected = pd.DataFrame(
        feature_selector.transform(test_encoded), 
        columns=X_selected.columns, 
        index=test_encoded.index
    )
    
    print(f"After feature selection - Training: {X_selected.shape}, Test: {test_selected.shape}")
    print(f"Selected features: {list(X_selected.columns)}")
    
    # Evaluate models with repeated CV
    print("\nEvaluating models with repeated stratified CV...")
    models = get_conservative_models()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_selected, y, cv=cv, scoring='accuracy')
        results[name] = scores.mean()
        print(f"{name} - Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    # Create conservative ensemble
    print("\nCreating conservative ensemble...")
    ensemble = VotingClassifier(
        estimators=list(models.items()),
        voting='soft'
    )
    
    # Evaluate ensemble
    ensemble_scores = cross_val_score(ensemble, X_selected, y, cv=cv, scoring='accuracy')
    print(f"Ensemble - Mean CV Accuracy: {ensemble_scores.mean():.4f} (+/- {ensemble_scores.std() * 2:.4f})")
    
    # Train final model and predict
    print("\nTraining final model and making predictions...")
    ensemble.fit(X_selected, y)
    y_pred = ensemble.predict(test_selected)
    
    # Create submission
    submission = pd.DataFrame({
        'PassengerId': test_data['PassengerId'],
        'Survived': y_pred
    })
    
    submission.to_csv('titanic_submission_robust.csv', index=False)
    print("Robust submission file saved: titanic_submission_robust.csv")
    
    print("\n" + "="*65)
    print("ROBUST MODEL SUMMARY:")
    print("="*65)
    print("FIXED: Data leakage in TicketFreq and FarePerPerson")
    print("FIXED: Used OneHotEncoder to handle unseen categories")
    print("FIXED: Implemented RepeatedStratifiedKFold for robust CV")
    print("FIXED: Reduced model complexity to prevent overfitting")
    print("FIXED: Selected top 15 features to reduce overfitting risk")
    print(f"RESULT: Final CV accuracy: {ensemble_scores.mean():.4f}")
    print("="*65)
    print("This version should perform better on Kaggle due to:")
    print("- No data leakage between train/test")
    print("- Conservative models that generalize better")
    print("- Robust cross-validation")
    print("- Reduced overfitting risk")

if __name__ == "__main__":
    main()
