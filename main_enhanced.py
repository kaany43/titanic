import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings('ignore')

def create_enhanced_features(df):
    """Create enhanced features for better model performance"""
    df = df.copy()
    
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
    
    # Ticket frequency
    df['TicketFreq'] = df.groupby('Ticket')['Ticket'].transform('count')
    
    # Fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    # Age features
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['IsChild'] = (df['Age'] < 16).astype(int)
    df['IsElderly'] = (df['Age'] > 60).astype(int)
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 80], labels=[0, 1, 2, 3, 4]).fillna(2).astype(int)
    
    # Fare category
    df['FareCategory'] = pd.cut(df['Fare'], bins=[0, 7.91, 14.45, 31, 1000], labels=[0, 1, 2, 3]).fillna(1).astype(int)
    
    # Interaction features
    df['Sex_Pclass'] = df['Sex'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Title_Pclass'] = df['Title'].astype(str) + '_' + df['Pclass'].astype(str)
    
    # Fill missing values
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    return df

def get_optimized_models():
    """Get optimized models for ensemble"""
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

def main():
    """Main function to run optimized Titanic prediction"""
    print("Titanic Survival Prediction - Optimized Version")
    print("=" * 50)
    
    # Load data
    print("Loading data...")
    train_data = pd.read_csv('data/train.csv')
    test_data = pd.read_csv('data/test.csv')
    
    train_len = len(train_data)
    combined_data = pd.concat([train_data.drop('Survived', axis=1), test_data], axis=0, ignore_index=True)
    
    # Feature engineering
    print("Creating enhanced features...")
    combined_data = create_enhanced_features(combined_data)
    
    # Label encoding
    print("Encoding categorical features...")
    cat_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'Sex_Pclass', 'Title_Pclass']
    for col in cat_cols:
        le = LabelEncoder()
        combined_data[col] = le.fit_transform(combined_data[col].astype(str))
    
    # Split data
    train = combined_data.iloc[:train_len, :].copy()
    test = combined_data.iloc[train_len:, :].copy()
    
    # Drop unnecessary columns
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    train = train.drop(drop_cols, axis=1)
    test = test.drop(drop_cols, axis=1)
    
    X = train
    y = train_data['Survived']
    
    print(f"Training set shape: {X.shape}")
    print(f"Test set shape: {test.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Evaluate individual models
    print("\nEvaluating individual models...")
    models = get_optimized_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        print(f"{name} - Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    # Optimize XGBoost
    print("\nOptimizing XGBoost...")
    best_xgb, best_score = optimize_xgboost(X, y)
    print(f"Best XGBoost CV Score: {best_score:.4f}")
    
    # Create ensemble
    print("\nCreating ensemble model...")
    ensemble = VotingClassifier(
        estimators=[
            ('xgb', best_xgb),
            ('lgb', models['LightGBM']),
            ('rf', models['RandomForest'])
        ],
        voting='soft'
    )
    
    # Evaluate ensemble
    ensemble_scores = cross_val_score(ensemble, X, y, cv=cv, scoring='accuracy')
    print(f"Ensemble - Mean CV Accuracy: {ensemble_scores.mean():.4f} (+/- {ensemble_scores.std() * 2:.4f})")
    
    # Train final model and predict
    print("\nTraining final model and making predictions...")
    ensemble.fit(X, y)
    y_pred = ensemble.predict(test)
    
    # Create submission
    submission = pd.DataFrame({
        'PassengerId': test_data['PassengerId'],
        'Survived': y_pred
    })
    
    submission.to_csv('titanic_submission_optimized.csv', index=False)
    print("Optimized submission file saved: titanic_submission_optimized.csv")
    
    print("\nPipeline completed successfully!")
    print(f"Final ensemble CV accuracy: {ensemble_scores.mean():.4f}")

if __name__ == "__main__":
    main()
