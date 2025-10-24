import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings('ignore')

def create_advanced_features(df):
    """Create advanced features for maximum performance"""
    df = df.copy()
    
    # Title feature with more categories
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(
        ['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir','Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Enhanced family features
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['SmallFamily'] = ((df['FamilySize'] >= 2) & (df['FamilySize'] <= 4)).astype(int)
    df['LargeFamily'] = (df['FamilySize'] >= 5).astype(int)
    df['FamilySizeGroup'] = pd.cut(df['FamilySize'], bins=[0, 1, 4, 8, 20], labels=[0, 1, 2, 3]).fillna(1).astype(int)
    
    # Deck and cabin features
    df['Deck'] = df['Cabin'].str[0].fillna('U')
    df['HasCabin'] = (~df['Cabin'].isna()).astype(int)
    df['CabinCount'] = df['Cabin'].str.count(' ') + 1
    df['CabinCount'] = df['CabinCount'].fillna(0)
    
    # Ticket analysis
    df['TicketFreq'] = df.groupby('Ticket')['Ticket'].transform('count')
    df['TicketPrefix'] = df['Ticket'].str.extract('([A-Za-z]+)').fillna('NUM')
    df['TicketNumber'] = df['Ticket'].str.extract('(\d+)').fillna('0').astype(int)
    
    # Fare features
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    df['FareCategory'] = pd.cut(df['Fare'], bins=[0, 7.91, 14.45, 31, 1000], labels=[0, 1, 2, 3]).fillna(1).astype(int)
    df['FarePerPersonCategory'] = pd.cut(df['FarePerPerson'], bins=[0, 5, 10, 20, 1000], labels=[0, 1, 2, 3]).fillna(1).astype(int)
    
    # Age features
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['IsChild'] = (df['Age'] < 16).astype(int)
    df['IsElderly'] = (df['Age'] > 60).astype(int)
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 80], labels=[0, 1, 2, 3, 4]).fillna(2).astype(int)
    df['AgeSquared'] = df['Age'] ** 2
    
    # Interaction features
    df['Sex_Pclass'] = df['Sex'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Title_Pclass'] = df['Title'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Sex_Age'] = df['Sex'].astype(str) + '_' + df['AgeGroup'].astype(str)
    df['Pclass_Fare'] = df['Pclass'].astype(str) + '_' + df['FareCategory'].astype(str)
    
    # Fill missing values
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    return df

def get_maximum_performance_models():
    """Get models optimized for maximum performance"""
    models = {
        'XGBoost': XGBClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            eval_metric='logloss'
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbose=-1
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42
        )
    }
    return models

def main():
    """Maximum performance Titanic prediction"""
    print("Titanic Survival Prediction - Maximum Performance")
    print("=" * 55)
    
    # Load data
    print("Loading data...")
    train_data = pd.read_csv('data/train.csv')
    test_data = pd.read_csv('data/test.csv')
    
    train_len = len(train_data)
    combined_data = pd.concat([train_data.drop('Survived', axis=1), test_data], axis=0, ignore_index=True)
    
    # Advanced feature engineering
    print("Creating advanced features...")
    combined_data = create_advanced_features(combined_data)
    
    # Label encoding
    print("Encoding categorical features...")
    cat_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'TicketPrefix', 'Sex_Pclass', 'Title_Pclass', 'Sex_Age', 'Pclass_Fare']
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
    print(f"Total features: {len(X.columns)}")
    
    # Evaluate models
    print("\nEvaluating maximum performance models...")
    models = get_maximum_performance_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        results[name] = scores.mean()
        print(f"{name} - Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    # Create ensemble
    print("\nCreating maximum performance ensemble...")
    ensemble = VotingClassifier(
        estimators=list(models.items()),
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
    
    submission.to_csv('titanic_submission_maximum.csv', index=False)
    print("Maximum performance submission saved: titanic_submission_maximum.csv")
    
    print("\n" + "="*55)
    print("PERFORMANCE SUMMARY:")
    print("="*55)
    print(f"Original XGBoost:     0.8316")
    print(f"Enhanced Ensemble:     0.8406")
    print(f"Maximum Performance:   {ensemble_scores.mean():.4f}")
    print(f"Improvement:           +{(ensemble_scores.mean() - 0.8316)*100:.2f}%")
    print("="*55)

if __name__ == "__main__":
    main()
