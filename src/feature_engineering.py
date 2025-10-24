import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import re

def extract_title(name):
    """Extract title from passenger name"""
    title_search = re.search(' ([A-Za-z]+)\.', name)
    if title_search:
        return title_search.group(1)
    return ""

def create_features(df):
    """Create engineered features for the Titanic dataset"""
    df = df.copy()
    
    # Title feature
    df['Title'] = df['Name'].apply(extract_title)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir','Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Family features
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['SmallFamily'] = ((df['FamilySize'] >= 2) & (df['FamilySize'] <= 4)).astype(int)
    df['LargeFamily'] = (df['FamilySize'] >= 5).astype(int)
    
    # Deck feature
    df['Deck'] = df['Cabin'].str[0].fillna('U')
    
    # Ticket frequency and prefix
    df['TicketFreq'] = df.groupby('Ticket')['Ticket'].transform('count')
    df['TicketPrefix'] = df['Ticket'].str.extract('([A-Za-z]+)').fillna('NUM')
    
    # Fill missing values first
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Age'] = df['Age'].fillna(df['Age'].median())
    
    # Fare features
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    df['FareCategory'] = pd.cut(df['Fare'], bins=[0, 7.91, 14.45, 31, 1000], labels=[0, 1, 2, 3]).astype(int)
    
    # Age features
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 80], labels=[0, 1, 2, 3, 4]).astype(int)
    df['IsChild'] = (df['Age'] < 16).astype(int)
    df['IsElderly'] = (df['Age'] > 60).astype(int)
    
    # Interaction features
    df['Sex_Pclass'] = df['Sex'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Title_Pclass'] = df['Title'].astype(str) + '_' + df['Pclass'].astype(str)
    
    # Fill missing values
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    return df

def encode_categorical_features(df, cat_cols):
    """Encode categorical features"""
    df = df.copy()
    label_encoders = {}
    
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    return df, label_encoders

def prepare_data(train_path, test_path):
    """Prepare and preprocess the data"""
    # Load data
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    
    train_len = len(train_data)
    combined_data = pd.concat([train_data.drop('Survived', axis=1), test_data], axis=0, ignore_index=True)
    
    # Feature engineering
    combined_data = create_features(combined_data)
    
    # Encode categorical features
    cat_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'TicketPrefix', 'Sex_Pclass', 'Title_Pclass']
    combined_data, label_encoders = encode_categorical_features(combined_data, cat_cols)
    
    # Split back to train and test
    train = combined_data.iloc[:train_len, :].copy()
    test = combined_data.iloc[train_len:, :].copy()
    
    # Drop unnecessary columns
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    train = train.drop(drop_cols, axis=1)
    test = test.drop(drop_cols, axis=1)
    
    return train, test, train_data['Survived'], label_encoders
