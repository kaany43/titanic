import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

# -------------------------
# 1️⃣ Load data
# -------------------------
train_data = pd.read_csv('data/train.csv')
test_data = pd.read_csv('data/test.csv')

train_len = len(train_data)
combined_data = pd.concat([train_data.drop('Survived', axis=1), test_data], axis=0, ignore_index=True)

# -------------------------
# 2️⃣ Feature Engineering
# -------------------------
# Title feature
combined_data['Title'] = combined_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
combined_data['Title'] = combined_data['Title'].replace(
    ['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir','Jonkheer', 'Dona'], 'Rare')
combined_data['Title'] = combined_data['Title'].replace(['Mlle', 'Ms'], 'Miss')
combined_data['Title'] = combined_data['Title'].replace('Mme', 'Mrs')

# Family features
combined_data['FamilySize'] = combined_data['SibSp'] + combined_data['Parch'] + 1
combined_data['IsAlone'] = (combined_data['FamilySize'] == 1).astype(int)

# Deck feature
combined_data['Deck'] = combined_data['Cabin'].str[0].fillna('U')

# Ticket frequency
combined_data['TicketFreq'] = combined_data.groupby('Ticket')['Ticket'].transform('count')

# Fare per person
combined_data['FarePerPerson'] = combined_data['Fare'] / combined_data['FamilySize']

# AgeGroup feature
combined_data['Age'] = combined_data['Age'].fillna(combined_data['Age'].median())
combined_data['AgeGroup'] = pd.cut(combined_data['Age'], bins=[0,12,18,35,60,80], labels=False)

# Fill missing Embarked & Fare
combined_data['Embarked'] = combined_data['Embarked'].fillna(combined_data['Embarked'].mode()[0])
combined_data['Fare'] = combined_data['Fare'].fillna(combined_data['Fare'].median())

# -------------------------
# 3️⃣ Label Encoding
# -------------------------
cat_cols = ['Sex', 'Embarked', 'Title', 'Deck']
for col in cat_cols:
    le = LabelEncoder()
    combined_data[col] = le.fit_transform(combined_data[col].astype(str))

# -------------------------
# 4️⃣ Train/Test ayır
# -------------------------
train = combined_data.iloc[:train_len, :].copy()
test = combined_data.iloc[train_len:, :].copy()

# Drop unnecessary columns
drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
train = train.drop(drop_cols, axis=1)
test = test.drop(drop_cols, axis=1)

# Add Survived back to train
train['Survived'] = train_data['Survived']

# -------------------------
# 5️⃣ Model + Cross-validation
# -------------------------
X = train.drop('Survived', axis=1)
y = train['Survived']

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')

print("Mean CV Accuracy:", scores.mean())
print("CV Accuracy Scores:", scores)

# -------------------------
# 6️⃣ Train on full train data & predict test set
# -------------------------
model.fit(X, y)
y_pred = model.predict(test.drop('Survived', axis=1, errors='ignore'))

# -------------------------
# 7️⃣ Prepare submission
# -------------------------
submission = pd.DataFrame({
    'PassengerId': test_data['PassengerId'],
    'Survived': y_pred
})

submission.to_csv('titanic_submission.csv', index=False)
print("Submission file saved: titanic_submission.csv")
