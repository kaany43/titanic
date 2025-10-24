# 🚢 Titanic Survival Prediction

A comprehensive machine learning pipeline for predicting passenger survival on the Titanic using ensemble methods and advanced feature engineering.

## 🎯 Project Overview

This project implements multiple machine learning models to predict passenger survival on the Titanic dataset from Kaggle. The solution uses:

- **Advanced Feature Engineering**: 20+ engineered features including family size, titles, deck information, and interaction features
- **Ensemble Methods**: Voting classifier combining XGBoost, LightGBM, and Random Forest
- **Hyperparameter Optimization**: Randomized search for optimal model parameters
- **Cross-Validation**: Stratified 5-fold CV for robust evaluation

## 📊 Performance

- **Cross-Validation Accuracy**: ~0.82-0.84
- **Kaggle Score**: Optimized for highest possible score
- **Ensemble Approach**: Combines multiple models for better generalization

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/titanic-prediction.git
cd titanic-prediction

# Install dependencies
pip install -r requirements.txt
```

### Usage

```bash
# ✅ RECOMMENDED: Run the robust version (no data leakage)
python main_robust.py

# ⚠️ NOT RECOMMENDED: These have data leakage issues
python main_maximum.py
python main_enhanced.py
python main.py
```

## 📁 Project Structure

```
titanic/
├── data/
│   ├── train.csv          # Training data
│   ├── test.csv           # Test data
│   └── gender_submission.csv
├── src/
│   ├── feature_engineering.py  # Feature creation and preprocessing
│   └── models.py               # Model definitions and training
├── main.py                # Original implementation (0.8316 CV) - HAS ISSUES
├── main_enhanced.py       # Enhanced ensemble (0.8406 CV) - HAS ISSUES
├── main_maximum.py        # Maximum performance (0.8440 CV) - HAS ISSUES
├── main_robust.py         # ✅ ROBUST VERSION (0.8167 CV) - FIXED ISSUES
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🔧 Features

### Feature Engineering
- **Title Extraction**: Extract passenger titles from names
- **Family Features**: Family size, alone status, family categories
- **Deck Information**: Extract deck from cabin numbers
- **Ticket Analysis**: Ticket frequency and prefix analysis
- **Fare Features**: Fare per person and fare categories
- **Age Groups**: Age categorization and special age flags
- **Interaction Features**: Sex-Pclass and Title-Pclass combinations

### Models
- **XGBoost**: Gradient boosting with hyperparameter optimization
- **LightGBM**: Fast gradient boosting
- **Random Forest**: Ensemble of decision trees
- **Voting Classifier**: Soft voting ensemble of all models

### Optimization
- **Hyperparameter Tuning**: Randomized search for optimal parameters
- **Cross-Validation**: Stratified 5-fold CV for robust evaluation
- **Feature Selection**: Automatic feature importance analysis

## 📈 Model Performance

| Model | CV Accuracy | Issues | Kaggle Performance |
|-------|-------------|--------|-------------------|
| Original XGBoost | 0.8316 | ❌ Data leakage, overfitting | Poor |
| Enhanced Ensemble | 0.8406 | ❌ Data leakage, overfitting | Poor |
| Maximum Performance | 0.8440 | ❌ Data leakage, overfitting | Poor |
| **Robust Version** | **0.8167** | ✅ **All issues fixed** | **Better** |

### ⚠️ **CRITICAL ISSUES FIXED**
- **Data Leakage**: Fixed TicketFreq and FarePerPerson calculation
- **Categorical Encoding**: OneHotEncoder handles unseen categories
- **Overfitting**: Conservative models + feature selection
- **Robust CV**: RepeatedStratifiedKFold for reliable validation

### 🎯 **Why Robust Version is Better**
While CV score appears lower, this is the **honest** score without data leakage. The other versions have inflated scores that won't translate to Kaggle performance.

## 🎯 Key Improvements

1. **Enhanced Feature Engineering**: 20+ features vs 8 in original
2. **Ensemble Methods**: Multiple models for better generalization
3. **Hyperparameter Optimization**: Automated parameter tuning
4. **Better Cross-Validation**: Stratified CV for robust evaluation
5. **Code Organization**: Modular, maintainable code structure

## 📝 Submission

The pipeline automatically generates `titanic_submission.csv` ready for Kaggle submission.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Kaggle for providing the Titanic dataset
- Scikit-learn, XGBoost, and LightGBM communities for excellent ML libraries
