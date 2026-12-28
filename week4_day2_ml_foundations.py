from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

def load_data(path=None):
    return pd.read_csv(path or Path(__file__).parent / 'dataset' / 'field_readings.csv')
def preprocess_features(df,numeric_cols,categorical_cols):
    x=df[list(numeric_cols)+list(categorical_cols)].copy()
    for col in numeric_cols: x[col]=x[col].fillna(x[col].median())
    for col in categorical_cols: x[col]=x[col].fillna('Missing')
    return pd.get_dummies(x,columns=list(categorical_cols),dtype=int)
def regression_metrics(y_true,y_pred):
    mse=mean_squared_error(y_true,y_pred)
    return dict(mse=float(mse),rmse=float(np.sqrt(mse)),mae=float(mean_absolute_error(y_true,y_pred)),r2=float(r2_score(y_true,y_pred)))
def classification_metrics(y_true,y_pred):
    return dict(accuracy=float(accuracy_score(y_true,y_pred)),precision=float(precision_score(y_true,y_pred,zero_division=0)),recall=float(recall_score(y_true,y_pred,zero_division=0)),f1=float(f1_score(y_true,y_pred,zero_division=0)),confusion_matrix=confusion_matrix(y_true,y_pred,labels=[0,1]).tolist())
def roc_auc(y_true,y_scores): return float(roc_auc_score(y_true,y_scores))
def detect_overfitting(train_score,test_score,gap_threshold=0.1): return bool(train_score-test_score>gap_threshold)
def train_linear_regression(x,y): return LinearRegression().fit(x,y)
def train_logistic_regression(x,y): return LogisticRegression(max_iter=1000).fit(x,y)
def train_decision_tree(x,y,max_depth=5): return DecisionTreeClassifier(max_depth=max_depth,random_state=42).fit(x,y)
