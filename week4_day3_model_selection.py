import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

def cross_validate_model(model,X,y,k=5): return cross_val_score(model,X,y,cv=k,scoring='accuracy')
def compute_class_weights(y):
    y=np.asarray(y); classes=np.unique(y)
    return dict(zip(classes,map(float,compute_class_weight(class_weight='balanced',classes=classes,y=y))))
def balance_classes(X,y):
    X=np.asarray(X);y=np.asarray(y);classes,counts=np.unique(y,return_counts=True);rng=np.random.RandomState(42);indices=[]
    for label in classes:
        ix=np.where(y==label)[0]; indices.extend(rng.choice(ix,size=counts.max(),replace=len(ix)<counts.max()))
    return X[indices],y[indices]
def top_feature_importances(model,feature_names,top_n=10): return sorted(zip(feature_names,map(float,model.feature_importances_)),key=lambda item:item[1],reverse=True)[:top_n]
def select_best_model(results): return max(results,key=lambda name:float(np.mean(results[name])))
def build_pipeline(model): return Pipeline([('scaler',StandardScaler()),('model',model)])
def detect_data_quality_issues(df): return {'missing_per_column':df.isnull().sum().to_dict(),'duplicate_rows':int(df.duplicated().sum())}
