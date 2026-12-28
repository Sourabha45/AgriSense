from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

def get_models():
    return {'linear':LogisticRegression(max_iter=1000),'decision_tree':DecisionTreeClassifier(random_state=42),'random_forest':RandomForestClassifier(n_estimators=100,random_state=42),'gradient_boosting':GradientBoostingClassifier(random_state=42),'svm':SVC(),'knn':KNeighborsClassifier()}
def get_model_categories(): return {'linear':'linear','decision_tree':'tree','random_forest':'ensemble','gradient_boosting':'ensemble','svm':'svm','knn':'knn'}
def is_ensemble(model): return isinstance(model,(RandomForestClassifier,GradientBoostingClassifier))
def train_and_score(model,X_train,y_train,X_test,y_test):
    model.fit(X_train,y_train)
    return float(model.score(X_test,y_test))
def compare_models(X_train,y_train,X_test,y_test): return {name:train_and_score(model,X_train,y_train,X_test,y_test) for name,model in get_models().items()}
def rank_models(results): return sorted(results,key=results.get,reverse=True)
