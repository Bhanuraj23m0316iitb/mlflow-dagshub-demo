import pandas as pd
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import dagshub

dagshub.init(repo_owner='Bhanuraj23m0316iitb', repo_name='mlflow-dagshub-demo', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/Bhanuraj23m0316iitb/mlflow-dagshub-demo.mlflow")

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model params
max_depth = 2
n_estimators = 10

mlflow.set_experiment("new-experiment")

with mlflow.start_run():
    clf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators)
    clf.fit(X_train, y_train)

    # Predictions & metrics
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Log params & metrics
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", accuracy)

    print(f"Model accuracy: {accuracy}")

    # Save and log confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")

    # Save and log model as artifact
    joblib.dump(clf, "random_forest_model.pkl")
    mlflow.log_artifact("random_forest_model.pkl")

    # Log the script itself
    mlflow.log_artifact(__file__)

    # Tags
    mlflow.set_tag("model", "RandomForestClassifier")
    mlflow.set_tag("developer", "Bhanu")
    mlflow.set_tag("project", "Iris Classification")
