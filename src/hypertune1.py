from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import pandas as pd
import mlflow
from mlflow.sklearn import log_model
import os

# Load the Breast Cancer dataset
data = load_breast_cancer(as_frame=True)
if isinstance(data, tuple):
    X, y = data
    y = pd.Series(y, name='target')
else:
    X = data.data
    y = data.target.rename('target')

# Splitting into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creating the RandomForestClassifier model
rf = RandomForestClassifier(random_state=42)

# Defining the parameter grid for GridSearchCV
param_grid = {
    'n_estimators': [10, 50, 100],
    'max_depth': [None, 10, 20, 30]
}

# Applying GridSearchCV
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)


mlflow.set_experiment('breast-cancer-rf-hp')

with mlflow.start_run() as parent:
    grid_search.fit(X_train, y_train)

    # log all the child runs
    for i in range(len(grid_search.cv_results_['params'])):

        with mlflow.start_run(nested=True) as child:
            mlflow.log_params(grid_search.cv_results_["params"][i])
            mlflow.log_metric("accuracy", grid_search.cv_results_["mean_test_score"][i])

    # Displaying the best parameters and the best score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    # Log params
    mlflow.log_params(best_params)

    # Log metrics
    mlflow.log_metric("accuracy", best_score)

    # Log training data
    train_df = X_train.copy()
    train_df['target'] = y_train

    # Save training data to CSV and log as artifact (mlflow.data.from_pandas may not be available)
    train_csv = "train_data.csv"
    train_df.to_csv(train_csv, index=False)
    mlflow.log_artifact(train_csv, artifact_path="training")

    # Log test data
    test_df = X_test.copy()
    test_df['target'] = y_test

    # Save test data to CSV and log as artifact
    test_csv = "test_data.csv"
    test_df.to_csv(test_csv, index=False)
    mlflow.log_artifact(test_csv, artifact_path="testing")

    # Log source code
    mlflow.log_artifact(__file__)

    # Log the best model
    # use the directly imported log_model to avoid attribute access on mlflow
    log_model(grid_search.best_estimator_, "random_forest")

    # Set tags
    mlflow.set_tag("author", "AB")

    print(best_params)
    print(best_score)