import os, sys
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
from pycaret.classification import setup, compare_models, pull, save_model
from dotenv import load_dotenv

load_dotenv()

data_path  = sys.argv[1] if len(sys.argv) > 1 else 'data/train.csv'
model_name = sys.argv[2] if len(sys.argv) > 2 else os.getenv('MODEL_NAME', 'iris_drift_model')
stage      = sys.argv[3] if len(sys.argv) > 3 else 'Staging'

df = pd.read_csv(data_path)

mlflow.set_experiment('pycaret_drift')

with mlflow.start_run(run_name=f'train_{stage}') as run:
    exp = setup(
        data=df,
        target='target',
        session_id=42,
        log_experiment=False,
        verbose=False,
        fold=3,
    )
    best = compare_models(verbose=False)
    metrics = pull().sort_values('Accuracy', ascending=False)
    best_row = metrics.iloc[0]

    mlflow.log_metric('accuracy',  float(best_row['Accuracy']))
    if 'AUC' in best_row:
        mlflow.log_metric('auc', float(best_row['AUC']))
    if 'F1' in best_row:
        mlflow.log_metric('f1', float(best_row['F1']))
    if 'Recall' in best_row:
        mlflow.log_metric('recall', float(best_row['Recall']))
    if 'Prec.' in best_row:
        mlflow.log_metric('precision', float(best_row['Prec.']))

    save_model(best, 'models/best_model')
    model_info = mlflow.sklearn.log_model(
        best,
        name='model',
        skops_trusted_types=[
            'sklearn.metrics._dist_metrics.EuclideanDistance64',
            'sklearn.neighbors._kd_tree.KDTree',
        ],
    )

    run_id = run.info.run_id
    print(f"RUN_ID={run_id}")

# --- Регистрация в MLflow 3 через register_model ---
import mlflow
mv = mlflow.register_model(
    model_uri=model_info.model_uri,   # models:/<model_id>
    name=model_name,
)
print(f"Created version {mv.version}")

client = MlflowClient()
client.transition_model_version_stage(
    name=model_name,
    version=mv.version,
    stage=stage,
    archive_existing_versions=(stage == 'Production'),
)
print(f"Version {mv.version} -> {stage}")
