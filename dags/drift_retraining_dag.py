"""Airflow DAG: drift check -> branch -> retrain."""
import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.dummy import DummyOperator

PROJECT_DIR = os.path.expanduser('~/ml_retraining')

default_args = {
    'owner': 'student',
    'start_date': datetime(2025, 1, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=2),
}

def check_drift_task(**context):
    import sys
    sys.path.insert(0, PROJECT_DIR)
    os.chdir(PROJECT_DIR)
    from scripts.drift_monitor import check_drift
    max_psi, has_drift = check_drift()
    context['ti'].xcom_push(key='max_psi', value=float(max_psi))
    context['ti'].xcom_push(key='has_drift', value=bool(has_drift))
    return has_drift

def branch_task(**context):
    return 'retrain' if context['ti'].xcom_pull(key='has_drift') else 'no_drift'

with DAG('drift_retraining',
         schedule_interval='@daily',
         catchup=False,
         default_args=default_args,
         tags=['ml', 'drift']) as dag:

    start   = DummyOperator(task_id='start')
    check   = PythonOperator(task_id='check_drift', python_callable=check_drift_task)
    branch  = BranchPythonOperator(task_id='branch_on_drift', python_callable=branch_task)
    retrain = BashOperator(
        task_id='retrain',
        bash_command=(
            f'cd {PROJECT_DIR} && source .venv/bin/activate && '
            f'python scripts/pycaret_train.py data/current.csv iris_drift_model Staging'
        ),
    )
    no_drift = DummyOperator(task_id='no_drift')
    end      = DummyOperator(task_id='end')

    start >> check >> branch
    branch >> retrain >> end
    branch >> no_drift >> end
