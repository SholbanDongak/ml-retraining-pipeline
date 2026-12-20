# ML Retraining Pipeline: drift → PyCaret → MLflow → Flask A/B

Полный production-процесс автоматического переобучения ML-модели при data drift.

## Стек
- Python 3.12
- Airflow 2.10.4 (DAG drift_retraining)
- PyCaret 3.x (AutoML)
- MLflow 3.x (Tracking + Model Registry)
- Flask (A/B роутер)
- scikit-learn 1.4.2

## Запуск

1. python scripts/prepare_data.py — стратифицированное разбиение Iris на train (100) и current (50) с drift
2. mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 0.0.0.0 --port 5050
3. python scripts/pycaret_train.py data/train.csv iris_drift_model Production — модель A
4. python scripts/pycaret_train.py data/current.csv iris_drift_model Staging — модель B
5. python app/app.py — Flask A/B роутер (порт 5001)
6. python scripts/test_flask.py — 100 запросов (50/50 A/B)
7. python scripts/analyze_ab.py — метрики + t-test + chi-square

## Airflow

    export AIRFLOW_HOME=~/ml_retraining/airflow
    airflow db init
    airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com
    cp dags/drift_retraining_dag.py $AIRFLOW_HOME/dags/
    airflow webserver --debug --port 8081
    airflow dags test drift_retraining 2026-12-19

## Результаты A/B теста

| Метрика | Model A (Production) | Model B (Staging) |
|---|---|---|
| accuracy | 0.8400 | 0.9600 |
| precision | 0.8529 | 0.9600 |
| recall | 0.8400 | 0.9600 |
| f1 | 0.8393 | 0.9600 |

- T-test p-value (accuracy): 0.0045 < 0.05 → разница статистически значима
- Chi-square p-value: 0.4220
- Вывод: Model B обучена на drifted-данных и значимо лучше справляется с drifted-тестом. Модель B переведена в Production.

## Демонстрация DAG
- Запуск с drift: check_drift → branch_on_drift → retrain → end (success)
- Запуск без drift: check_drift → branch_on_drift → no_drift → end (success)
- Логи: logs/airflow_dag_run.log, logs/airflow_dag_no_drift.log

## Структура
    .
    ├── dags/                # Airflow DAG
    ├── scripts/             # prepare_data, drift_monitor, pycaret_train, test_flask, analyze_ab
    ├── app/                 # Flask-роутер
    ├── data/                # train.csv / current.csv
    ├── logs/                # predictions.jsonl, airflow_dag_run.log, airflow_dag_no_drift.log
    ├── models/              # best_model.pkl
    ├── .env                 # конфигурация
    └── requirements.txt
## Презентация
https://drive.google.com/file/d/18VZpQJvkNc-iGqU-8GPKJ6P8M6S1kNhR/view?usp=sharing