"""Отправляет 100 тестовых запросов в Flask и печатает результаты."""
import requests, pandas as pd

df = pd.read_csv('data/current.csv')
cols = [c for c in df.columns if c != 'target']

for i in range(100):
    row = df.iloc[i % len(df)]
    payload = {
        'user_id': i,
        'features': {c: float(row[c]) for c in cols},
        'true_label': int(row['target']),
    }
    r = requests.post('http://localhost:5001/predict', json=payload).json()
    if i % 10 == 0:
        print(f"user_id={i:3d} -> version={r['model_version']} pred={r['prediction']}")
print("Done.")
