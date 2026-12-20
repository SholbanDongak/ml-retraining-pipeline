"""Анализ A/B: метрики + t-test + chi-square."""
import json, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.stats import ttest_ind, chi2_contingency

records = [json.loads(l) for l in open('logs/predictions.jsonl')]
df = pd.DataFrame(records)
df = df[df['true_label'].notna()]

scores = {}
for v in ['A', 'B']:
    sub = df[df['model_version'] == v]
    if len(sub) == 0:
        print(f"Model {v}: no data")
        continue
    y_t = sub['true_label'].astype(int).values
    y_p = sub['prediction'].astype(int).values
    scores[v] = {
        'n': len(sub),
        'accuracy':  accuracy_score(y_t, y_p),
        'precision': precision_score(y_t, y_p, average='weighted', zero_division=0),
        'recall':    recall_score(y_t, y_p, average='weighted', zero_division=0),
        'f1':        f1_score(y_t, y_p, average='weighted', zero_division=0),
    }
    print(f"\n=== Model {v} (n={len(sub)}) ===")
    for k, val in scores[v].items():
        if k != 'n': print(f"  {k}: {val:.4f}")

# Статистическая значимость по accuracy (бинарный признак correct/incorrect)
if 'A' in scores and 'B' in scores:
    a_correct = (df[df['model_version']=='A']['prediction'] == df[df['model_version']=='A']['true_label']).astype(int)
    b_correct = (df[df['model_version']=='B']['prediction'] == df[df['model_version']=='B']['true_label']).astype(int)
    t, p = ttest_ind(a_correct, b_correct)
    print(f"\nT-test p-value (accuracy): {p:.4f}")

    ct = pd.crosstab(df['model_version'], df['prediction'])
    chi2, p_chi, _, _ = chi2_contingency(ct)
    print(f"Chi-square p-value: {p_chi:.4f}")

    winner = 'B' if scores['B']['accuracy'] > scores['A']['accuracy'] else 'A'
    significant = p < 0.05
    print(f"\nConclusion: winner={winner}, significant={significant}")
