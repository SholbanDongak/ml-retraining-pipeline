"""PSI по каждому признаку. Возвращает max PSI и флаг drift."""
import pandas as pd
import numpy as np

def calculate_psi(expected, actual, buckets=10):
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    exp_pct = np.histogram(expected, breakpoints)[0] / len(expected)
    act_pct = np.histogram(actual, breakpoints)[0] / len(actual)
    exp_pct = np.where(exp_pct == 0, 1e-4, exp_pct)
    act_pct = np.where(act_pct == 0, 1e-4, act_pct)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

def check_drift(train_path='data/train.csv',
                current_path='data/current.csv',
                threshold=0.2):
    train = pd.read_csv(train_path)
    current = pd.read_csv(current_path)
    features = [c for c in train.columns if c != 'target']

    results = {}
    max_psi = 0.0
    for col in features:
        psi = calculate_psi(train[col].values, current[col].values)
        results[col] = psi
        max_psi = max(max_psi, psi)

    for col, psi in results.items():
        print(f"{col}: PSI = {psi:.4f}")
    print(f"Max PSI: {max_psi:.4f} | threshold: {threshold}")
    print(f"DRIFT DETECTED: {max_psi > threshold}")
    return max_psi, max_psi > threshold

if __name__ == '__main__':
    check_drift()
