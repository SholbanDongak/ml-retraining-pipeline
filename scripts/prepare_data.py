from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd
import os

os.makedirs('data', exist_ok=True)
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

# Стратифицированное разбиение: оба набора содержат все 3 класса
train, current = train_test_split(
    df, test_size=0.33, random_state=42, stratify=df['target']
)

# Добавляем drift только в current
current = current.copy()
current['sepal length (cm)'] += 1.5
current['sepal width (cm)']  -= 0.5
current['petal length (cm)'] += 1.0

train.to_csv('data/train.csv', index=False)
current.to_csv('data/current.csv', index=False)

print(f"Train: {len(train)}, Current: {len(current)}")
print(f"Train classes: {train['target'].value_counts().sort_index().to_dict()}")
print(f"Current classes: {current['target'].value_counts().sort_index().to_dict()}")
