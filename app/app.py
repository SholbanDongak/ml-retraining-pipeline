"""Flask-роутер: делит трафик между Production (A) и Staging (B)."""
import os, json, pandas as pd
from datetime import datetime, timezone
from flask import Flask, request, jsonify
from dotenv import load_dotenv
import mlflow.sklearn

load_dotenv()
app = Flask(__name__)

MODEL_NAME    = os.getenv('MODEL_NAME', 'iris_drift_model')
TRAFFIC_SPLIT = float(os.getenv('TRAFFIC_SPLIT', 0.5))
LOG_FILE      = 'logs/predictions.jsonl'
FEATURE_COLS  = ['sepal length (cm)', 'sepal width (cm)',
                 'petal length (cm)', 'petal width (cm)']

os.makedirs('logs', exist_ok=True)

print(f"Loading models for {MODEL_NAME} ...")
model_a = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/Production")
model_b = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/Staging")
print("Models loaded.")

def log_record(rec):
    with open(LOG_FILE, 'a') as f:
        f.write(json.dumps(rec) + '\n')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    user_id    = int(data.get('user_id', 0))
    features   = data['features']
    true_label = data.get('true_label')

    use_a = (user_id % 100) < (TRAFFIC_SPLIT * 100)
    model = model_a if use_a else model_b
    version = 'A' if use_a else 'B'

    df = pd.DataFrame([features])[FEATURE_COLS]
    result = model.predict(df)
    if hasattr(result, 'columns'):
        pred = result['prediction_label'].iloc[0] if 'prediction_label' in result.columns else result.iloc[0, 0]
    else:
        pred = result[0]
    pred = int(pred) if hasattr(pred, 'item') else pred

    log_record({
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'user_id': user_id,
        'model_version': version,
        'features': features,
        'prediction': pred,
        'true_label': true_label,
    })
    return jsonify({'prediction': pred, 'model_version': version})

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
