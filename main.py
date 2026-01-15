import pandas as pd
import dill
from flask import Flask, request, jsonify
import os

app = Flask(__name__)

# Загрузка модели с обработкой ошибок
try:
    model_path = os.path.join('C:/users/VadimSZ/PythonProject/Loan_authorization/models', 'credit_pkl.pkl')
    with open(model_path, 'rb') as file:
        loaded_data = dill.load(file)
    model = loaded_data['model']
except Exception as e:
    print(f"Ошибка при загрузке модели: {str(e)}")
    model = None

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Проверка наличия необходимых полей (пример)
        required_fields = ['pre_since_confirmed_16', 'pre_loans6090_3']  # Замените на реальные поля
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400

        features = pd.DataFrame([data])
        prediction = model.predict_proba(features)[:, 1][0]
        return jsonify({'prediction': float(prediction)})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=True)