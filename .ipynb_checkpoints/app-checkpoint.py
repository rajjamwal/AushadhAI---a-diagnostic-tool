from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
from tensorflow.keras.models import load_model
import pandas as pd

# Initialize Flask
app = Flask(__name__)

# Load trained model, scaler, and encoders
model = load_model('model.h5')
scaler = joblib.load('scaler.pkl')
disease_encoder = joblib.load('disease_encoder.pkl')
bp_encoder = joblib.load('bp_encoder.pkl')  # Load Blood Pressure encoder
cholesterol_encoder = joblib.load('cholesterol_encoder.pkl')  # Load Cholesterol Level encoder

# Feature order as per model
FEATURE_ORDER = ['Fever', 'Cough', 'Fatigue', 'Common_Cold', 'Difficulty_in_Breathing', 
                 'Age', 'Male', 'Blood_Pressure', 'Cholesterol_Level', 'Bloating']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract user inputs
        Fever = 1 if request.form['Fever'] == 'Yes' else 0
        Cough = 1 if request.form['Cough'] == 'Yes' else 0
        Fatigue = 1 if request.form['Fatigue'] == 'Yes' else 0
        Common_Cold = 1 if request.form['Common_Cold'] == 'Yes' else 0
        Difficulty_in_Breathing = 1 if request.form['Difficulty_in_Breathing'] == 'Yes' else 0
        Bloating = 1 if request.form['Bloating'] == 'Yes' else 0
        Age = int(request.form['Age'])

        # Handle categorical variables
        Male = 1 if request.form['Gender'] == 'Male' else 0

        # Correctly encode Blood Pressure & Cholesterol using saved encoders
        Blood_Pressure = bp_encoder.transform([request.form['Blood_Pressure']])[0]
        Cholesterol_Level = cholesterol_encoder.transform([request.form['Cholesterol_Level']])[0]

        # Construct DataFrame for model input
        input_data = pd.DataFrame([[Fever, Cough, Fatigue, Common_Cold, Difficulty_in_Breathing, 
                                    Age, Male, Blood_Pressure, Cholesterol_Level, Bloating]],
                                  columns=FEATURE_ORDER)

        # Debugging: Print raw input
        print("\nRaw Input Data:")
        print(input_data)

        # Scale input data
        features_scaled = scaler.transform(input_data)

        print("\nScaled Input Data:")
        print(features_scaled)

        # Make prediction
        prediction_probs = model.predict(features_scaled)
        predicted_class_index = np.argmax(prediction_probs)
        predicted_disease = disease_encoder.inverse_transform([predicted_class_index])[0]

        print(f"\nPredicted Disease: {predicted_disease}, Confidence: {np.max(prediction_probs) * 100:.2f}%")

        return jsonify({
            'prediction': predicted_disease,
            'confidence': float(np.max(prediction_probs)) * 100
        })

    except Exception as e:
        print("Error:", str(e))
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
