from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import requests
import json
import os
import traceback

app = Flask(__name__)
app.secret_key = 'diabetes_prediction_secret_key_2024'

# API Configuration
API_URL = 'https://chat.ivislabs.in/api/chat/completions'
API_KEY = 'Bearer sk-44371278273c49fc97847b5e5166bca1'

def load_model_artifacts():
    """Load model artifacts from various possible locations"""
    try:
        current_dir = os.getcwd()
        print(f"Current directory: {current_dir}")
        
        possible_locations = [
            current_dir,
            os.path.join(current_dir, 'model'),
            os.path.join(current_dir, '..', 'model'),
        ]
        
        for location in possible_locations:
            model_path = os.path.join(location, 'model.pkl')
            if os.path.exists(model_path):
                print(f"✅ Found model at: {model_path}")
                
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                
                scaler_path = os.path.join(location, 'scaler.pkl')
                scaler = None
                if os.path.exists(scaler_path):
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    print(f"✅ Found scaler at: {scaler_path}")
                
                features_path = os.path.join(location, 'features.pkl')
                features = ['gender', 'age', 'hypertension', 'heart_disease', 
                           'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']
                if os.path.exists(features_path):
                    with open(features_path, 'rb') as f:
                        features = pickle.load(f)
                    print(f"✅ Found features at: {features_path}")
                
                return {
                    'model': model,
                    'scaler': scaler,
                    'features': features
                }
        
        print("❌ Model file not found. Using fallback rule-based prediction.")
        return None
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        traceback.print_exc()
        return None

# Load artifacts
artifacts = load_model_artifacts()

def rule_based_prediction(data):
    """Fallback rule-based prediction when ML model is not available"""
    score = 0
    
    # BMI risk
    if data['bmi'] > 30:
        score += 30
    elif data['bmi'] > 25:
        score += 15
    
    # HbA1c risk
    if data['HbA1c_level'] > 6.5:
        score += 40
    elif data['HbA1c_level'] > 5.7:
        score += 20
    
    # Blood glucose risk
    if data['blood_glucose_level'] > 180:
        score += 30
    elif data['blood_glucose_level'] > 140:
        score += 15
    
    # Age risk
    if data['age'] > 45:
        score += 10
    
    # Hypertension risk
    if data['hypertension'] == 1:
        score += 10
    
    # Heart disease risk
    if data['heart_disease'] == 1:
        score += 10
    
    probability = min(score / 100, 0.95)
    prediction = 1 if probability > 0.3 else 0
    
    return prediction, probability

def get_ai_suggestions(diabetes_status, patient_data):
    """Get AI-powered suggestions for diabetes management"""
    
    if not diabetes_status:
        return None
    
    # Default recommendations
    default_suggestions = {
        'medicine_reminder': "💊 Take Metformin 500mg twice daily with meals. Set alarms for 8 AM and 8 PM. Never skip doses without consulting your doctor.",
        'diet_plan': "🥗 Follow a low-carb diet: Include leafy greens, lean proteins, whole grains. Avoid sugar, white rice, and processed foods.",
        'exercise': "🏃 Walk 30 minutes daily. Start with 10 minutes, gradually increase. Check blood sugar before and after exercise.",
        'doctor_appointment': "👨‍⚕️ Schedule appointment with endocrinologist within 2 weeks. Regular check-ups every 3 months. Bring your blood sugar log."
    }
    
    # Try to get AI suggestions
    try:
        prompt = f"""
        Patient with diabetes. Provide very short practical advice (1 line each):
        
        Patient Data:
        - Age: {patient_data.get('age')}
        - BMI: {patient_data.get('bmi')}
        - HbA1c: {patient_data.get('HbA1c_level')}%
        - Blood Glucose: {patient_data.get('blood_glucose_level')} mg/dL
        
        Give 4 short recommendations (keep each under 10 words):
        1. Medicine Reminder:
        2. Diet Plan:
        3. Exercise:
        4. Doctor Appointment:
        """
        
        headers = {
            'Authorization': API_KEY,
            'Content-Type': 'application/json'
        }
        
        payload = {
            'model': 'gpt-3.5-turbo',
            'messages': [
                {'role': 'system', 'content': 'You are a diabetes assistant. Give very short, practical advice.'},
                {'role': 'user', 'content': prompt}
            ],
            'temperature': 0.7,
            'max_tokens': 200
        }
        
        response = requests.post(API_URL, headers=headers, json=payload, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            ai_text = result['choices'][0]['message']['content']
            
            # Parse recommendations
            lines = ai_text.split('\n')
            for line in lines:
                if 'medicine' in line.lower():
                    default_suggestions['medicine_reminder'] = line.split(':', 1)[-1].strip()
                elif 'diet' in line.lower():
                    default_suggestions['diet_plan'] = line.split(':', 1)[-1].strip()
                elif 'exercise' in line.lower():
                    default_suggestions['exercise'] = line.split(':', 1)[-1].strip()
                elif 'doctor' in line.lower():
                    default_suggestions['doctor_appointment'] = line.split(':', 1)[-1].strip()
            
    except Exception as e:
        print(f"API Error: {e}")
    
    return default_suggestions

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        print(f"Received prediction request: {data}")
        
        # Prepare features
        features = [
            float(data.get('gender', 0)),
            float(data.get('age', 0)),
            float(data.get('hypertension', 0)),
            float(data.get('heart_disease', 0)),
            float(data.get('smoking_history', 0)),
            float(data.get('bmi', 0)),
            float(data.get('HbA1c_level', 0)),
            float(data.get('blood_glucose_level', 0))
        ]
        
        # Make prediction
        if artifacts and artifacts['model']:
            features_array = np.array(features).reshape(1, -1)
            
            if artifacts['scaler']:
                features_array = artifacts['scaler'].transform(features_array)
            
            prediction = artifacts['model'].predict(features_array)[0]
            probability = artifacts['model'].predict_proba(features_array)[0][1]
        else:
            # Use rule-based prediction
            prediction, probability = rule_based_prediction(data)
        
        print(f"Prediction: {prediction}, Probability: {probability}")
        
        # Determine risk level
        if probability > 0.7:
            risk_level = "High"
        elif probability > 0.3:
            risk_level = "Moderate"
        else:
            risk_level = "Low"
        
        # Get suggestions if diabetic
        suggestions = None
        if prediction == 1:
            suggestions = get_ai_suggestions(True, data)
        
        result = {
            'diabetes': int(prediction),
            'probability': float(probability),
            'risk_level': risk_level,
            'suggestions': suggestions
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Prediction error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """AI Assistant chat endpoint"""
    try:
        user_message = request.json.get('message', '')
        
        headers = {
            'Authorization': API_KEY,
            'Content-Type': 'application/json'
        }
        
        payload = {
            'model': 'gpt-3.5-turbo',
            'messages': [
                {'role': 'system', 'content': 'You are a helpful diabetes assistant. Give short, practical advice in 1-2 sentences.'},
                {'role': 'user', 'content': user_message}
            ],
            'temperature': 0.8,
            'max_tokens': 150
        }
        
        response = requests.post(API_URL, headers=headers, json=payload, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            reply = result['choices'][0]['message']['content']
            return jsonify({'reply': reply})
        else:
            return jsonify({'reply': "Monitor your blood sugar regularly. Eat balanced meals and exercise daily. Consult your doctor for personalized advice."})
    
    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({'reply': "Keep tracking your blood sugar. Stay active and eat healthy. Contact your doctor for specific concerns."})

@app.route('/health-tip', methods=['GET'])
def health_tip():
    tips = [
        "💡 Check blood sugar at the same time daily",
        "🥗 Eat fiber-rich foods: vegetables, legumes, whole grains",
        "💧 Drink 8-10 glasses of water daily",
        "🚶 Take a 10-min walk after meals",
        "😴 Get 7-8 hours of quality sleep",
        "📝 Keep a diabetes log book",
        "👣 Check your feet daily for cuts or blisters",
        "🎯 Maintain healthy weight through diet and exercise"
    ]
    import random
    return jsonify({'tip': random.choice(tips)})

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 Diabetes Prediction Flask App")
    print("=" * 60)
    
    if artifacts:
        print("✅ ML Model loaded successfully!")
    else:
        print("⚠️ Using fallback rule-based prediction")
        print("   To use ML model, run: python train_model.py")
    
    print("\n🌐 Server running at: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)