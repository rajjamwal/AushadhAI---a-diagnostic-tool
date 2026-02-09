from flask import Flask, request, jsonify, render_template, redirect, url_for, session
import joblib
import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from werkzeug.utils import secure_filename
from flask_socketio import SocketIO
from flask import send_from_directory
from PIL import Image


# Initialize Flask app
app = Flask(__name__)
app.secret_key = "your_secret_key_here"  # Required for session management

socketio = SocketIO(app)
# Configure upload folder and allowed extensions
UPLOAD_FOLDER = 'uploads'
CASES_FOLDER = 'cases'
MEMBERS_DB = 'members_database.json'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['CASES_FOLDER'] = CASES_FOLDER

# Ensure the upload and cases folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CASES_FOLDER, exist_ok=True)

# Create a cases database JSON file if it doesn't exist
CASES_DB = os.path.join(CASES_FOLDER, 'cases_database.json')
if not os.path.exists(CASES_DB):
    with open(CASES_DB, 'w') as f:
        json.dump([], f)

# Create a members database JSON file if it doesn't exist
if not os.path.exists(MEMBERS_DB):
    with open(MEMBERS_DB, 'w') as f:
        json.dump([], f)

# Load models and encoders
model1 = load_model('model.h5')
scaler = joblib.load('scaler.pkl')
disease_encoder = joblib.load('disease_encoder.pkl')
bp_encoder = joblib.load('bp_encoder.pkl')
cholesterol_encoder = joblib.load('cholesterol_encoder.pkl')

cnn_model = load_model('densenet_xray_model.h5')
class_mapping = joblib.load('densenet_class_mapping.pkl')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess the image for prediction."""
    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Normalize pixel values to [0, 1]
    return img_array

def save_case(case_data):
    """Save a case to the database."""
    with open(CASES_DB, 'r') as f:
        cases = json.load(f)
    
    cases.append(case_data)
    
    with open(CASES_DB, 'w') as f:
        json.dump(cases, f, indent=4)

def get_pending_cases():
    """Get cases pending doctor validation."""
    with open(CASES_DB, 'r') as f:
        cases = json.load(f)
    
    return [case for case in cases if case.get('doctor_validation') is None]

def update_case(case_id, doctor_validation):
    """Update a case with doctor's validation."""
    with open(CASES_DB, 'r') as f:
        cases = json.load(f)
    
    for case in cases:
        if case['case_id'] == case_id:
            case['doctor_validation'] = doctor_validation
            case['validated_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            break
    
    with open(CASES_DB, 'w') as f:
        json.dump(cases, f, indent=4)

def get_member(aadhaar_id):
    """Get member data by Aadhaar ID."""
    with open(MEMBERS_DB, 'r') as f:
        members = json.load(f)
    
    return next((member for member in members if member['aadhaar_id'] == aadhaar_id), None)

def save_member(member_data):
    """Save member data to the database."""
    with open(MEMBERS_DB, 'r') as f:
        members = json.load(f)
    
    members.append(member_data)
    
    with open(MEMBERS_DB, 'w') as f:
        json.dump(members, f, indent=4)

# Add these routes
@app.route('/send_drone_notification', methods=['POST'])
def send_drone_notification():
    data = request.json
    
    # Add additional fields to the data
    data['medicine'] = data.get('medicine', 'Unknown Medicine')  # Ensure medicine field exists
    data['patient_name'] = data.get('patient_name', 'Unknown Patient')  # Ensure patient name exists
    data['status'] = 'Pending'  # Add a status field
    
    # Store in pharmacy database
    with open('pharmacy_orders.json', 'a') as f:
        f.write(json.dumps(data) + '\n')
    
    # Send real-time update
    socketio.emit('new_order', data)
    return jsonify(success=True)

@socketio.on('connect')
def handle_connect():
    # Send existing orders on connect
    with open('pharmacy_orders.json', 'r') as f:
        for line in f:
            socketio.emit('new_order', json.loads(line))

# Add these routes to app.py

@app.route('/pharmacy_login', methods=['GET', 'POST'])
def pharmacy_login():
    """Pharmacy login page."""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # For demo purposes, use hardcoded credentials
        if username == 'pharmacy' and password == 'pharmacy123':
            session['pharmacy_logged_in'] = True
            return redirect(url_for('pharmacy_interface'))
        else:
            return render_template('pharmacy_login.html', error='Invalid username or password')
    
    return render_template('pharmacy_login.html')

@app.route('/pharmacy_interface')
def pharmacy_interface():
    """Pharmacy interface to view all orders."""
    if not session.get('pharmacy_logged_in'):
        return redirect(url_for('pharmacy_login'))
    
    # Load pharmacy orders from the JSON file
    orders = []
    if os.path.exists('pharmacy_orders.json'):
        with open('pharmacy_orders.json', 'r') as f:
            for line in f:
                orders.append(json.loads(line))
    
    return render_template('pharmacy_interface.html', orders=orders)

@app.route('/pharmacy_logout')
def pharmacy_logout():
    """Log out the pharmacy user."""
    session.pop('pharmacy_logged_in', None)
    return redirect(url_for('home'))

@app.route('/pharmacy_order/<case_id>')
def pharmacy_order(case_id):
    """Pharmacy interface to view order details."""
    if not session.get('member_logged_in'):
        return redirect(url_for('member_login'))
    
    # Get case details
    with open(CASES_DB, 'r') as f:
        cases = json.load(f)
    
    case = next((c for c in cases if c['case_id'] == case_id), None)
    
    if not case:
        return "Order not found", 404
    
    return render_template('pharmacy_order.html', case=case)

@app.route('/confirm_order/<case_id>', methods=['POST'])
def confirm_order(case_id):
    """Confirm an order, dispatch the drone, and remove it from the database."""
    try:
        # Load all orders from the JSON file
        orders = []
        if os.path.exists('pharmacy_orders.json'):
            with open('pharmacy_orders.json', 'r') as f:
                orders = [json.loads(line) for line in f]
        
        # Find the order to confirm
        order_to_confirm = next((order for order in orders if order['case_id'] == case_id), None)
        
        if not order_to_confirm:
            return jsonify(success=False, error='Order not found'), 404
        
        # Update the order status to "Confirmed"
        order_to_confirm['status'] = 'Confirmed'
        
        # Remove the confirmed order from the list
        orders = [order for order in orders if order['case_id'] != case_id]
        
        # Save the updated orders back to the JSON file
        with open('pharmacy_orders.json', 'w') as f:
            for order in orders:
                f.write(json.dumps(order) + '\n')
        
        # Simulate drone dispatch (you can add actual drone logic here)
        print(f"ड्रोन ऑर्डर {case_id} के लिए रवाना किया गया!")
        
        return jsonify(success=True, message='Order confirmed and drone dispatched')
    
    except Exception as e:
        return jsonify(success=False, error=str(e)), 500

@app.route('/')
def home():
    """Front page with options for doctor and patient login."""
    return render_template('index.html')

@app.route('/member_dashboard')
def member_dashboard():
    """Member dashboard with cases."""
    if not session.get('member_logged_in'):
        return redirect(url_for('member_login'))
    
    # Get member's cases
    with open(CASES_DB, 'r') as f:
        all_cases = json.load(f)
    
    member_cases = [case for case in all_cases 
                   if case.get('aadhaar_id') == session.get('aadhaar_id')]
    
    return render_template('member_dashboard.html', cases=member_cases)
# Keep all other routes same as before
    
@app.route('/member_register', methods=['GET', 'POST'])
def member_register():
    """Member registration page."""
    if request.method == 'POST':
        aadhaar_id = request.form.get('aadhaar_id')
        name = request.form.get('name')
        age = request.form.get('age')
        gender = request.form.get('gender')

        # Check if member already exists
        if get_member(aadhaar_id):
            return render_template('member_register.html', error='यह आधार ID पहले से पंजीकृत है')

        # Save new member
        member_data = {
            'aadhaar_id': aadhaar_id,
            'name': name,
            'age': age,
            'gender': gender,
            'registered_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'cases': []
        }
        save_member(member_data)

        # Log the user in after registration
        session['member_logged_in'] = True
        session['aadhaar_id'] = aadhaar_id
        return redirect(url_for('member_dashboard'))
    
    return render_template('member_register.html')

@app.route('/member_login', methods=['GET', 'POST'])
def member_login():
    """Member login page."""
    if request.method == 'POST':
        aadhaar_id = request.form.get('aadhaar_id')
        member = get_member(aadhaar_id)
        
        if member:
            session['member_logged_in'] = True
            session['aadhaar_id'] = aadhaar_id
            return redirect(url_for('member_dashboard'))
        else:
            return render_template('member_login.html', error='अमान्य आधार ID')
    
    return render_template('member_login.html')
    
@app.route('/logout')
def logout():
    """Log out the user and redirect to the front page."""
    session.clear()  # Clear all session data
    return redirect(url_for('home'))  # Redirect to the front page


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract user inputs for model 1
        Temperature = float(request.form['Temperature'])  # Numeric temperature
        Cough = int(request.form['Cough'])  # Encoded cough type
        Fatigue = int(request.form['Fatigue'])
        Common_Cold = int(request.form['Common_Cold'])
        Difficulty_in_Breathing = int(request.form['Difficulty_in_Breathing'])
        Bloating = int(request.form['Bloating'])
        Age = int(request.form['Age'])

        # Handle categorical variables
        Male = 1 if request.form['Gender'] == 'Male' else 0

        # Correctly encode Blood Pressure & Cholesterol using saved encoders
        Blood_Pressure = bp_encoder.transform([request.form['Blood_Pressure']])[0]
        Cholesterol_Level = cholesterol_encoder.transform([request.form['Cholesterol_Level']])[0]

        # Construct DataFrame for model input
        input_data = pd.DataFrame([[Temperature, Cough, Fatigue, Common_Cold, Difficulty_in_Breathing,
                                    Age, Male, Blood_Pressure, Cholesterol_Level, Bloating]],
                                  columns=['Temperature', 'Cough', 'Fatigue', 'Common_Cold', 
                                           'Difficulty_in_Breathing', 'Age', 'Male', 
                                           'Blood_Pressure', 'Cholesterol_Level', 'Bloating'])

        # Scale input data for model 1
        features_scaled = scaler.transform(input_data)

        # Make prediction with model 1
        prediction_probs = model1.predict(features_scaled)
        predicted_class_index = np.argmax(prediction_probs)
        predicted_disease = disease_encoder.inverse_transform([predicted_class_index])[0]
        confidence = float(np.max(prediction_probs)) * 100

        # Store the prediction in session for case creation
        session['symptom_prediction'] = {
            'inputs': {
                'Temperature': Temperature,
                'Cough': request.form['Cough'],  # Store original cough value (not encoded)
                'Fatigue': Fatigue,
                'Common_Cold': Common_Cold,
                'Difficulty_in_Breathing': Difficulty_in_Breathing,
                'Age': Age,
                'Gender': request.form['Gender'],
                'Blood_Pressure': request.form['Blood_Pressure'],
                'Cholesterol_Level': request.form['Cholesterol_Level'],
                'Bloating': Bloating
            },
            'prediction': predicted_disease,
            'confidence': confidence
        }

        return jsonify({
            'prediction': predicted_disease,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({'error': str(e)})

        
@app.route('/predict_image', methods=['POST'])
def predict_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['image']
    if not file or file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # 1. Secure file handling
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        app.logger.info(f"File saved to: {filepath}")

        # 2. Robust preprocessing
        try:
            img = Image.open(filepath)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img, dtype=np.float32) / 255.0
            if img_array.shape != (224, 224, 3):
                raise ValueError(f"Invalid shape: {img_array.shape}")
        except Exception as e:
            app.logger.error(f"Preprocessing failed: {str(e)}")
            return jsonify({'error': 'Invalid image format'}), 400

        # 3. Validate model input
        input_tensor = np.expand_dims(img_array, axis=0)
        if input_tensor.shape != (1, 224, 224, 3):
            return jsonify({'error': f"Bad input shape: {input_tensor.shape}"}), 400

        # 4. Predict with error handling
        try:
            pneumonia_prob = float(cnn_model.predict(input_tensor, verbose=0)[0][0])
            normal_prob = 1 - pneumonia_prob
            app.logger.info(f"Raw probabilities - Normal: {normal_prob:.4f}, Pneumonia: {pneumonia_prob:.4f}")
        except Exception as e:
            app.logger.error(f"Prediction failed: {str(e)}")
            return jsonify({'error': 'Model prediction error'}), 500

        # 5. Apply threshold (0.3 is medical standard)
        THRESHOLD = 0.3
        if normal_prob > THRESHOLD:
            prediction = "सामान्य (Normal)"
            confidence = max(1.0, round(normal_prob * 100, 1))
        else:
            prediction = "गंभीर (Pneumonia)"
            confidence = max(1.0, round(pneumonia_prob * 100, 1))

        return jsonify({
            'prediction': prediction,
            'confidence': confidence,
            'probability_normal': normal_prob,
            'probability_pneumonia': pneumonia_prob,
            'threshold': THRESHOLD
        })

    except Exception as e:
        app.logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Prediction failed',
            'details': str(e),
            'advice': 'Please check server logs'
        }), 500

@app.route('/submit_case', methods=['POST'])
def submit_case():
    """Create a new case from the current session data."""
    try:
        # Get predictions from session
        symptom_prediction = session.get('symptom_prediction', {})
        image_prediction = session.get('image_prediction', {})
        
        # Get patient name and notes
        patient_name = request.form.get('patient_name', 'Anonymous')
        patient_notes = request.form.get('patient_notes', '')
        
        # Create case record
        case_id = f"CASE_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        case_data = {
            'case_id': case_id,
            'aadhaar_id': session.get('aadhaar_id'),
            'patient_name': patient_name,
            'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'symptom_data': symptom_prediction,
            'image_data': image_prediction,
            'notes': patient_notes,
            'doctor_validation': None,
            'validated_at': None
        }
        
        # Save the case
        save_case(case_data)
        
        # Clear session data
        session.pop('symptom_prediction', None)
        session.pop('image_prediction', None)
        
        return jsonify({'success': True, 'message': 'Case submitted successfully', 'case_id': case_id})
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/doctor_dashboard')
def doctor_dashboard():
    """Doctor dashboard to see pending cases."""
    pending_cases = get_pending_cases()
    return render_template('doctor_dashboard.html', cases=pending_cases)

@app.route('/doctor_login', methods=['GET', 'POST'])
def doctor_login():
    """Simple doctor login page."""
    if request.method == 'POST':
        # For demo purposes, just check if password is 'doctor123'
        password = request.form.get('password')
        if password == 'doctor123':
            session['doctor_logged_in'] = True
            return redirect(url_for('doctor_dashboard'))
        else:
            return render_template('doctor_login.html', error='Invalid password')
    
    return render_template('doctor_login.html')

@app.route('/validate_case/<case_id>', methods=['POST'])
def validate_case(case_id):
    """Process doctor's validation of a case."""
    if not session.get('doctor_logged_in'):
        return redirect(url_for('doctor_login'))
    
    validation = {
        'confirmed_disease': request.form.get('confirmed_disease'),
        'confirmed_severity': request.form.get('confirmed_severity'),
        'treatment_recommendation': request.form.get('treatment_recommendation'),
        'doctor_notes': request.form.get('doctor_notes')
    }
    
    update_case(case_id, validation)
    return redirect(url_for('doctor_dashboard'))

@app.route('/case_detail/<case_id>')
def case_detail(case_id):
    """View details of a specific case."""
    if not session.get('doctor_logged_in'):
        return redirect(url_for('doctor_login'))
        
    cases = get_pending_cases()
    case = next((c for c in cases if c['case_id'] == case_id), None)
    
    if case:
        return render_template('case_detail.html', case=case)
    else:
        return "Case not found", 404

if __name__ == '__main__':
    app.run(debug=True)
