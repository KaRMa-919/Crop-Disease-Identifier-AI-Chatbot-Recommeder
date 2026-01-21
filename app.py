from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image
import io
import google.generativeai as genai
from dotenv import load_dotenv
import requests
import json
import re

load_dotenv()

app = Flask(__name__)
CORS(app)

# Custom function to load model with batch_shape compatibility fix
def load_model_compatible(model_path):
    """Load Keras model with compatibility fixes for batch_shape parameter"""
    import h5py
    import json
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
    
    try:
        # Recreate the model architecture (based on train_model.py)
        # This matches the architecture used during training
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(38, activation='softmax')  # 38 classes based on CLASS_NAMES
        ])
        
        # Load only the weights from the HDF5 file
        with h5py.File(model_path, 'r') as f:
            # Try to load weights from the model_weights group
            if 'model_weights' in f:
                f['model_weights'].visititems(lambda name, obj: None)  # Traverse structure
                model.load_weights(model_path, by_name=True, skip_mismatch=False)
            else:
                # Fallback: try loading from root
                model.load_weights(model_path)
        
        return model
    except Exception as e:
        raise Exception(f"Failed to load model with compatibility fix: {e}")

# Load the trained model
MODEL_PATH = 'plant_disease_model.h5'
model = None

if os.path.exists(MODEL_PATH):
    try:
        # Method 1: Try standard loading
        try:
            model = load_model(MODEL_PATH, compile=False)
            print("Model loaded successfully")
        except (ValueError, TypeError) as e:
            # Handle batch_shape compatibility issue
            if 'batch_shape' in str(e) or 'Unrecognized keyword arguments' in str(e):
                print("Compatibility issue detected. Applying fix...")
                try:
                    model = load_model_compatible(MODEL_PATH)
                    print("Model loaded successfully (compatibility fix applied)")
                except Exception as e2:
                    print(f"Compatibility fix failed: {e2}")
                    raise e
            else:
                raise e

        # Compile the model if needed (optional for inference)
        if model:
            try:
                from tensorflow.keras.optimizers import Adam
                model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
            except:
                # Model might already be compiled or compilation not needed for inference
                pass
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nTroubleshooting steps:")
        print("1. Verify the model file exists: plant_disease_model.h5")
        print("2. Try updating TensorFlow: pip install --upgrade tensorflow==2.15.0")
        print("3. Or reinstall: pip install tensorflow==2.10.1")
        print("4. If issues persist, you may need to retrain the model with the current TensorFlow version")
        model = None
else:
    print(f"Model file not found: {MODEL_PATH}")
    print("Please ensure plant_disease_model.h5 exists in the root directory.")

# Configure Gemini AI
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        # Using Gemini 1.5 Pro. Different versions have different APIs
        try:
            gemini_model = genai.GenerativeModel('gemini-pro')
        except AttributeError:
            # Older API versions
            gemini_model = genai
        print("Gemini AI configured successfully")
    except Exception as e:
        gemini_model = None
        print(f"Warning: Failed to configure Gemini AI: {e}")
else:
    gemini_model = None
    print("Warning: GEMINI_API_KEY not found. AI features will be limited.")

# OpenWeatherMap API key
WEATHER_API_KEY = os.getenv('WEATHER_API_KEY', '')

# Disease class names (based on folder structure - sorted alphabetically)
CLASS_NAMES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

def preprocess_image(img):
    """Preprocess image for model prediction"""
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def format_disease_name(disease_name):
    """Format disease name for display"""
    formatted = disease_name.replace('___', ' - ').replace('_', ' ')
    return formatted

def get_top_predictions(predictions, top_n=3):
    """Get top N predictions with confidence scores"""
    top_indices = np.argsort(predictions[0])[-top_n:][::-1]
    top_predictions = []
    for idx in top_indices:
        top_predictions.append({
            'disease': CLASS_NAMES[idx],
            'confidence': float(predictions[0][idx])
        })
    return top_predictions

def get_treatment_from_gemini(disease_name, weather_data=None):
    """Get treatment recommendations from Gemini AI"""
    if not gemini_model:
        return get_default_treatment(disease_name)

    try:
        prompt = f"""You are an agricultural expert. Provide detailed treatment recommendations for the plant disease: {disease_name}.

Format your response as a JSON object with the following structure:
{{
    "chemical": ["list of chemical treatments"],
    "biological": ["list of biological treatments"],
    "cultural": ["list of cultural practices"],
    "fertilizers": ["list of recommended fertilizers"],
    "pesticides": ["list of specific pesticides"],
    "organic": ["list of organic treatment options"],
    "rotation": "crop rotation advice",
    "notes": "additional important notes"
}}

"""
        if weather_data:
            prompt += f"\nCurrent weather conditions: Temperature: {weather_data.get('temperature', 'N/A')}°C, Humidity: {weather_data.get('humidity', 'N/A')}%, Condition: {weather_data.get('weather', 'N/A')}. Consider these conditions in your recommendations.\n"

        prompt += "\nProvide only the JSON response, no additional text."

        # Handle different API versions
        if hasattr(gemini_model, 'generate_content'):
            response = gemini_model.generate_content(prompt)
            response_text = response.text.strip()
        else:
            # Fallback for older API
            response = gemini_model.generate_text(prompt=prompt)
            response_text = response.result.strip()

        # Clean response text (remove markdown code blocks if present)
        if response_text.startswith('```json'):
            response_text = response_text[7:]
        if response_text.startswith('```'):
            response_text = response_text[3:]
        if response_text.endswith('```'):
            response_text = response_text[:-3]
        response_text = response_text.strip()

        treatment = json.loads(response_text)
        return treatment
    except Exception as e:
        print(f"Error getting treatment from Gemini: {e}")
        return get_default_treatment(disease_name)

def get_default_treatment(disease_name):
    """Default treatment recommendations if Gemini is unavailable"""
    return {
        "chemical": ["General fungicide", "Copper-based treatments"],
        "biological": ["Beneficial bacteria", "Natural predators"],
        "cultural": ["Remove infected leaves", "Improve air circulation", "Proper watering"],
        "fertilizers": ["Balanced NPK fertilizer"],
        "pesticides": ["Systemic fungicide"],
        "organic": ["Neem oil", "Baking soda solution"],
        "rotation": "Rotate crops to prevent disease recurrence",
        "notes": "Consult with a local agricultural expert for specific recommendations."
    }

def shorten_text(text, max_chars=160):
    """Trim text to a concise length while keeping full sentences where possible"""
    if not text:
        return text
    text = re.sub(r'\s+', ' ', str(text)).strip()
    if len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rsplit(' ', 1)[0]
    return trimmed + '...'


def sanitize_summary(summary):
    """Ensure summary fields stay concise and formatted"""
    if not summary:
        return summary

    summary['disease_overview'] = shorten_text(summary.get('disease_overview'), 180)
    summary['weather_considerations'] = shorten_text(summary.get('weather_considerations'), 140)
    summary['expected_recovery'] = shorten_text(summary.get('expected_recovery'), 80)

    actions = summary.get('immediate_actions', [])
    summary['immediate_actions'] = [
        shorten_text(action, 60) for action in actions[:4]
    ]

    treatment_options = summary.get('treatment_options', {})
    if isinstance(treatment_options, dict):
        for key in ['chemical', 'organic', 'preventive']:
            treatment_options[key] = shorten_text(treatment_options.get(key), 120)
        summary['treatment_options'] = treatment_options

    return summary


def get_ai_summary(disease_data, treatment_data, weather_data=None):
    """Generate AI summary using Gemini"""
    if not gemini_model:
        return get_default_summary(disease_data, treatment_data)
    
    try:
        prompt = f"""You are an agricultural expert. Provide a comprehensive summary for a detected plant disease.

Disease: {disease_data['disease']}
Confidence: {disease_data['confidence']:.2%}

Treatment Recommendations:
{json.dumps(treatment_data, indent=2)}

"""
        if weather_data:
            prompt += f"Weather Conditions: {json.dumps(weather_data, indent=2)}\n"
        
        prompt += """
Provide a JSON response with this structure (keep sentences under 18 words):
{
    "disease_overview": "Brief overview of the disease",
    "severity_level": "Low/Medium/High",
    "immediate_actions": ["action1", "action2", "action3", "action4"],
    "treatment_options": {
        "chemical": "clear, concise sentence",
        "organic": "clear, concise sentence",
        "preventive": "clear, concise sentence"
    },
    "weather_considerations": "Short note on how weather affects treatment",
    "expected_recovery": "Short recovery timeline"
}

Rules:
- Each sentence must be short and direct (max 18 words)
- No large paragraphs; use crisp wording
- Limit immediate_actions to at most 4 bullet points

Provide only the JSON response, no additional text."""
        
        # Handle different API versions
        if hasattr(gemini_model, 'generate_content'):
            response = gemini_model.generate_content(prompt)
            response_text = response.text.strip()
        else:
            # Fallback for older API
            response = gemini_model.generate_text(prompt=prompt)
            response_text = response.result.strip()
        
        # Clean response text
        if response_text.startswith('```json'):
            response_text = response_text[7:]
        if response_text.startswith('```'):
            response_text = response_text[3:]
        if response_text.endswith('```'):
            response_text = response_text[:-3]
        response_text = response_text.strip()
        
        summary = json.loads(response_text)
        return sanitize_summary(summary)
    except Exception as e:
        print(f"Error getting AI summary: {e}")
        return get_default_summary(disease_data, treatment_data)

def get_default_summary(disease_data, treatment_data):
    """Default summary if Gemini is unavailable"""
    summary = {
        "disease_overview": f"{format_disease_name(disease_data['disease'])} needs quick attention to prevent spread.",
        "severity_level": "Medium",
        "immediate_actions": [
            "Isolate affected plants",
            "Remove damaged leaves",
            "Apply recommended treatment",
            "Monitor daily"
        ],
        "treatment_options": {
            "chemical": "Use a broad-spectrum fungicide as directed.",
            "organic": "Try neem oil or copper-based sprays.",
            "preventive": "Improve airflow and avoid overhead watering."
        },
        "weather_considerations": "Warm, humid conditions accelerate disease spread.",
        "expected_recovery": "1-2 weeks with consistent care."
    }
    return sanitize_summary(summary)

@app.route('/api/detect', methods=['POST'])
def detect_disease():
    """Main endpoint for disease detection"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded. Please check the model file and TensorFlow version compatibility.'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get optional location data
        latitude = request.form.get('latitude', type=float)
        longitude = request.form.get('longitude', type=float)
        
        # Read and preprocess image
        img = Image.open(io.BytesIO(file.read()))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_array = preprocess_image(img)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = float(predictions[0][predicted_class_idx])
        
        # Get top predictions
        top_predictions = get_top_predictions(predictions, top_n=3)
        
        disease_data = {
            'disease': predicted_class,
            'confidence': confidence,
            'top_predictions': top_predictions
        }
        
        # Get weather data if location provided
        weather_data = None
        if latitude and longitude:
            weather_data = get_weather_data(latitude, longitude)
        
        # Get treatment recommendations
        treatment_data = get_treatment_from_gemini(predicted_class, weather_data)
        
        # Get AI summary
        summary_data = get_ai_summary(disease_data, treatment_data, weather_data)
        
        return jsonify({
            'disease': disease_data,
            'treatment': treatment_data,
            'weather': weather_data,
            'summary': summary_data
        })
    
    except Exception as e:
        print(f"Error in detect_disease: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ask', methods=['POST'])
def ask_question():
    """Chatbot endpoint for follow-up questions"""
    try:
        data = request.json
        question = data.get('question', '')
        disease = data.get('disease', {})
        treatment = data.get('treatment', {})
        
        if not question:
            return jsonify({'error': 'No question provided'}), 400
        
        if not gemini_model:
            return jsonify({
                'answer': 'AI chatbot is currently unavailable. Please check your Gemini API key configuration.'
            })
        
        context = f"""You are an agricultural expert helping with plant disease management.

Detected Disease: {disease.get('disease', 'Unknown')}
Confidence: {disease.get('confidence', 0):.2%}

Treatment Recommendations:
{json.dumps(treatment, indent=2)}

User Question: {question}

Please provide a helpful, detailed answer to the user's question."""
        
        # Handle different API versions
        if hasattr(gemini_model, 'generate_content'):
            response = gemini_model.generate_content(context)
            answer = response.text.strip()
        else:
            # Fallback for older API
            response = gemini_model.generate_text(prompt=context)
            answer = response.result.strip()
        
        return jsonify({'answer': answer})
    
    except Exception as e:
        print(f"Error in ask_question: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/weather', methods=['GET'])
def get_weather():
    """Get weather data for given coordinates"""
    try:
        lat = request.args.get('lat', type=float)
        lon = request.args.get('lon', type=float)
        
        if not lat or not lon:
            return jsonify({'error': 'Latitude and longitude required'}), 400
        
        weather_data = get_weather_data(lat, lon)
        return jsonify(weather_data)
    
    except Exception as e:
        print(f"Error in get_weather: {e}")
        return jsonify({'error': str(e)}), 500

def get_weather_data(latitude, longitude):
    """Fetch weather data from OpenWeatherMap API"""
    if not WEATHER_API_KEY:
        return {
            'temperature': None,
            'humidity': None,
            'weather': None,
            'wind_speed': None,
            'error': 'Weather API key not configured'
        }
    
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather"
        params = {
            'lat': latitude,
            'lon': longitude,
            'appid': WEATHER_API_KEY,
            'units': 'metric'
        }
        
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'weather': data['weather'][0]['main'],
                'wind_speed': data['wind'].get('speed', 0),
                'description': data['weather'][0]['description']
            }
        else:
            return {
                'temperature': None,
                'humidity': None,
                'weather': None,
                'wind_speed': None,
                'error': 'Failed to fetch weather data'
            }
    except Exception as e:
        print(f"Error fetching weather: {e}")
        return {
            'temperature': None,
            'humidity': None,
            'weather': None,
            'wind_speed': None,
            'error': str(e)
        }

@app.route('/api/summarize', methods=['POST'])
def summarize():
    """Generate summary from disease, treatment, and weather data"""
    try:
        data = request.json
        disease = data.get('disease', {})
        treatment = data.get('treatment', {})
        weather = data.get('weather', {})
        
        summary = get_ai_summary(disease, treatment, weather)
        return jsonify({'summary': summary})
    
    except Exception as e:
        print(f"Error in summarize: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'gemini_configured': gemini_model is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

