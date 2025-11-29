"""Simple web demo for model inference using Flask."""
import os
from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import onnxruntime as ort
import io
import base64

app = Flask(__name__)

# CIFAR-10 class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# Load model
MODEL_PATH = 'models/mobilenetv2_fp32.onnx'
session = None

def load_model():
    global session
    if os.path.exists(MODEL_PATH):
        session = ort.InferenceSession(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print(f"Model not found at {MODEL_PATH}")

def preprocess_image(image):
    """Preprocess image for CIFAR-10 model (32x32)."""
    # Resize to 32x32
    image = image.resize((32, 32))
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    # Convert to numpy array and normalize
    img_array = np.array(image).astype(np.float32) / 255.0
    # Normalize with ImageNet stats (standard for torchvision models)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = (img_array - mean) / std
    # Transpose to CHW format
    img_array = img_array.transpose(2, 0, 1)
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if session is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get image from request
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        image = Image.open(file.stream)
        
        # Preprocess
        input_data = preprocess_image(image)
        
        # Run inference
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: input_data})[0]
        
        # Get top prediction
        probabilities = np.exp(output[0]) / np.sum(np.exp(output[0]))
        top_idx = np.argmax(probabilities)
        confidence = float(probabilities[top_idx])
        
        # Get top 3 predictions
        top3_idx = np.argsort(probabilities)[-3:][::-1]
        top3_predictions = [
            {
                'class': CLASS_NAMES[idx],
                'confidence': float(probabilities[idx]) * 100
            }
            for idx in top3_idx
        ]
        
        return jsonify({
            'prediction': CLASS_NAMES[top_idx],
            'confidence': confidence * 100,
            'top3': top3_predictions
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_model()
    print("Starting web demo at http://localhost:5000")
    app.run(debug=True, port=5000)
