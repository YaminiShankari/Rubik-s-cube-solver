from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import joblib
import os
from collections import Counter
from sklearn.svm import SVC
from sklearn.utils import shuffle
import kociemba
from itertools import product
import base64

app = Flask(__name__)
CORS(app)

# Load ML models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model")

# Check if model files exist
model_files = ["svm_rbf_model.pkl", "scaler.pkl", "label_encoder.pkl"]
for model_file in model_files:
    model_path = os.path.join(MODEL_PATH, model_file)
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found: {model_path}")
        print(f"📁 Looking in: {MODEL_PATH}")
        print(f"💡 Please ensure your 'model' folder is in: {BASE_DIR}")
        exit(1)

print(f"✅ Loading models from: {MODEL_PATH}")
svm_model = joblib.load(os.path.join(MODEL_PATH, "svm_rbf_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_PATH, "scaler.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_PATH, "label_encoder.pkl"))
print("✅ All models loaded successfully!")

COLORS = ["white", "orange", "yellow", "red", "blue", "green"]

# Store captured faces - separate pending and confirmed
pending_face = {}  # Temporarily store the face awaiting confirmation
captured_faces_store = {}  # Store confirmed faces only

# ============================================================
# COLOR PREDICTION FUNCTIONS
# ============================================================

def normalize_hsv(arr):
    """Enhanced HSV normalization for better color accuracy"""
    hsv = np.array(arr, dtype=np.float32).reshape(-1, 3)
    h = hsv[:, 0].reshape(-1)
    s = hsv[:, 1].reshape(-1)
    v = hsv[:, 2].reshape(-1)
    
    # Normalize V (brightness) to reduce lighting variations
    v = cv2.normalize(v, None, 0, 255, cv2.NORM_MINMAX).reshape(-1)
    
    # Clip saturation to avoid very pale colors
    s = np.clip(s, 50, 255).reshape(-1)
    
    hsv[:, 0] = h
    hsv[:, 1] = s
    hsv[:, 2] = v
    return hsv

def extract_combined_features(hsv_arr):
    rgb_arr = cv2.cvtColor(np.uint8([hsv_arr]), cv2.COLOR_HSV2RGB)[0].astype(np.float32)
    lab_arr = cv2.cvtColor(np.uint8([rgb_arr]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    return np.hstack([hsv_arr, lab_arr])

def extract_9_hsv(roi_bgr):
    """Extract HSV values from 9 cells with improved averaging"""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    cell_h, cell_w = h // 3, w // 3
    hsv_values = []
    
    for r in range(3):
        for c in range(3):
            y1, x1 = r * cell_h, c * cell_w
            y2, x2 = y1 + cell_h, x1 + cell_w
            
            # Extract cell with slight padding to avoid edges
            padding = 2
            y1_pad = max(y1 + padding, 0)
            x1_pad = max(x1 + padding, 0)
            y2_pad = min(y2 - padding, h)
            x2_pad = min(x2 - padding, w)
            
            cell = hsv[y1_pad:y2_pad, x1_pad:x2_pad]
            
            # Use median instead of mean for more robust color detection
            mean_h = np.median(cell[:, :, 0])
            mean_s = np.median(cell[:, :, 1])
            mean_v = np.median(cell[:, :, 2])
            
            hsv_values.append([mean_h, mean_s, mean_v])
    
    return np.array(hsv_values, dtype=np.float32)

def predict_colors(hsv_values):
    """Predict colors with confidence-based validation"""
    hsv_norm = normalize_hsv(hsv_values)
    features = extract_combined_features(hsv_norm)
    scaled = scaler.transform(features)
    
    # Get predictions with decision function for confidence
    preds = svm_model.predict(scaled)
    
    # Get confidence scores
    decision_scores = svm_model.decision_function(scaled)
    
    decoded = label_encoder.inverse_transform(preds)
    return decoded.reshape(3, 3)

def check_color_counts(all_faces):
    flattened = [c for face in all_faces.values() for row in face for c in row]
    counts = Counter(flattened)
    return all(count == 9 for count in counts.values()), counts

# ============================================================
# SOLVER FUNCTIONS
# ============================================================

COLOR_TO_FACE = {
    "white": "U", "red": "R", "green": "F",
    "yellow": "D", "orange": "L", "blue": "B"
}

def flip_horizontal(face):
    return np.fliplr(face)

def rotate_0(face):
    return face

def rotate_90_cw(face):
    return np.rot90(face, k=-1)

def rotate_180(face):
    return np.rot90(face, k=2)

def rotate_270_cw(face):
    return np.rot90(face, k=1)

def apply_transformations(captured_faces, rotation_config, lateral_invert=True):
    rotation_funcs = {0: rotate_0, 90: rotate_90_cw, 180: rotate_180, 270: rotate_270_cw}
    transformed = {}
    
    for color in ['white', 'red', 'green', 'yellow', 'orange', 'blue']:
        face = np.array(captured_faces[color])
        if lateral_invert:
            face = flip_horizontal(face)
        rotation_degrees = rotation_config[color]
        face = rotation_funcs[rotation_degrees](face)
        transformed[color] = face
    
    return transformed

def faces_to_kociemba_string(transformed_faces):
    face_order = ['white', 'red', 'green', 'yellow', 'orange', 'blue']
    kociemba_string = ""
    
    for face_color in face_order:
        face_array = transformed_faces[face_color]
        for row in face_array:
            for color in row:
                color_lower = color.lower()
                if color_lower not in COLOR_TO_FACE:
                    return None
                kociemba_string += COLOR_TO_FACE[color_lower]
    
    return kociemba_string

def is_valid_kociemba_string(kociemba_string):
    if len(kociemba_string) != 54:
        return False
    
    centers = {
        'U': kociemba_string[4], 'R': kociemba_string[13],
        'F': kociemba_string[22], 'D': kociemba_string[31],
        'L': kociemba_string[40], 'B': kociemba_string[49]
    }
    
    if not all([centers['U'] == 'U', centers['R'] == 'R', centers['F'] == 'F',
                centers['D'] == 'D', centers['L'] == 'L', centers['B'] == 'B']):
        return False
    
    try:
        solution = kociemba.solve(kociemba_string)
        return True
    except:
        return False

def auto_calibrate(captured_faces):
    common_rotations = [0, 180]
    all_rotations = [0, 90, 180, 270]
    total_tested = 0
    
    for white_rot in common_rotations:
        for red_rot in all_rotations:
            for green_rot in common_rotations:
                for yellow_rot in common_rotations:
                    for orange_rot in all_rotations:
                        for blue_rot in common_rotations:
                            total_tested += 1
                            
                            rotation_config = {
                                'white': white_rot, 'red': red_rot, 'green': green_rot,
                                'yellow': yellow_rot, 'orange': orange_rot, 'blue': blue_rot
                            }
                            
                            transformed = apply_transformations(captured_faces, rotation_config, lateral_invert=True)
                            kociemba_string = faces_to_kociemba_string(transformed)
                            
                            if kociemba_string and is_valid_kociemba_string(kociemba_string):
                                return rotation_config, transformed, kociemba_string
    
    for rotations in product(all_rotations, repeat=6):
        total_tested += 1
        rotation_config = {
            'white': rotations[0], 'red': rotations[1], 'green': rotations[2],
            'yellow': rotations[3], 'orange': rotations[4], 'blue': rotations[5]
        }
        
        transformed = apply_transformations(captured_faces, rotation_config, lateral_invert=True)
        kociemba_string = faces_to_kociemba_string(transformed)
        
        if kociemba_string and is_valid_kociemba_string(kociemba_string):
            return rotation_config, transformed, kociemba_string
    
    return None, None, None

# ============================================================
# API ROUTES
# ============================================================

@app.route('/api/capture-face', methods=['POST'])
def capture_face():
    """Capture and predict face colors with improved preprocessing"""
    try:
        data = request.json
        face_color = data['faceColor']
        image_data = data['image']
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data.split(',')[1])
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Apply slight Gaussian blur to reduce noise
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        
        # Extract center region (using same ratio as color_prediction.py)
        h, w = frame.shape[:2]
        size = int(min(h, w) * 0.55)
        top_left = ((w - size) // 2, (h - size) // 2)
        roi = frame[top_left[1]:top_left[1] + size, top_left[0]:top_left[0] + size]
        
        # Predict colors with enhanced extraction
        hsv_values = extract_9_hsv(roi)
        predicted = predict_colors(hsv_values)
        
        # Validate center color matches expected face color
        center_color = predicted[1, 1].lower()
        if center_color != face_color.lower():
            print(f"⚠️ Warning: Center color is {center_color}, expected {face_color}")
            return jsonify({
                'success': False,
                'error': f'Center color detected as {center_color.upper()}, but expected {face_color.upper()}. Please adjust lighting or cube position.',
                'predicted': predicted.tolist()
            }), 400
        
        # Store in pending (not confirmed yet)
        pending_face[face_color] = {
            'predicted': predicted,
            'hsv_values': hsv_values
        }
        
        print(f"✅ Predicted {face_color} face (awaiting confirmation):")
        print(predicted)
        
        return jsonify({
            'success': True,
            'predicted': predicted.tolist(),
            'message': f'{face_color.upper()} face captured! Please verify colors.'
        })
    
    except Exception as e:
        print(f"❌ Error in capture-face: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/confirm-face', methods=['POST'])
def confirm_face():
    """Confirm the pending face and move it to captured_faces_store"""
    try:
        data = request.json
        face_color = data['faceColor']
        
        if face_color not in pending_face:
            return jsonify({
                'success': False,
                'error': 'No pending face to confirm!'
            }), 400
        
        # Move from pending to confirmed
        face_data = pending_face[face_color]
        captured_faces_store[face_color] = face_data['predicted']
        
        # Clear pending
        del pending_face[face_color]
        
        print(f"✅ Confirmed {face_color} face")
        
        return jsonify({
            'success': True,
            'message': f'{face_color.upper()} face confirmed!',
            'totalConfirmed': len(captured_faces_store)
        })
    
    except Exception as e:
        print(f"❌ Error in confirm-face: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/retake-face', methods=['POST'])
def retake_face():
    """Clear pending face data to allow retake"""
    try:
        data = request.json
        face_color = data['faceColor']
        
        # Clear pending if exists
        if face_color in pending_face:
            del pending_face[face_color]
        
        print(f"🔄 Retaking {face_color} face")
        
        return jsonify({
            'success': True,
            'message': f'{face_color.upper()} face cleared. Ready for retake.'
        })
    
    except Exception as e:
        print(f"❌ Error in retake-face: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/solve', methods=['POST'])
def solve():
    try:
        # Check if all faces are captured AND confirmed
        required_faces = ['white', 'orange', 'yellow', 'red', 'blue', 'green']
        if not all(face in captured_faces_store for face in required_faces):
            missing = [f for f in required_faces if f not in captured_faces_store]
            return jsonify({
                'success': False,
                'error': f'Not all faces confirmed! Missing: {", ".join(missing)}'
            }), 400
        
        # Validate color counts
        is_valid, counts = check_color_counts(captured_faces_store)
        if not is_valid:
            print(f"❌ Color count imbalance detected: {counts}")
            return jsonify({
                'success': False,
                'error': 'Color count imbalance detected! Each color should appear exactly 9 times.',
                'counts': dict(counts)
            }), 400
        
        print("✅ All faces confirmed. Starting auto-calibration...")
        
        # Auto-calibrate and solve
        rotation_config, transformed_faces, kociemba_string = auto_calibrate(captured_faces_store)
        
        if rotation_config is None:
            print("❌ Auto-calibration failed!")
            return jsonify({
                'success': False,
                'error': 'Auto-calibration failed! The cube configuration is invalid. Please re-capture with better lighting.'
            }), 400
        
        print(f"✅ Auto-calibration successful!")
        print(f"Rotation config: {rotation_config}")
        
        # Solve using Kociemba
        solution = kociemba.solve(kociemba_string)
        moves = solution.split()
        
        print(f"✅ Solution found: {solution}")
        print(f"Total moves: {len(moves)}")
        
        # Format solution
        move_descriptions = {
            "U": "Turn the TOP side 90° clockwise",
            "U'": "Turn the TOP side 90° counter-clockwise",
            "U2": "Turn the TOP side 180°",
            "D": "Turn the BOTTOM side 90° clockwise",
            "D'": "Turn the BOTTOM side 90° counter-clockwise",
            "D2": "Turn the BOTTOM side 180°",
            "L": "Turn the LEFT side 90° clockwise",
            "L'": "Turn the LEFT side 90° counter-clockwise",
            "L2": "Turn the LEFT side 180°",
            "R": "Turn the RIGHT side 90° clockwise",
            "R'": "Turn the RIGHT side 90° counter-clockwise",
            "R2": "Turn the RIGHT side 180°",
            "F": "Turn the FRONT side 90° clockwise",
            "F'": "Turn the FRONT side 90° counter-clockwise",
            "F2": "Turn the FRONT side 180°",
            "B": "Turn the BACK side 90° clockwise",
            "B'": "Turn the BACK side 90° counter-clockwise",
            "B2": "Turn the BACK side 180°"
        }
        
        steps = [{'move': move, 'description': move_descriptions.get(move, 'Unknown move')} 
                 for move in moves]
        
        return jsonify({
            'success': True,
            'solution': solution,
            'totalMoves': len(moves),
            'steps': steps,
            'rotationConfig': rotation_config
        })
    
    except Exception as e:
        print(f"❌ Error in solve: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/reset', methods=['POST'])
def reset():
    """Reset all captured data"""
    captured_faces_store.clear()
    pending_face.clear()
    print("🔄 All data reset")
    return jsonify({'success': True, 'message': 'All capture data reset!'})

@app.route('/api/status', methods=['GET'])
def status():
    """Get current capture status"""
    confirmed = list(captured_faces_store.keys())
    pending = list(pending_face.keys())
    return jsonify({
        'confirmedFaces': confirmed,
        'pendingFaces': pending,
        'totalConfirmed': len(confirmed),
        'totalPending': len(pending)
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Rubik's Cube Solver Server Starting")
    print("="*60)
    print(f"📂 Base Directory: {BASE_DIR}")
    print(f"📂 Model Path: {MODEL_PATH}")
    print("="*60 + "\n")
    app.run(debug=True, port=5000)