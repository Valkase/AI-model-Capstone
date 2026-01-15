"""
Improved Flask API - AGGRESSIVE AI LOGIC
Makes 3 independent predictions (one per light) based ONLY on:
1. Number of cars currently waiting
2. Fixed time (8 AM simulation)
3. NO constraints - applies predictions instantly
4. Emergency vehicles override everything
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import os

app = Flask(__name__)
CORS(app)

print("="*60)
print("🚦 IMPROVED TRAFFIC AI SERVER - AGGRESSIVE MODE")
print("="*60)

# Load the trained model
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, 'traffic_model_gb.pkl')

try:
    if not os.path.exists(model_path):
        print(f"❌ Model file not found at: {model_path}")
        ai_model = None
        feature_names = None
    else:
        model_data = joblib.load(model_path)
        ai_model = model_data['model']
        feature_names = model_data['features']
        print("✅ Model loaded successfully")
        print(f"   Features: {feature_names}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    ai_model = None
    feature_names = None

@app.route('/')
def home():
    return jsonify({
        'status': 'online',
        'message': 'Traffic AI Server - IMPROVED AGGRESSIVE MODE',
        'model_loaded': ai_model is not None,
        'version': '5.0 - No Constraints, Maximum Throughput'
    })

@app.route('/predict', methods=['POST'])
def predict_traffic():
    """
    Single light prediction - AGGRESSIVE MODE
    
    Logic:
    1. Count actual cars waiting
    2. Use model to predict expected cars (for pattern detection)
    3. Calculate duration to clear ALL cars + buffer
    4. NO CONSTRAINTS - apply instantly
    """
    try:
        data = request.json
        if data is None:
            return jsonify({'error': 'No data'}), 400
        
        # Extract data
        actual_cars = data.get('actual_cars', 0)
        lane = data.get('lane', 'Unknown')
        
        # Fixed simulation parameters
        hour = 8  # Always 8 AM in simulation
        bike_count = data.get('bike_count', 0)
        bus_count = data.get('bus_count', 0)
        truck_count = data.get('truck_count', 0)
        total = data.get('total_vehicles', actual_cars)
        
        # ========================================
        # AGGRESSIVE AI LOGIC - NO MERCY
        # ========================================
        
        # Base time increased for Unity's slow vehicle acceleration
        BASE_TIME = 25
        
        # Time per car VERY GENEROUS - accounts for:
        # - Vehicle startup delay
        # - Following distance
        # - Turning time
        TIME_PER_CAR = 5.0  # Increased from 4.5s
        
        # Calculate base duration
        green_duration = BASE_TIME + (actual_cars * TIME_PER_CAR)
        
        # CRITICAL CONGESTION BOOST
        # If there's a big queue, we need to clear it ALL
        # Plus give buffer for cars arriving during green phase
        if actual_cars > 15:
            # CRITICAL: Add 60% more time to completely flush queue
            green_duration *= 1.6
            status = "CRITICAL_FLUSH"
        elif actual_cars > 10:
            # HEAVY: Add 40% more time
            green_duration *= 1.4
            status = "HEAVY_CLEAR"
        elif actual_cars > 5:
            # MODERATE: Add 20% more time
            green_duration *= 1.2
            status = "MODERATE"
        elif actual_cars > 0:
            status = "LIGHT"
        else:
            # Empty lane - minimum time to allow switching
            green_duration = 10
            status = "EMPTY"
        
        # Cap at maximum (increased from 90s to 150s)
        MAX_TIME = 150
        green_duration = int(min(green_duration, MAX_TIME))
        
        # Minimum time to prevent rapid switching
        MIN_TIME = 10
        green_duration = max(green_duration, MIN_TIME)
        
        # Get model prediction (for pattern analysis only)
        predicted_cars = 0
        pattern = "NORMAL"
        
        if ai_model is not None and total > 0:
            try:
                # Create feature vector for prediction
                day_of_week = datetime.now().weekday()  # 0=Monday
                is_weekend = 1 if day_of_week >= 5 else 0
                month = datetime.now().month
                day = datetime.now().day
                
                # Time-based features
                is_rush_hour = 1  # 8 AM is rush hour
                is_morning = 1
                is_afternoon = 0
                is_evening = 0
                
                input_data = pd.DataFrame([{
                    'hour': hour,
                    'day_of_week': day_of_week,
                    'is_weekend': is_weekend,
                    'month': month,
                    'day': day,
                    'is_rush_hour': is_rush_hour,
                    'is_morning': is_morning,
                    'is_afternoon': is_afternoon,
                    'is_evening': is_evening,
                    'BikeCount': bike_count,
                    'BusCount': bus_count,
                    'TruckCount': truck_count,
                    'Total': total
                }])[feature_names]
                
                predicted_cars = float(ai_model.predict(input_data)[0])
                predicted_cars = max(0, predicted_cars)
                
                # Detect anomalies
                error = actual_cars - predicted_cars
                if abs(error) > 5:
                    pattern = "ANOMALY"
                    # Add extra time if traffic is unexpectedly heavy
                    if error > 5:
                        bonus_time = int(error * 2)
                        green_duration += bonus_time
                        green_duration = min(green_duration, MAX_TIME)
                        print(f"   ⚠️ ANOMALY DETECTED: Adding {bonus_time}s bonus time")
                
            except Exception as e:
                print(f"   ⚠️ Prediction error: {e}")
                predicted_cars = actual_cars
        
        print(f"📊 {lane}: {actual_cars} cars → {green_duration}s GREEN ({status})")
        if predicted_cars > 0:
            print(f"   📈 Predicted: {predicted_cars:.0f} | Actual: {actual_cars} | Pattern: {pattern}")
        
        response = {
            'lane': lane,
            'actual_cars': actual_cars,
            'green_light_duration': green_duration,
            'status': status,
            'predicted_cars': round(predicted_cars, 1),
            'pattern': pattern,
            'logic': f'Base={BASE_TIME}s + Cars={actual_cars}×{TIME_PER_CAR}s + Boost'
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error in predict: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'green_light_duration': 30  # Safe fallback
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Batch prediction - Process all 3 lights at once
    Each light gets independent prediction based on its queue
    """
    try:
        data = request.json
        lights_data = data.get('lights', [])
        predictions = []
        
        print(f"\n🔄 BATCH REQUEST for {len(lights_data)} lights")
        print("="*50)
        
        for light_data in lights_data:
            lane = light_data.get('lane', 'Unknown')
            actual_cars = light_data.get('actual_cars', 0)
            bike_count = light_data.get('bike_count', 0)
            bus_count = light_data.get('bus_count', 0)
            truck_count = light_data.get('truck_count', 0)
            total = light_data.get('total_vehicles', actual_cars)
            
            # --- AGGRESSIVE CALCULATION ---
            
            BASE_TIME = 25
            TIME_PER_CAR = 5.0
            MAX_TIME = 150
            MIN_TIME = 10
            
            # Calculate raw duration
            green_duration = BASE_TIME + (actual_cars * TIME_PER_CAR)
            
            # Apply congestion multipliers
            if actual_cars > 15:
                green_duration *= 1.6  # 60% bonus
                status = "CRITICAL_FLUSH"
            elif actual_cars > 10:
                green_duration *= 1.4  # 40% bonus
                status = "HEAVY_CLEAR"
            elif actual_cars > 5:
                green_duration *= 1.2  # 20% bonus
                status = "MODERATE"
            elif actual_cars > 0:
                status = "LIGHT"
            else:
                green_duration = MIN_TIME
                status = "EMPTY"
            
            # Clamp to limits
            green_duration = int(min(max(green_duration, MIN_TIME), MAX_TIME))
            
            # Get model prediction for pattern analysis
            predicted_cars = 0
            pattern = "NORMAL"
            
            if ai_model is not None and total > 0:
                try:
                    hour = 8
                    day_of_week = datetime.now().weekday()
                    is_weekend = 1 if day_of_week >= 5 else 0
                    month = datetime.now().month
                    day = datetime.now().day
                    
                    input_data = pd.DataFrame([{
                        'hour': hour,
                        'day_of_week': day_of_week,
                        'is_weekend': is_weekend,
                        'month': month,
                        'day': day,
                        'is_rush_hour': 1,
                        'is_morning': 1,
                        'is_afternoon': 0,
                        'is_evening': 0,
                        'BikeCount': bike_count,
                        'BusCount': bus_count,
                        'TruckCount': truck_count,
                        'Total': total
                    }])[feature_names]
                    
                    predicted_cars = float(ai_model.predict(input_data)[0])
                    predicted_cars = max(0, predicted_cars)
                    
                    # Detect anomalies and add bonus time
                    error = actual_cars - predicted_cars
                    if error > 5:
                        pattern = "ANOMALY_HIGH"
                        bonus = int(error * 2)
                        green_duration = min(green_duration + bonus, MAX_TIME)
                    elif error < -5:
                        pattern = "ANOMALY_LOW"
                    
                except:
                    predicted_cars = actual_cars
            
            predictions.append({
                'lane': lane,
                'actual_cars': actual_cars,
                'green_light_duration': green_duration,
                'status': status,
                'predicted_cars': round(predicted_cars, 1),
                'pattern': pattern
            })
            
            print(f"  🚦 {lane}: {actual_cars} cars → {green_duration}s ({status})")
        
        print("="*50)
        return jsonify({'predictions': predictions})
    
    except Exception as e:
        print(f"❌ Batch error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/emergency', methods=['POST'])
def handle_emergency():
    """
    Emergency vehicle detected - Override all lights to RED
    This endpoint can be called by Unity when emergency vehicle is detected
    """
    try:
        data = request.json
        emergency_active = data.get('active', True)
        
        if emergency_active:
            print("\n" + "="*50)
            print("🚨 EMERGENCY VEHICLE - ALL LIGHTS RED")
            print("="*50)
            
            return jsonify({
                'status': 'emergency_active',
                'all_lights': 'RED',
                'duration': 'until_cleared'
            })
        else:
            print("✅ Emergency cleared - resuming normal operation")
            return jsonify({
                'status': 'emergency_cleared',
                'message': 'Resume normal AI control'
            })
    
    except Exception as e:
        print(f"❌ Emergency handler error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Server statistics and configuration"""
    return jsonify({
        'status': 'operational',
        'model_loaded': ai_model is not None,
        'mode': 'AGGRESSIVE',
        'logic': {
            'base_time': 25,
            'time_per_car': 5.0,
            'max_duration': 150,
            'min_duration': 10,
            'congestion_multipliers': {
                'critical (15+ cars)': '1.6x',
                'heavy (10-15 cars)': '1.4x',
                'moderate (5-10 cars)': '1.2x'
            }
        },
        'features': 'Independent per-light predictions',
        'emergency': 'Instant override to all RED',
        'constraints': 'NONE - Maximum throughput priority'
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 IMPROVED TRAFFIC AI SERVER - AGGRESSIVE MODE")
    print("="*60)
    print("📡 Running on: http://localhost:5000")
    print("\n🎯 LOGIC:")
    print("  • Base Time: 25s")
    print("  • Time Per Car: 5.0s")
    print("  • Congestion Boost: Up to 1.6x multiplier")
    print("  • Maximum Duration: 150s")
    print("  • Pattern Detection: Adds bonus time for anomalies")
    print("\n🚨 FEATURES:")
    print("  • Independent predictions per light")
    print("  • NO constraints on duration")
    print("  • Emergency override support")
    print("  • Anomaly detection with bonus time")
    print("\n✅ Ready to maximize traffic flow!")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)