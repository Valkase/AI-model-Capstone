"""
Step 2: Real-Time Smart Traffic Light Control System
Grade 12 Capstone - Intelligent Traffic Management
"""

import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import joblib
import sys

# Try to import YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️  Ultralytics YOLO not installed. Install with: pip install ultralytics")

class SmartTrafficSystem:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.4):
        """Initialize the smart traffic system"""
        self.conf_threshold = conf_threshold
        
        # COCO dataset vehicle classes
        self.vehicle_classes = {
            2: 'car',
            3: 'motorcycle', 
            5: 'bus',
            7: 'truck'
        }
        
        # Traffic light timing constants
        self.BASE_GREEN_TIME = 30  # Standard green light (seconds)
        self.MAX_GREEN_TIME = 90   # Maximum green light (seconds)
        self.TIME_PER_EXTRA_CAR = 2  # Extra seconds per car above prediction
        
        print("="*70)
        print("🚦 INTELLIGENT TRAFFIC CONTROL SYSTEM")
        print("="*70)
        
        # Load YOLO model
        if YOLO_AVAILABLE:
            self.yolo_model = YOLO(model_path)
            print("✅ YOLO detection model loaded")
        else:
            print("❌ YOLO not available")
            sys.exit(1)
        
        # Load AI prediction model
        try:
            model_data = joblib.load('traffic_model_gb.pkl')
            self.ai_model = model_data['model']
            self.feature_names = model_data['features']
            print("✅ AI prediction model loaded")
            print("="*70)
        except FileNotFoundError:
            print("❌ Model file not found! Run 'train_model.py' first.")
            sys.exit(1)
    
    def detect_vehicles(self, frame):
        """Detect vehicles in the frame using YOLO"""
        results = self.yolo_model(frame, conf=self.conf_threshold, verbose=False)
        
        counts = {
            'car': 0,
            'bike': 0, 
            'bus': 0,
            'truck': 0,
            'total': 0
        }
        
        # Process detections
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                
                if class_id in self.vehicle_classes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    vehicle_type = self.vehicle_classes[class_id]
                    
                    # Update counts
                    if vehicle_type == 'car':
                        counts['car'] += 1
                        color = (0, 255, 0)  # Green
                    elif vehicle_type == 'motorcycle':
                        counts['bike'] += 1
                        color = (255, 0, 255)  # Magenta
                    elif vehicle_type == 'bus':
                        counts['bus'] += 1
                        color = (0, 165, 255)  # Orange
                    elif vehicle_type == 'truck':
                        counts['truck'] += 1
                        color = (0, 0, 255)  # Red
                    
                    # Draw bounding box
                    cv2.rectangle(frame, 
                                (int(x1), int(y1)), 
                                (int(x2), int(y2)), 
                                color, 2)
                    
                    # Add label
                    label = f"{vehicle_type}"
                    cv2.putText(frame, label,
                              (int(x1), int(y1)-10),
                              cv2.FONT_HERSHEY_SIMPLEX,
                              0.5, color, 2)
        
        counts['total'] = counts['car'] + counts['bike'] + counts['bus'] + counts['truck']
        return frame, counts
    
    def predict_expected_cars(self, counts):
        """Use AI model to predict expected car count"""
        now = datetime.now()
        
        # Create feature vector
        input_data = pd.DataFrame([{
            'hour': now.hour,
            'day_of_week': now.weekday(),
            'is_weekend': 1 if now.weekday() >= 5 else 0,
            'month': now.month,
            'day': now.day,
            'is_rush_hour': 1 if (7 <= now.hour <= 9) or (17 <= now.hour <= 19) else 0,
            'is_morning': 1 if 6 <= now.hour <= 11 else 0,
            'is_afternoon': 1 if 12 <= now.hour <= 17 else 0,
            'is_evening': 1 if 18 <= now.hour <= 21 else 0,
            'BikeCount': counts['bike'],
            'BusCount': counts['bus'],
            'TruckCount': counts['truck'],
            'Total': counts['total']
        }])[self.feature_names]
        
        predicted_cars = self.ai_model.predict(input_data)[0]
        return max(0, predicted_cars)  # Ensure non-negative
    
    def calculate_green_light_duration(self, predicted_cars, actual_cars):
        """
        Calculate optimal green light duration based on traffic
        
        Logic:
        - If actual <= predicted: Normal traffic → Base time (30s)
        - If actual > predicted: Congestion → Extended time
        - Add 2 seconds per extra car, max 90 seconds
        """
        if actual_cars <= predicted_cars:
            # Traffic is normal or below expected
            return self.BASE_GREEN_TIME, "NORMAL"
        else:
            # Congestion detected
            excess_cars = actual_cars - predicted_cars
            added_time = excess_cars * self.TIME_PER_EXTRA_CAR
            total_time = self.BASE_GREEN_TIME + added_time
            
            # Cap at maximum
            final_time = min(total_time, self.MAX_GREEN_TIME)
            return int(final_time), "CONGESTION"
    
    def draw_traffic_light(self, frame, duration, status):
        """Draw animated traffic light on frame"""
        h, w = frame.shape[:2]
        
        # Traffic light position (top right)
        center_x = w - 80
        center_y = 100
        radius = 25
        
        # Draw black background circle
        cv2.circle(frame, (center_x, center_y - 60), radius + 5, (0, 0, 0), -1)
        cv2.circle(frame, (center_x, center_y), radius + 5, (0, 0, 0), -1)
        cv2.circle(frame, (center_x, center_y + 60), radius + 5, (0, 0, 0), -1)
        
        # Red light (off)
        cv2.circle(frame, (center_x, center_y - 60), radius, (50, 0, 0), -1)
        
        # Yellow light (off)
        cv2.circle(frame, (center_x, center_y), radius, (50, 50, 0), -1)
        
        # Green light (ON - active)
        cv2.circle(frame, (center_x, center_y + 60), radius, (0, 255, 0), -1)
        cv2.circle(frame, (center_x, center_y + 60), radius + 3, (0, 255, 0), 3)  # Glow
        
        # Duration text on green light
        cv2.putText(frame, f"{duration}s",
                   (center_x - 20, center_y + 67),
                   cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 0, 0), 2)
        
        return frame
    
    def draw_dashboard(self, frame, counts, predicted_cars, duration, status):
        """Draw information dashboard"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 250), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Title
        cv2.putText(frame, "SMART TRAFFIC CONTROL",
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.8, (0, 255, 255), 2)
        
        # Current time
        now = datetime.now()
        time_str = now.strftime("%H:%M:%S - %A")
        cv2.putText(frame, time_str,
                   (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                   0.5, (255, 255, 255), 1)
        
        # Vehicle counts
        y_pos = 100
        cv2.putText(frame, f"Cars:   {counts['car']}",
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Bikes:  {counts['bike']}",
                   (20, y_pos + 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (255, 0, 255), 2)
        cv2.putText(frame, f"Buses:  {counts['bus']}",
                   (20, y_pos + 60), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 165, 255), 2)
        cv2.putText(frame, f"Trucks: {counts['truck']}",
                   (20, y_pos + 90), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 0, 255), 2)
        
        # AI Analysis
        cv2.line(frame, (20, y_pos + 115), (380, y_pos + 115), (100, 100, 100), 1)
        cv2.putText(frame, f"AI Expected: {int(predicted_cars)} cars",
                   (20, y_pos + 140), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (255, 255, 0), 2)
        
        # Status
        status_color = (0, 0, 255) if status == "CONGESTION" else (0, 255, 0)
        cv2.putText(frame, f"Status: {status}",
                   (20, y_pos + 170), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, status_color, 2)
        
        # Action
        if status == "CONGESTION":
            cv2.putText(frame, "ACTION: EXTENDING GREEN",
                       (20, y_pos + 200), cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 165, 255), 2)
        else:
            cv2.putText(frame, "ACTION: STANDARD TIMING",
                       (20, y_pos + 200), cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 255, 0), 1)
        
        return frame
    
    def run(self, video_source=0, display_width=1280):
        """Run the smart traffic system"""
        cap = cv2.VideoCapture(video_source)
        
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, display_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(display_width * 9/16))
        
        print("\n🎥 Camera started. Press 'q' to quit.\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Step 1: Detect vehicles
            frame, counts = self.detect_vehicles(frame)
            
            # Step 2: Predict expected traffic
            predicted_cars = self.predict_expected_cars(counts)
            
            # Step 3: Calculate optimal green light duration
            duration, status = self.calculate_green_light_duration(
                predicted_cars, counts['car']
            )
            
            # Step 4: Draw visualizations
            frame = self.draw_traffic_light(frame, duration, status)
            frame = self.draw_dashboard(frame, counts, predicted_cars, duration, status)
            
            # Display
            cv2.imshow('Smart Traffic AI System', frame)
            
            # Quit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ System shutdown complete")

def main():
    print("\n" + "="*70)
    print("🚦 SMART TRAFFIC SYSTEM - CONFIGURATION")
    print("="*70)
    
    # Video source selection
    print("\nVideo Source Options:")
    print("  0 - Default webcam")
    print("  1 - External camera")
    print("  'video.mp4' - Video file")
    
    source_input = input("\nEnter source (press Enter for webcam): ").strip()
    
    if source_input == "":
        source = 0
    elif source_input.isdigit():
        source = int(source_input)
    else:
        source = source_input
    
    # Initialize and run system
    system = SmartTrafficSystem()
    system.run(video_source=source)

if __name__ == "__main__":
    main()