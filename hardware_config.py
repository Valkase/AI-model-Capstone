"""
PRISM T-Intersection Camera System (ESP32 Hotspot Mode)
Detects toy cars in 3 lanes and sends commands to ESP32 via HTTP
FIXED IP: 192.168.4.1 (ESP32 hotspot)
"""

import cv2
import numpy as np
import requests
import time
from datetime import datetime
import joblib
import sys

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️ YOLO not installed: pip install ultralytics")

class TIntersectionTrafficSystem:
    def __init__(self, model_path='yolov8n.pt'):
        """Initialize T-intersection traffic system"""
        
        print("="*70)
        print("🚦 T-INTERSECTION TRAFFIC CONTROL SYSTEM")
        print("   ESP32 Hotspot Mode (192.168.4.1)")
        print("="*70)
        
        # ESP32 connection (FIXED IP for hotspot mode)
        self.esp32_url = "http://192.168.4.1"
        self.esp32_connected = False
        
        # YOLO model
        if YOLO_AVAILABLE:
            print("\n[Loading] YOLO model...")
            self.yolo_model = YOLO(model_path)
            print("✅ YOLO detection model loaded")
        else:
            print("❌ YOLO not available - Please install: pip install ultralytics")
            sys.exit(1)
        
        # Load AI prediction model (optional)
        try:
            print("[Loading] AI prediction model...")
            model_data = joblib.load('traffic_model_gb.pkl')
            self.ai_model = model_data['model']
            self.feature_names = model_data['features']
            print("✅ AI prediction model loaded")
        except:
            print("⚠️ AI model not found - using simple counting logic")
            self.ai_model = None
        
        # Vehicle classes (COCO dataset)
        self.vehicle_classes = {
            2: 'car',
            3: 'motorcycle',
            5: 'bus',
            7: 'truck'
        }
        
        # T-intersection zones
        self.zones = {
            'north': None,
            'west': None,
            'east': None
        }
        
        # Timing parameters
        self.BASE_GREEN = 20    # Base green time (seconds)
        self.MIN_GREEN = 10     # Minimum green time
        self.MAX_GREEN = 90     # Maximum green time
        self.TIME_PER_CAR = 3   # Additional seconds per car
        
        # Test ESP32 connection
        print("\n[Network] Testing ESP32 connection...")
        self.test_connection()
        
        print("="*70)
    
    def test_connection(self):
        """Test connection to ESP32"""
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                print(f"   Attempt {retry_count + 1}/{max_retries}: Connecting to {self.esp32_url}...")
                response = requests.get(f"{self.esp32_url}/status", timeout=3)
                
                if response.status_code == 200:
                    data = response.json()
                    print(f"\n✅ Connected to ESP32!")
                    print(f"   Mode: {data.get('mode', 'Unknown')}")
                    print(f"   IP: {data.get('ip', 'Unknown')}")
                    print(f"   Connected Clients: {data.get('clients', 0)}")
                    self.esp32_connected = True
                    return
                else:
                    print(f"   ⚠️ ESP32 responded with status code: {response.status_code}")
                    
            except requests.exceptions.Timeout:
                print(f"   ⚠️ Connection timeout")
            except requests.exceptions.ConnectionError:
                print(f"   ⚠️ Connection refused - Is ESP32 powered on?")
            except Exception as e:
                print(f"   ⚠️ Error: {e}")
            
            retry_count += 1
            if retry_count < max_retries:
                print(f"   Retrying in 2 seconds...")
                time.sleep(2)
        
        print("\n❌ Cannot connect to ESP32!")
        print("\n📋 TROUBLESHOOTING CHECKLIST:")
        print("   1. Is ESP32 powered on? (Check power LED)")
        print("   2. Is laptop connected to 'PRISM-Traffic' WiFi?")
        print("   3. Can you open http://192.168.4.1/status in browser?")
        print("   4. Try pinging ESP32: ping 192.168.4.1")
        print("\n⚠️ Running in SIMULATION MODE (no hardware control)\n")
        self.esp32_connected = False
    
    def setup_detection_zones(self, frame_height, frame_width):
        """Define detection zones for T-intersection"""
        
        # Adjust these values based on your camera view
        zone_height = frame_height // 3
        zone_width = frame_width // 3
        
        # North lane (top center)
        self.zones['north'] = {
            'x1': frame_width // 3,
            'y1': 0,
            'x2': 2 * frame_width // 3,
            'y2': zone_height,
            'color': (0, 255, 0),
            'name': 'NORTH'
        }
        
        # West lane (left center)
        self.zones['west'] = {
            'x1': 0,
            'y1': frame_height // 3,
            'x2': zone_width,
            'y2': 2 * frame_height // 3,
            'color': (255, 0, 0),
            'name': 'WEST'
        }
        
        # East lane (right center)
        self.zones['east'] = {
            'x1': 2 * frame_width // 3,
            'y1': frame_height // 3,
            'x2': frame_width,
            'y2': 2 * frame_height // 3,
            'color': (0, 0, 255),
            'name': 'EAST'
        }
        
        print(f"\n✅ Detection zones configured for {frame_width}x{frame_height} frame")
    
    def is_in_zone(self, bbox_center, zone):
        """Check if bounding box center is within zone"""
        cx, cy = bbox_center
        return (zone['x1'] <= cx <= zone['x2'] and 
                zone['y1'] <= cy <= zone['y2'])
    
    def detect_vehicles_by_lane(self, frame):
        """Detect vehicles and count them per lane"""
        
        # Run YOLO detection
        results = self.yolo_model(frame, conf=0.4, verbose=False)
        
        # Initialize counts
        lane_counts = {
            'north': {'car': 0, 'bike': 0, 'bus': 0, 'truck': 0},
            'west': {'car': 0, 'bike': 0, 'bus': 0, 'truck': 0},
            'east': {'car': 0, 'bike': 0, 'bus': 0, 'truck': 0}
        }
        
        # Process detections
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                
                if class_id in self.vehicle_classes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    
                    vehicle_type = self.vehicle_classes[class_id]
                    
                    # Determine lane
                    for lane_name, zone in self.zones.items():
                        if self.is_in_zone((center_x, center_y), zone):
                            if vehicle_type == 'car':
                                lane_counts[lane_name]['car'] += 1
                                color = (0, 255, 0)
                            elif vehicle_type == 'motorcycle':
                                lane_counts[lane_name]['bike'] += 1
                                color = (255, 0, 255)
                            elif vehicle_type == 'bus':
                                lane_counts[lane_name]['bus'] += 1
                                color = (0, 165, 255)
                            elif vehicle_type == 'truck':
                                lane_counts[lane_name]['truck'] += 1
                                color = (0, 0, 255)
                            
                            # Draw detection
                            cv2.rectangle(frame, 
                                        (int(x1), int(y1)),
                                        (int(x2), int(y2)),
                                        color, 2)
                            cv2.putText(frame, vehicle_type,
                                      (int(x1), int(y1) - 10),
                                      cv2.FONT_HERSHEY_SIMPLEX,
                                      0.5, color, 2)
                            break
        
        return frame, lane_counts
    
    def calculate_green_duration(self, car_count, lane_name):
        """Calculate optimal green light duration"""
        
        if car_count == 0:
            return self.MIN_GREEN, "EMPTY"
        
        # Base calculation
        duration = self.BASE_GREEN + (car_count * self.TIME_PER_CAR)
        
        # Congestion multipliers
        if car_count > 10:
            duration = int(duration * 1.4)
            status = "HEAVY"
        elif car_count > 5:
            duration = int(duration * 1.2)
            status = "MODERATE"
        else:
            status = "LIGHT"
        
        # Clamp to limits
        duration = max(self.MIN_GREEN, min(duration, self.MAX_GREEN))
        
        return duration, status
    
    def send_to_esp32(self, north_duration, west_duration, east_duration, north_cars, west_cars, east_cars):
        """Send timing commands and car counts to ESP32"""
        
        if not self.esp32_connected:
            return False
        
        try:
            data = {
                'north_green': north_duration,
                'west_green': west_duration,
                'east_green': east_duration,
                'north_cars': north_cars,
                'west_cars': west_cars,
                'east_cars': east_cars,
                'timestamp': datetime.now().isoformat()
            }
            
            response = requests.post(
                f"{self.esp32_url}/update",
                json=data,
                timeout=2
            )
            
            if response.status_code == 200:
                return True
            else:
                print(f"⚠️ ESP32 error: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"❌ Communication error: {e}")
            self.esp32_connected = False
            return False
    
    def draw_zones(self, frame):
        """Draw detection zones on frame"""
        for lane_name, zone in self.zones.items():
            cv2.rectangle(frame,
                        (zone['x1'], zone['y1']),
                        (zone['x2'], zone['y2']),
                        zone['color'], 2)
            
            cv2.putText(frame, zone['name'],
                       (zone['x1'] + 10, zone['y1'] + 30),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, zone['color'], 2)
    
    def draw_dashboard(self, frame, lane_counts, durations, statuses):
        """Draw information overlay"""
        h, w = frame.shape[:2]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (500, 280), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(frame, "T-INTERSECTION CONTROL",
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.9, (0, 255, 255), 2)
        
        # Time
        time_str = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, time_str,
                   (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (255, 255, 255), 2)
        
        # Lane status
        y_pos = 100
        for i, lane in enumerate(['north', 'west', 'east']):
            counts = lane_counts[lane]
            total = counts['car'] + counts['bike'] + counts['bus'] + counts['truck']
            duration = durations[i]
            status = statuses[i]
            
            lane_color = self.zones[lane]['color']
            cv2.putText(frame, f"{lane.upper()}:",
                       (20, y_pos + i*60),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, lane_color, 2)
            
            cv2.putText(frame, f"Cars: {counts['car']}  Total: {total}",
                       (140, y_pos + i*60),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (255, 255, 255), 2)
            
            status_color = (0, 0, 255) if status == "HEAVY" else (0, 255, 0)
            cv2.putText(frame, f"Green: {duration}s ({status})",
                       (20, y_pos + i*60 + 25),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, status_color, 1)
        
        # Connection status
        conn_status = "CONNECTED" if self.esp32_connected else "OFFLINE"
        conn_color = (0, 255, 0) if self.esp32_connected else (0, 0, 255)
        cv2.putText(frame, f"ESP32: {conn_status}",
                   (20, 260),
                   cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, conn_color, 2)
        
        return frame
    
    def run(self, camera_index=0):
        """Main detection loop"""
        
        print("\n[Camera] Opening camera...")
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            print("\nTROUBLESHOOTING:")
            print("  - Is webcam connected?")
            print("  - Try camera_index=1 instead of 0")
            print("  - Check if another program is using camera")
            return
        
        # Get frame dimensions and setup zones
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            self.setup_detection_zones(h, w)
        
        print("\n🎥 Camera running. Press 'q' to quit.\n")
        
        last_update_time = time.time()
        update_interval = 3.0  # Send updates every 3 seconds
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Frame capture failed")
                break
            
            # Detect vehicles by lane
            frame, lane_counts = self.detect_vehicles_by_lane(frame)
            
            # Calculate green durations
            durations = []
            statuses = []
            for lane in ['north', 'west', 'east']:
                car_count = lane_counts[lane]['car']
                duration, status = self.calculate_green_duration(car_count, lane)
                durations.append(duration)
                statuses.append(status)
            
            # Send to ESP32 periodically
            current_time = time.time()
            if current_time - last_update_time >= update_interval:
                # Extract car counts
                north_cars = lane_counts['north']['car']
                west_cars = lane_counts['west']['car']
                east_cars = lane_counts['east']['car']
                
                success = self.send_to_esp32(
                    durations[0], durations[1], durations[2],
                    north_cars, west_cars, east_cars
                )
                if success:
                    print(f"📡 [{datetime.now().strftime('%H:%M:%S')}] Sent: N={durations[0]}s({north_cars} cars), W={durations[1]}s({west_cars} cars), E={durations[2]}s({east_cars} cars)")
                last_update_time = current_time
            
            # Draw visualizations
            self.draw_zones(frame)
            frame = self.draw_dashboard(frame, lane_counts, durations, statuses)
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                cv2.putText(frame, f"FPS: {fps:.1f}",
                           (w - 120, 30),
                           cv2.FONT_HERSHEY_SIMPLEX,
                           0.6, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('T-Intersection Traffic Control', frame)
            
            # Quit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ System shutdown complete")

def main():
    print("\n" + "="*70)
    print("🚦 T-INTERSECTION TRAFFIC SYSTEM - ESP32 HOTSPOT MODE")
    print("="*70)
    print("\n📋 PRE-FLIGHT CHECKLIST:")
    print("   1. ESP32 powered on and running hotspot code")
    print("   2. Laptop connected to 'PRISM-Traffic' WiFi")
    print("   3. Can access http://192.168.4.1/status in browser")
    print("   4. Camera positioned above intersection")
    print("   5. Toy cars ready for testing")
    
    input("\n✅ Press ENTER when ready to start...")
    
    # Camera source
    print("\nCamera Options:")
    print("  0 - Default webcam")
    print("  1 - External USB camera")
    camera_input = input("\nEnter camera index (or press ENTER for 0): ").strip()
    camera = int(camera_input) if camera_input.isdigit() else 0
    
    # Initialize system
    print("\n[Initializing] Starting system...")
    system = TIntersectionTrafficSystem()
    
    if not system.esp32_connected:
        print("\n⚠️ WARNING: ESP32 not connected!")
        choice = input("Continue in simulation mode? (y/n): ").lower()
        if choice != 'y':
            print("Exiting...")
            return
    
    system.run(camera_index=camera)

if __name__ == "__main__":
    main()