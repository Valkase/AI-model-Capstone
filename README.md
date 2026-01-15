# 🚦 Smart Traffic Light Control System
**Grade 12 Capstone Project - Intelligent Traffic Management**

## 📋 Overview
This system uses AI to intelligently control traffic lights based on real-time vehicle detection and learned traffic patterns. It combines:
- **YOLO** for real-time vehicle detection
- **Gradient Boosting** for traffic prediction
- **Adaptive traffic light control** based on congestion levels

---

## 🎯 How It Works

### System Flow
1. **Camera detects vehicles** (cars, bikes, buses, trucks) using YOLO
2. **AI model predicts** expected traffic based on time/day patterns
3. **System compares** actual vs predicted traffic
4. **Traffic light adjusts**:
   - **Normal traffic**: 30 seconds green light
   - **Congestion detected**: Extended green (up to 90 seconds)
   - Adds 2 seconds per extra car above prediction

---

## 📦 Installation

### Requirements
```bash
pip install opencv-python
pip install numpy
pip install pandas
pip install scikit-learn
pip install joblib
pip install ultralytics
```

### File Structure
```
project/
├── Traffic.csv              # Your first CSV file
├── TrafficTwoMonth.csv      # Your second CSV file
├── train_model.py           # Step 1: Train the AI
├── camera_detection.py      # Step 2: Run the system
└── README.md                # This file
```

---

## 🚀 Usage

### Step 1: Train the AI Model
First, train the Gradient Boosting model on your traffic data:

```bash
python train_model.py
```

**What it does:**
- Loads both CSV files (9000+ records)
- Engineers time-based features (rush hour, weekend, time of day)
- Trains Gradient Boosting model to predict car counts
- Saves model as `traffic_model_gb.pkl`
- Shows model accuracy metrics

**Expected output:**
```
==============================================================
🚦 TRAFFIC AI MODEL TRAINING
==============================================================
Loading traffic data...
✅ Loaded 9000 records
Engineering features...
✅ Feature engineering complete

Training Gradient Boosting Model...
==================================================
Model Performance:
  Mean Absolute Error: 4.23 cars
  R² Score: 0.892
==================================================

✅ Model saved as 'traffic_model_gb.pkl'
✅ Training complete! Run 'camera_detection.py' next.
```

### Step 2: Run the Traffic System
Start the real-time detection and control:

```bash
python camera_detection.py
```

**What it does:**
- Opens your camera/video
- Detects vehicles in real-time
- Predicts expected traffic using the trained AI
- Calculates optimal green light duration
- Displays live visualization with traffic light

**Controls:**
- Press **'q'** to quit

---

## 🎨 User Interface

### Display Elements
1. **Traffic Light** (Top Right)
   - Animated green light with duration timer
   - Glowing effect when active

2. **Dashboard** (Top Left)
   - Current time and day
   - Vehicle counts by type (Cars, Bikes, Buses, Trucks)
   - AI prediction vs actual traffic
   - Status: NORMAL or CONGESTION
   - Current action being taken

3. **Video Feed**
   - Bounding boxes around detected vehicles
   - Color-coded by vehicle type:
     - 🟢 Green: Cars
     - 🟣 Magenta: Bikes
     - 🟠 Orange: Buses
     - 🔴 Red: Trucks

---

## 🧠 AI Model Details

### Input Features
The model uses these features to predict traffic:
- **Time features**: hour, day of week, day of month, month
- **Temporal flags**: is_weekend, is_rush_hour, is_morning, is_afternoon, is_evening
- **Vehicle context**: bike count, bus count, truck count, total vehicles

### Output
- Predicted number of cars expected at current time

### Training Data
- 9000+ historical traffic records
- 15-minute intervals
- Multiple vehicle types tracked
- Traffic situation labels (low, normal, heavy)

---

## 🔧 Configuration

### Adjusting Detection Sensitivity
In `camera_detection.py`, line 27:
```python
system = SmartTrafficSystem(
    model_path='yolov8n.pt',
    conf_threshold=0.4  # Lower = more detections (0.3-0.6)
)
```

### Adjusting Traffic Light Timing
In `camera_detection.py`, lines 33-35:
```python
self.BASE_GREEN_TIME = 30  # Standard green (seconds)
self.MAX_GREEN_TIME = 90   # Maximum allowed (seconds)
self.TIME_PER_EXTRA_CAR = 2  # Seconds added per extra car
```

### Using Video File Instead of Camera
```bash
python camera_detection.py
# When prompted, enter: traffic_video.mp4
```

---

## 📊 CSV Data Format

Your CSV files should have these columns:
- **Time**: Format "HH:MM:SS AM/PM"
- **Date**: Day of month
- **Dayoftheweek**: Day name (Monday, Tuesday, etc.)
- **CarCount**: Number of cars
- **BikeCount**: Number of motorcycles
- **BusCount**: Number of buses
- **TruckCount**: Number of trucks
- **Total**: Total vehicles
- **Traffic Situation**: Classification (low, normal, heavy)

---

## 🎓 Project Components

### 1. Vehicle Detection (YOLO)
- Uses YOLOv8n for real-time detection
- Detects: cars (class 2), motorcycles (class 3), buses (class 5), trucks (class 7)
- Draws bounding boxes and labels

### 2. Traffic Prediction (Gradient Boosting)
- Learns patterns from historical data
- Predicts expected traffic at any time
- Accounts for rush hours, weekends, time of day

### 3. Adaptive Control Logic
```python
if actual_cars <= predicted_cars:
    duration = 30 seconds  # Normal traffic
else:
    excess = actual_cars - predicted_cars
    duration = 30 + (excess × 2)  # Extended time
    duration = min(duration, 90)  # Cap at 90s
```

---

## 🐛 Troubleshooting

### Model Not Found Error
```
❌ Model file not found! Run 'train_model.py' first.
```
**Solution:** Run training script first to create the model file.

### YOLO Not Installed
```
⚠️ Ultralytics YOLO not installed
```
**Solution:** `pip install ultralytics`

### Camera Not Opening
**Solution:** Try different source numbers (0, 1, 2) or check camera permissions.

### Poor Detection Accuracy
**Solution:** 
- Adjust `conf_threshold` (0.3-0.6)
- Ensure good lighting
- Use higher resolution video

---

## 📈 Performance Tips

1. **GPU Acceleration**: If you have NVIDIA GPU, install CUDA for faster processing
2. **Model Choice**: YOLOv8n is lightweight. For better accuracy, use YOLOv8s or YOLOv8m
3. **Resolution**: Higher resolution = better detection but slower processing

---

## 🎯 Future Enhancements

- [ ] Multi-lane detection
- [ ] Emergency vehicle priority
- [ ] Network of coordinated traffic lights
- [ ] Historical data logging
- [ ] Mobile app integration
- [ ] Weather condition consideration

---

## 📝 License
Educational project for Grade 12 Capstone

## 👤 Author
Your Name - Smart Traffic System

---

**Questions?** Check the code comments or reach out for help!