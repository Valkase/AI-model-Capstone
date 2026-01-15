"""
Step 1: Train Traffic Prediction Model
Run this first to create the AI model
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

def load_and_prepare_data():
    """Load both CSV files and combine them"""
    print("Loading traffic data...")
    
    # Load both files
    df1 = pd.read_csv('Traffic.csv')
    df2 = pd.read_csv('TrafficTwoMonth.csv')
    
    # Combine datasets
    df = pd.concat([df1, df2], ignore_index=True)
    print(f"✅ Loaded {len(df)} records")
    
    # Debug: Show actual column names
    print(f"\nColumn names found: {list(df.columns)}")
    
    return df

def engineer_features(df):
    """Create time-based features from the data"""
    print("\nEngineering features...")
    
    # Standardize column names (remove spaces, make lowercase for matching)
    df.columns = df.columns.str.strip()
    
    # Find the correct column names (case-insensitive)
    col_map = {}
    for col in df.columns:
        col_lower = col.lower().replace(' ', '')
        if 'time' in col_lower and 'day' not in col_lower:
            col_map['Time'] = col
        elif 'date' in col_lower:
            col_map['Date'] = col
        elif 'dayoftheweek' in col_lower or 'dayofweek' in col_lower or 'day' in col_lower:
            if 'week' in col_lower:
                col_map['DayOfWeek'] = col
        elif 'carcount' in col_lower:
            col_map['CarCount'] = col
        elif 'bikecount' in col_lower:
            col_map['BikeCount'] = col
        elif 'buscount' in col_lower:
            col_map['BusCount'] = col
        elif 'truckcount' in col_lower or 'truckocunt' in col_lower:
            col_map['TruckCount'] = col
        elif 'total' in col_lower:
            col_map['Total'] = col
    
    print(f"Mapped columns: {col_map}")
    
    # Parse time
    try:
        df['Time'] = pd.to_datetime(df[col_map['Time']], format='%I:%M:%S %p')
    except:
        # Try alternative format
        df['Time'] = pd.to_datetime(df[col_map['Time']])
    
    df['hour'] = df['Time'].dt.hour
    df['minute'] = df['Time'].dt.minute
    
    # Parse date (it's just the day number)
    try:
        df['day'] = pd.to_numeric(df[col_map['Date']])
    except:
        df['day'] = df[col_map['Date']]
    
    # Day of week mapping
    day_map = {
        'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 
        'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6,
        'monday': 0, 'tuesday': 1, 'wednesday': 2,
        'thursday': 3, 'friday': 4, 'saturday': 5, 'sunday': 6
    }
    
    df['day_of_week'] = df[col_map['DayOfWeek']].map(day_map)
    
    # If mapping failed, try extracting day from datetime
    if df['day_of_week'].isna().any():
        df['day_of_week'] = df['day_of_week'].fillna(df['Time'].dt.dayofweek)
    
    # Weekend indicator
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Rush hour detection (7-9 AM and 5-7 PM)
    df['is_rush_hour'] = (
        ((df['hour'] >= 7) & (df['hour'] <= 9)) | 
        ((df['hour'] >= 17) & (df['hour'] <= 19))
    ).astype(int)
    
    # Time of day categories
    df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] <= 11)).astype(int)
    df['is_afternoon'] = ((df['hour'] >= 12) & (df['hour'] <= 17)).astype(int)
    df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] <= 21)).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    
    # Assume data is from months 10 and 11 (Oct/Nov) based on your data
    df['month'] = 10  # Default, adjust if you know the actual months
    
    # Rename vehicle count columns to standard names
    df['CarCount'] = df[col_map['CarCount']]
    df['BikeCount'] = df[col_map['BikeCount']]
    df['BusCount'] = df[col_map['BusCount']]
    df['TruckCount'] = df[col_map['TruckCount']]
    df['Total'] = df[col_map['Total']]
    
    print("✅ Feature engineering complete")
    print(f"\nSample of engineered features:")
    print(df[['hour', 'day_of_week', 'is_weekend', 'is_rush_hour', 'CarCount']].head())
    
    return df

def train_model(df):
    """Train Gradient Boosting model to predict car count"""
    print("\nTraining Gradient Boosting Model...")
    
    # Define features for prediction
    feature_cols = [
        'hour', 'day_of_week', 'is_weekend', 'month', 'day',
        'is_rush_hour', 'is_morning', 'is_afternoon', 'is_evening',
        'BikeCount', 'BusCount', 'TruckCount', 'Total'
    ]
    
    X = df[feature_cols]
    y = df['CarCount']
    
    # Remove any rows with missing values
    mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[mask]
    y = y[mask]
    
    print(f"Training on {len(X)} valid records")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train Gradient Boosting
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n{'='*50}")
    print(f"Model Performance:")
    print(f"  Mean Absolute Error: {mae:.2f} cars")
    print(f"  R² Score: {r2:.3f}")
    print(f"{'='*50}\n")
    
    # Show feature importance
    print("Top 5 Most Important Features:")
    feature_importance = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )[:5]
    for feat, importance in feature_importance:
        print(f"  {feat}: {importance:.3f}")
    
    return model, feature_cols

def save_model(model, feature_cols):
    """Save the trained model"""
    model_data = {
        'model': model,
        'features': feature_cols
    }
    
    joblib.dump(model_data, 'traffic_model_gb.pkl')
    print("\n✅ Model saved as 'traffic_model_gb.pkl'")

def main():
    print("="*60)
    print("🚦 TRAFFIC AI MODEL TRAINING")
    print("="*60)
    
    # Step 1: Load data
    df = load_and_prepare_data()
    
    # Step 2: Engineer features
    df = engineer_features(df)
    
    # Step 3: Train model
    model, feature_cols = train_model(df)
    
    # Step 4: Save model
    save_model(model, feature_cols)
    
    print("\n✅ Training complete! Run 'camera_detection.py' next.")

if __name__ == "__main__":
    main()