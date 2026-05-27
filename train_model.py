"""
train_model.py
Trains a Linear Regression model on Hyderabad house price data
and saves it with joblib for use in the Streamlit app.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import os

def train_and_save_model():
    print("📦 Loading dataset...")
    df = pd.read_csv("hyderabad_houses.csv")

    print(f"   Dataset shape: {df.shape}")
    print(f"   Locations: {df['location'].unique().tolist()}")
    print(f"   BHK range: {df['bhk'].min()} – {df['bhk'].max()}")
    print(f"   Sqyds range: {df['sqyds'].min()} – {df['sqyds'].max()}")

    # Encode categorical location column
    le = LabelEncoder()
    df["location_encoded"] = le.fit_transform(df["location"])

    # Features and target
    X = df[["location_encoded", "bhk", "sqyds"]]
    y = df["price"]

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\n🤖 Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\n📊 Model Performance:")
    print(f"   R² Score  : {r2:.4f}  ({r2 * 100:.1f}% accuracy)")
    print(f"   MAE       : ₹ {mae:,.0f}")

    # Save model, encoder, and metadata
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/house_price_model.pkl")
    joblib.dump(le, "model/label_encoder.pkl")

    metadata = {
        "r2_score": round(r2, 4),
        "mae": round(mae, 2),
        "locations": le.classes_.tolist(),
        "feature_names": ["location_encoded", "bhk", "sqyds"],
    }
    joblib.dump(metadata, "model/metadata.pkl")

    print("\n✅ Model saved to model/house_price_model.pkl")
    print("✅ Encoder saved to model/label_encoder.pkl")
    print("✅ Metadata saved to model/metadata.pkl")
    return metadata

if __name__ == "__main__":
    train_and_save_model()
