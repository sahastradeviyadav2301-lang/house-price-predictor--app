# 🏠 Hyderabad House Price Predictor

A beginner-friendly Machine Learning web application that predicts house prices in Hyderabad using **Linear Regression** and **Streamlit**.

---

## 📁 Project Structure

```
house_price_app/
├── app.py                  # Main Streamlit application
├── train_model.py          # Model training script
├── hyderabad_houses.csv    # Dataset (165 records, 11 locations)
├── requirements.txt        # Python dependencies
├── model/
│   ├── house_price_model.pkl   # Trained Linear Regression model
│   ├── label_encoder.pkl       # Location label encoder
│   └── metadata.pkl            # Model accuracy & location list
└── README.md
```

---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model (already done — skip if model/ folder exists)

```bash
python train_model.py
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📊 Dataset

- **Records:** 165 properties
- **Features:** Location, BHK, Square Yards
- **Target:** Price (₹)
- **Locations covered:**
  - Gachibowli · Kondapur · Madhapur · Kukatpally · Hitech City
  - Banjara Hills · Jubilee Hills · Miyapur · Ameerpet · Secunderabad · Begumpet

---

## 🤖 Model Details

| Item            | Value                      |
|-----------------|----------------------------|
| Algorithm       | Linear Regression          |
| R² Accuracy     | ~93.8%                     |
| Train/Test Split| 80% / 20%                  |
| Encoding        | LabelEncoder for location  |
| Saved with      | joblib                     |

---

## 🎯 Features

- Dropdown to select Hyderabad location
- Number inputs for BHK and Square Yards
- One-click prediction with animated result
- Price displayed in ₹ Lakhs / Crores format
- Model accuracy shown on the page
- Reset button to start fresh

---

## 🛠 Technologies

- **Python 3.9+**
- **Pandas** — data loading & preprocessing
- **NumPy** — numerical operations
- **Scikit-learn** — Linear Regression & LabelEncoder
- **Joblib** — model serialisation
- **Streamlit** — interactive web UI

---

## 📌 Notes

> Prices are estimates based on a sample dataset and Linear Regression model.  
> For production use, a larger real-world dataset with more features (amenities, floor, year built, etc.) would significantly improve accuracy.
