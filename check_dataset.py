from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv(r"C:\breastcancerproj\breast-cancer.csv")

# remove id column if exists
if 'id' in df.columns:
    df = df.drop('id', axis=1)

# =========================
# AUTO DETECT TARGET COLUMN
# =========================
target_column = None

for col in df.columns:
    if df[col].dtype == 'object':
        if df[col].astype(str).str.contains('B|M', na=False).any():
            target_column = col
            break

# fallback (if not found)
if target_column is None:
    target_column = df.columns[-1]

# =========================
# CLEAN TARGET
# =========================
df[target_column] = df[target_column].astype(str).str.strip()
df[target_column] = df[target_column].replace({'B': 0, 'M': 1})

# remove bad rows
df = df.dropna(subset=[target_column])

df[target_column] = df[target_column].astype(int)

# =========================
# FEATURES & TARGET
# =========================
X = df.drop(target_column, axis=1)
y = df[target_column]

# convert everything to numeric safely
X = X.apply(pd.to_numeric, errors='coerce')

# fill missing values
X = X.fillna(X.mean())

# =========================
# TRAIN MODEL
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model Accuracy:", model.score(X_test, y_test))

# =========================
# ROUTES
# =========================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/prediction")
def prediction():
    return render_template("prediction.html", columns=X.columns)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = []

        for col in X.columns:
            value = float(request.form[col])
            input_data.append(value)

        input_data = np.array(input_data).reshape(1, -1)

        pred = model.predict(input_data)

        result = "⚠️ MALIGNANT (Cancer Detected)" if pred[0] == 1 else "✅ BENIGN (No Cancer)"

    except Exception as e:
        result = f"Error: {str(e)}"

    return render_template("result.html", prediction=result)


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)