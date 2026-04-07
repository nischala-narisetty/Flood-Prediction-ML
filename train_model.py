import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

print("🚀 Starting training...")

# create model folder
os.makedirs("model", exist_ok=True)

# load dataset
data = pd.read_csv("dataset/flood_dataset.csv")

print("✅ Dataset loaded")

# drop id column
if "id" in data.columns:
    data = data.drop("id", axis=1)

# split data
target = data.columns[-1]
X = data.drop(target, axis=1)
y = data[target]

# split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("🧠 Training model...")

model = RandomForestRegressor()
model.fit(X_train, y_train)

print("💾 Saving model...")

joblib.dump(model, "model/model.pkl")

print("🎉 Model saved successfully!")