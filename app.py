from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model/model.pkl")

# Load dataset to get feature names
data = pd.read_csv("dataset/flood_dataset.csv")

if "id" in data.columns:
    data = data.drop("id", axis=1)

target = data.columns[-1]
features = data.drop(target, axis=1).columns

@app.route("/")
def home():
    return render_template("index.html", features=features)


@app.route("/predict", methods=["POST"])
def predict():

    values = []

    for feature in features:
        values.append(float(request.form[feature]))

    prediction = model.predict([values])[0]

    result = f"Flood Probability: {round(prediction*100,2)}%"

    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)