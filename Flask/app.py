import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("HDI.pkl", "rb"))


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/Prediction")
def prediction():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    life = float(request.form["life"])
    mean = float(request.form["school"])
    expected = float(request.form["expected"])
    gni = float(request.form["gni"])

    data = pd.DataFrame([[life, mean, expected, gni]], columns=[
        "Life expectancy",
        "Mean years of schooling",
        "Expected years of schooling",
        "Gross National Income (GNI) per capita"
    ])

    output = model.predict(data)

    prediction = round(float(output[0]), 3)

    if prediction < 0.55:
        category = "Low HDI"
    elif prediction < 0.70:
        category = "Medium HDI"
    elif prediction < 0.80:
        category = "High HDI"
    else:
        category = "Very High HDI"

    return render_template(
        "resultnew.html",
        prediction_text=f"{category} : {prediction}"
    )


if __name__ == "__main__":
    app.run(debug=True)