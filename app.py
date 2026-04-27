from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import webbrowser

app = Flask(__name__)

model = joblib.load("model/fraud_model.pkl")

upi_encoder = joblib.load("model/upi_encoder.pkl")
gateway_encoder = joblib.load("model/gateway_encoder.pkl")
state_encoder = joblib.load("model/state_encoder.pkl")
type_encoder = joblib.load("model/type_encoder.pkl")
category_encoder = joblib.load("model/category_encoder.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        upi_id = request.form["upi_id"]

        transaction_id = request.form["transaction_id"]
        transaction_id = ''.join(filter(str.isdigit, transaction_id))
        transaction_id = int(transaction_id) if transaction_id else 0

        payment_gateway = request.form["payment_gateway"]
        amount = float(request.form["amount"])
        transaction_state = request.form["transaction_state"]
        transaction_type = request.form["transaction_type"]
        transaction_category = request.form["transaction_category"]
        date = request.form["date"]

        date = pd.to_datetime(date)
        day = date.day
        month = date.month
        hour = date.hour

        if upi_id not in upi_encoder.classes_:
            upi_encoder.classes_ = np.append(upi_encoder.classes_, upi_id)

        if payment_gateway not in gateway_encoder.classes_:
            gateway_encoder.classes_ = np.append(gateway_encoder.classes_, payment_gateway)

        if transaction_state not in state_encoder.classes_:
            state_encoder.classes_ = np.append(state_encoder.classes_, transaction_state)

        if transaction_type not in type_encoder.classes_:
            type_encoder.classes_ = np.append(type_encoder.classes_, transaction_type)

        if transaction_category not in category_encoder.classes_:
            category_encoder.classes_ = np.append(category_encoder.classes_, transaction_category)

        upi_encoded = upi_encoder.transform([upi_id])[0]
        gateway_encoded = gateway_encoder.transform([payment_gateway])[0]
        state_encoded = state_encoder.transform([transaction_state])[0]
        type_encoded = type_encoder.transform([transaction_type])[0]
        category_encoded = category_encoder.transform([transaction_category])[0]

        features = np.array([[ 
            upi_encoded,
            transaction_id,
            gateway_encoded,
            amount,
            state_encoded,
            type_encoded,
            category_encoded,
            day,
            month,
            hour
        ]])

        prediction = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1]

        if prediction == 1:
            result = f"🚨 Fraud Transaction Detected ({prob*100:.2f}%)"
        else:
            result = f"✅ Genuine Transaction ({(1-prob)*100:.2f}%)"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:5000/")
    app.run(debug=True)