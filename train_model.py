import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

os.makedirs("model", exist_ok=True)

data = pd.read_csv("data/dataset.csv")

print("Dataset Loaded Successfully")

data["Date"] = pd.to_datetime(data["Date"])

data["day"] = data["Date"].dt.day
data["month"] = data["Date"].dt.month
data["hour"] = data["Date"].dt.hour

data["transaction_id"] = data["transaction_id"].astype(str)
data["transaction_id"] = data["transaction_id"].str.replace(r"\D", "", regex=True)
data["transaction_id"] = pd.to_numeric(data["transaction_id"], errors="coerce")
data["transaction_id"].fillna(0, inplace=True)

upi_encoder = LabelEncoder()
gateway_encoder = LabelEncoder()
state_encoder = LabelEncoder()
type_encoder = LabelEncoder()
category_encoder = LabelEncoder()

data["upi_id_encoded"] = upi_encoder.fit_transform(data["upi_id"])
data["gateway_encoded"] = gateway_encoder.fit_transform(data["payment_gateway"])
data["state_encoded"] = state_encoder.fit_transform(data["transaction_state"])
data["type_encoded"] = type_encoder.fit_transform(data["transaction_Type"])
data["category_encoded"] = category_encoder.fit_transform(data["transaction_Category"])

fraud = data[data["fraud_risk"] == 1]
genuine = data[data["fraud_risk"] == 0].sample(len(fraud), random_state=42)
data = pd.concat([fraud, genuine])

X = data[[
    "upi_id_encoded",
    "transaction_id",
    "gateway_encoded",
    "amount",
    "state_encoded",
    "type_encoded",
    "category_encoded",
    "day",
    "month",
    "hour"
]]

y = data["fraud_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=5,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "model/fraud_model.pkl")
joblib.dump(upi_encoder, "model/upi_encoder.pkl")
joblib.dump(gateway_encoder, "model/gateway_encoder.pkl")
joblib.dump(state_encoder, "model/state_encoder.pkl")
joblib.dump(type_encoder, "model/type_encoder.pkl")
joblib.dump(category_encoder, "model/category_encoder.pkl")

print("Model Saved Successfully")