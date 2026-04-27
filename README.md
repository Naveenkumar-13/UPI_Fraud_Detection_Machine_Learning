# UPI Fraud Detection System

A Machine Learning based web application that predicts whether a UPI transaction is **Fraudulent** or **Genuine**.

## Features
- Predicts fraud transactions in real-time
- User-friendly web interface
- Uses XGBoost Machine Learning model
- Automatic browser opening when app runs

## Technologies Used
- Python
- Flask
- HTML
- CSS
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

## Project Structure
UPI_Fraud_Detection/
│
├── data/
│   └── dataset.csv
│
├── model/
│   ├── fraud_model.pkl
│   ├── upi_encoder.pkl
│   ├── gateway_encoder.pkl
│   ├── state_encoder.pkl
│   ├── type_encoder.pkl
│   └── category_encoder.pkl
│
├── templates/
│   └── index.html
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md

## Installation

1. Clone repository

```bash
git clone https://github.com/yourusername/UPI_Fraud_Detection_Machine_learning.git
