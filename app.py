from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("xgb_fraud_model.pkl")
# xg_scaler = joblib.load("xg_scaler.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_page')
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():

    data = [
        float(request.form['Step']),
        float(request.form['Type']),
        float(request.form['Amount']),
        float(request.form['OldbalanceOrg']),
        float(request.form['NewbalanceOrig']),
        float(request.form['OldbalanceDest']),
        float(request.form['NewbalanceDest'])
    ]

    df = np.array([data])
    pred = model.predict(df)


    result = "Fraud Payment" if pred[0] == 1 else "Not a Fraud Payment"

    return render_template('predict.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)



