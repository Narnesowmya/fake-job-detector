from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    jobdesc = request.form["jobdesc"]
    vect_text = vectorizer.transform([jobdesc])
    prediction = model.predict(vect_text)[0]
    result = "🚨 Fake Job Posting" if prediction == 1 else "✅ Legit Job Posting"
    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
