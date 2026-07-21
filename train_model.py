from flask import Flask, render_template, request
import joblib

# Create Flask app
app = Flask(__name__)

# Load the trained model and TF-IDF vectorizer
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        email = request.form["email"]

        # Convert email into TF-IDF features
        email_vector = vectorizer.transform([email])

        # Predict
        result = model.predict(email_vector)[0]

        if result == 1:
            prediction = "⚠️ Phishing Email"
        else:
            prediction = "✅ Legitimate Email"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)