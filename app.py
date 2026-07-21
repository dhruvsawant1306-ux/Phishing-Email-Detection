from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None

    if request.method == "POST":

        email = request.form["email"]

        email_vector = vectorizer.transform([email])

        result = model.predict(email_vector)[0]

        probability = model.predict_proba(email_vector)[0]

        confidence = round(max(probability) * 100, 2)

        if result == 1:
            prediction = "Phishing Email"
            color = "red"

        else:
            prediction = "Legitimate Email"
            color = "green"

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence,
            color=color,
            email=email
        )

    return render_template("index.html")
if __name__ == "__main__":
    app.run(debug=True)