from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load("models/resume_pipeline.pkl")

# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return render_template("index.html")

# ============================================================
# PREDICT
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    candidate_name = request.form["candidate_name"]

    resume_text = request.form["resume_text"]

    prediction = model.predict([resume_text])[0]

    try:

        confidence = round(

            model.predict_proba([resume_text]).max() * 100,

            2

        )

        confidence = f"{confidence}%"

    except:

        confidence = "Not Available"

    recommendations = {

        "ACCOUNTANT": [
            "Proceed with Accounting Technical Round.",
            "Evaluate Taxation Knowledge.",
            "Verify Financial Reporting Skills.",
            "Assess ERP/Tally Experience."
        ],

        "INFORMATION-TECHNOLOGY": [
            "Schedule Coding Assessment.",
            "Evaluate Programming Skills.",
            "Verify Project Experience.",
            "Proceed with Technical Interview."
        ],

        "ENGINEERING": [
            "Conduct Technical Evaluation.",
            "Verify Engineering Projects.",
            "Assess Problem-Solving Skills.",
            "Schedule Final Interview."
        ],

        "HR": [
            "Evaluate Recruitment Experience.",
            "Assess Communication Skills.",
            "Verify HR Policies Knowledge.",
            "Proceed with HR Manager Round."
        ]

    }

    recommendation = recommendations.get(

        prediction,

        [

            "Candidate matches this domain.",

            "Proceed with Technical Assessment.",

            "Verify Practical Skills.",

            "Schedule Final Interview."

        ]

    )

    return render_template(

        "result.html",

        candidate_name=candidate_name,

        prediction=prediction,

        confidence=confidence,

        recommendation=recommendation

    )

# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5050,

        debug=True

    )