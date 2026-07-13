import joblib

print("=" * 70)
print("RESUME SCREENING AND CANDIDATE CATEGORISATION SYSTEM")
print("=" * 70)

# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load("models/resume_pipeline.pkl")

# ============================================================
# USER INPUT
# ============================================================

resume = input("\nPaste Resume Text:\n\n")

# ============================================================
# PREDICTION
# ============================================================

prediction = model.predict([resume])[0]

print("\n" + "=" * 70)
print("PREDICTION RESULT")
print("=" * 70)

print("Predicted Category :", prediction)

# ============================================================
# CONFIDENCE
# ============================================================

try:

    confidence = model.predict_proba([resume]).max() * 100

    print(f"Confidence : {confidence:.2f}%")

except:

    print("Confidence : Not Available (Linear SVM)")

# ============================================================
# RECOMMENDATION
# ============================================================

print("\nRecommendation")

print(f"- Candidate is best suited for the {prediction} domain.")
print("- Proceed with technical evaluation.")
print("- Verify skills through interviews.")
print("- Review project experience.")
print("- Conduct final HR assessment.")

print("\n" + "=" * 70)