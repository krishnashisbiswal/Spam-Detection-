import streamlit as st
import joblib

model = joblib.load("spam_pipeline.pkl")

st.title("📩 Spam Detection App")

message = st.text_area("Enter a message")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message")
    else:
        prob = model.predict_proba([message])[0][1]
        label = "🚨 SPAM" if prob >= 0.5 else "✅ Genuine"

        st.subheader(label)
        st.write(f"Spam Probability: {prob * 100:.2f}%")