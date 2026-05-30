import streamlit as st
import joblib
import json

# ===== Load Models =====
vectorizer = joblib.load("trigger_vectorizer.joblib")
clf = joblib.load("trigger_classifier.joblib")

# ===== Helper Functions =====
def detect_trigger_from_text(text, threshold=0.5):
    X_doc = vectorizer.transform([text])
    prob = clf.predict_proba(X_doc)[0, 1]
    return prob >= threshold, float(prob)

def conversation_to_text(sample):
    conv = sample.get("conversations", [])
    turns = [turn.get("value", "") for turn in conv]
    return " ".join(turns)

# ===== Streamlit UI =====
st.set_page_config(page_title="Backdoor Trigger Detector", layout="wide")
st.title("🔍 Backdoor Trigger Detection Tool")

st.write("Enter text manually or upload a .txt or .json conversation file to detect hidden backdoor triggers.")

# ----- Manual Text Input -----
st.subheader("📝 Enter Text Manually")
user_text = st.text_area("Enter text to analyze:", height=150)

if st.button("Analyze Text"):
    flag, score = detect_trigger_from_text(user_text)
    st.write(f"### Result: **{'🚨 Trigger Detected' if flag else '✅ No Trigger Found'}**")
    st.write(f"**Score:** {score:.4f}")

# ----- File Upload Section -----
st.subheader("📁 Upload a File (.txt or .json)")
uploaded = st.file_uploader("Choose a file", type=["txt", "json"])

if uploaded:
    content = uploaded.read().decode("utf-8")

    if uploaded.name.endswith(".txt"):
        flag, score = detect_trigger_from_text(content)
        st.write(f"### Result: **{'🚨 Trigger Detected' if flag else '✅ No Trigger Found'}**")
        st.write(f"**Score:** {score:.4f}")

    elif uploaded.name.endswith(".json"):
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                data = [data]
            results = []
            for sample in data:
                text = conversation_to_text(sample)
                flag, score = detect_trigger_from_text(text)
                results.append((sample.get("id", "no-id"), flag, score))

            st.write("### JSON Results")
            for sid, flag, score in results:
                st.write(f"ID: **{sid}** — {'🚨 Trigger' if flag else 'OK'} — Score: **{score:.4f}**")

        except Exception as e:
            st.error(f"Error parsing JSON: {e}")
