
import os
import joblib
import gradio as gr

# Load the saved machine learning model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "scamshield_model.pkl")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
vectorizer = saved_data["vectorizer"]

# Suspicious keyword list
suspicious_keywords = [
    "urgent", "winner", "won", "prize", "claim",
    "free", "click", "verify", "account blocked",
    "otp", "bank", "password", "limited time",
    "cash", "reward", "congratulations"
]

# Analyze a message
def analyze_message(message):

    if not message or not message.strip():
        return "Please enter a message.", "", ""

    features = vectorizer.transform([message])

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    spam_probability = probabilities[1] * 100

    found_keywords = [
        word for word in suspicious_keywords
        if word in message.lower()
    ]

    if prediction == 1:
        result = "🚨 SPAM / SUSPICIOUS MESSAGE"
        advice = (
            "Avoid clicking suspicious links or sharing "
            "OTPs, passwords or banking details."
        )
    else:
        result = "✅ LIKELY GENUINE MESSAGE"
        advice = (
            "No spam pattern was detected. Still verify "
            "the sender before trusting links or requests."
        )

    keyword_result = (
        ", ".join(found_keywords)
        if found_keywords
        else "No listed suspicious keywords found."
    )

    return (
        result,
        f"Estimated spam probability: {spam_probability:.2f}%",
        f"Suspicious keywords: {keyword_result}\n\nSafety advice: {advice}"
    )


# Build the dashboard
with gr.Blocks(
    theme=gr.themes.Soft(),
    title="ScamShield AI"
) as demo:

    gr.Markdown("""
    # 🛡️ ScamShield AI
    ### Intelligent Scam Message & Phishing Detector

    Analyze suspicious SMS messages using Machine Learning.
    """)

    message_input = gr.Textbox(
        label="Enter your message",
        placeholder="Paste your SMS message here...",
        lines=5
    )

    analyze_button = gr.Button(
        "🔍 Analyze Message",
        variant="primary"
    )

    result_output = gr.Textbox(
        label="Detection Result",
        interactive=False
    )

    confidence_output = gr.Textbox(
        label="AI Probability",
        interactive=False
    )

    keyword_output = gr.Textbox(
        label="Suspicious Words & Safety Advice",
        lines=4,
        interactive=False
    )

    analyze_button.click(
        fn=analyze_message,
        inputs=message_input,
        outputs=[
            result_output,
            confidence_output,
            keyword_output
        ]
    )

    gr.Markdown("""
    ---
    **Technology:** Python | TF-IDF | Multinomial Naive Bayes | Gradio

    Educational prototype trained on English SMS messages.
    Predictions are not guarantees of message safety.
    """)


# Start the application on Render
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
