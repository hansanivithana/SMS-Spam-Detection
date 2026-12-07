
import streamlit as st
import joblib
import re
import string

# -----------------------------
# 1. Load saved model files
# -----------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load("sms_spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    stop_words = joblib.load("stop_words.pkl")

    return model, vectorizer, stop_words


svm_model, tfidf, stop_words = load_artifacts()


# -----------------------------
# 2. Text preprocessing
# -----------------------------

def clean_text(text):

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    words = text.split()
    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# -----------------------------
# 3. Page configuration
# -----------------------------

st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)


# -----------------------------
# 4. Application interface
# -----------------------------

st.title("📩 SMS Spam Detection")

st.write(
    "Enter an SMS message to check "
    "whether it is Spam or Ham."
)

st.divider()

message = st.text_area(
    "Enter your SMS message",
    placeholder="Type or paste your SMS here...",
    height=150
)


# -----------------------------
# 5. Prediction
# -----------------------------

if st.button("Predict", type="primary"):

    if not message.strip():

        st.warning("Please enter an SMS message.")

    else:

        cleaned_message = clean_text(message)

        if not cleaned_message:

            st.warning(
                "The message is empty after preprocessing. "
                "Please enter another message."
            )

        else:

            # Convert message into TF-IDF features
            message_tfidf = tfidf.transform(
                [cleaned_message]
            )

            # Predict using trained SVM
            prediction = svm_model.predict(
                message_tfidf
            )[0]

            st.divider()

            if prediction == "spam":

                st.error("🚨 SPAM MESSAGE")

                st.write(
                    "This message has been classified "
                    "as Spam by the SVM model."
                )

            else:

                st.success("✅ HAM MESSAGE")

                st.write(
                    "This message has been classified "
                    "as Ham (Normal SMS) by the SVM model."
                )

            with st.expander("View prediction details"):

                st.write("Original message:")
                st.write(message)

                st.write("Cleaned message:")
                st.write(cleaned_message)

                st.write("Predicted class:")
                st.write(prediction.upper())
