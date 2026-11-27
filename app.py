
import streamlit as st

from src.prediction import predict_sentiment


# Page configuration
st.set_page_config(
    page_title="IMDb BERT Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


# Application heading
st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review and our fine-tuned BERT model "
    "will predict whether the sentiment is positive or negative."
)


# User input
review = st.text_area(
    "Enter your movie review:",
    placeholder="Write your movie review here...",
    height=180
)


# Prediction button
if st.button("Analyze Sentiment", type="primary"):

    if review.strip():

        with st.spinner("Analyzing your review..."):

            result = predict_sentiment(review)

        sentiment = result["sentiment"]
        confidence = result["confidence"]

        st.divider()

        st.subheader("Prediction Result")

        if sentiment.lower() == "positive":

            st.success("😊 Positive Sentiment")

        elif sentiment.lower() == "negative":

            st.error("😞 Negative Sentiment")

        else:

            st.info(sentiment)

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence}%"
        )

        st.progress(
            min(max(confidence / 100, 0.0), 1.0)
        )

    else:

        st.warning("Please enter a movie review first.")


# Footer
st.divider()

st.caption(
    "Powered by Fine-tuned BERT | IMDb 50K Dataset | PyTorch"
)
