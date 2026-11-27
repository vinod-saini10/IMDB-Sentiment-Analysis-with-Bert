
import torch
import torch.nn.functional as F

from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from src.preprocessing import preprocess_text


# Model directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models"

MAX_LENGTH = 256


# Select device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Verify model directory
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model directory not found: {MODEL_PATH}"
    )


# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)


# Load trained BERT model
model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.to(DEVICE)
model.eval()


def predict_sentiment(review):

    """
    Predict positive or negative sentiment.
    """

    # Preprocessing
    inputs = preprocess_text(
        review,
        tokenizer,
        MAX_LENGTH
    )

    # Move tensors to device
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Prediction
    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = F.softmax(
            outputs.logits,
            dim=1
        )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0][predicted_class].item()

    # Sentiment mapping
    id2label = model.config.id2label

    sentiment = id2label.get(
        predicted_class,
        ["NEGATIVE", "POSITIVE"][predicted_class]
    )

    return {
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 2)
    }


if __name__ == "__main__":

    review = """
    The movie was absolutely fantastic.
    The acting and storyline were amazing.
    """

    result = predict_sentiment(review)

    print("\nReview:", review)
    print("Prediction:", result["sentiment"])
    print("Confidence:", result["confidence"], "%")
    print("Device:", DEVICE)
