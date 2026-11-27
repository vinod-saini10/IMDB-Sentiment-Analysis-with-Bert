
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from transformers import DataCollatorWithPadding

from src.data_loader import load_imdb_dataset
from src.prediction import model, tokenizer, DEVICE, MAX_LENGTH


def evaluate_model():

    # Load test dataset
    dataset = load_imdb_dataset("test")

    # Tokenization
    def tokenize_function(examples):

        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    # Dynamic padding
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    # DataLoader
    tokenized_dataset.set_format("torch")

    test_loader = DataLoader(
        tokenized_dataset,
        batch_size=16,
        collate_fn=data_collator
    )

    all_predictions = []
    all_labels = []

    model.eval()

    # Model evaluation
    with torch.no_grad():

        for batch in test_loader:

            labels = batch.pop("labels")

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    # Metrics
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions
    )

    recall = recall_score(
        all_labels,
        all_predictions
    )

    f1 = f1_score(
        all_labels,
        all_predictions
    )

    print("\n===== BERT MODEL EVALUATION =====")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=["Negative", "Positive"]
        )
    )

    # Confusion Matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("IMDb BERT Confusion Matrix")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    evaluate_model()
