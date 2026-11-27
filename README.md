# IMDb Movie Review Sentiment Analysis using BERT

## Project Overview

This project uses a fine-tuned BERT model to classify
IMDb movie reviews into Positive and Negative sentiments.

## Technologies Used

- Python
- Natural Language Processing
- BERT
- Hugging Face Transformers
- PyTorch
- Scikit-learn
- Streamlit

## Dataset

IMDb 50K Movie Reviews Dataset.

Source:
https://huggingface.co/datasets/stanfordnlp/imdb

## Project Structure

- model/: Fine-tuned BERT model and tokenizer
- dataset/: Dataset information
- src/: Data loading, preprocessing, prediction and evaluation
- app.py: Streamlit web application

## Installation

Create a virtual environment:

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Run Prediction

python -m src.prediction

## Evaluate Model

python -m src.evaluation

## Run Web Application

streamlit run app.py

## Model

Pretrained model: bert-base-uncased

Fine-tuned on IMDb movie reviews.

Task: Binary Sentiment Classification

Classes:

- Positive
- Negative
