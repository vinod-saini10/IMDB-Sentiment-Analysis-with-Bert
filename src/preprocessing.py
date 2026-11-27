
def preprocess_text(text, tokenizer, max_length=256):
    """
    Tokenize a single movie review using BERT tokenizer.
    """

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    return encoded


def preprocess_batch(texts, tokenizer, max_length=256):
    """
    Tokenize multiple movie reviews.
    """

    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt"
    )

    return encoded
