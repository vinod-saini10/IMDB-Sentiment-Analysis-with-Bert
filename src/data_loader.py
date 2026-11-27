
from datasets import load_dataset


def load_imdb_dataset(split="test"):

    """
    Load IMDb movie review dataset.

    Available splits:
    train, test
    """

    dataset = load_dataset(
        "stanfordnlp/imdb",
        split=split
    )

    print(f"Loaded {split} dataset")
    print(f"Total reviews: {len(dataset)}")

    return dataset


if __name__ == "__main__":

    dataset = load_imdb_dataset("test")

    print(dataset[0])
