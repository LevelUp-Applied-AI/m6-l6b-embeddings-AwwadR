def load_glove_vocab(filepath):
    vocab = set()

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            word = line.split()[0]
            vocab.add(word)

    return vocab


if __name__ == "__main__":
    vocab = load_glove_vocab("data/glove_50k_50d.txt")

    words_to_check = [
        "jordan", "egypt", "football", "tennis", "money",
        "market", "computer", "internet", "happy", "angry"
    ]

    for word in words_to_check:
        if word in vocab:
            print(f"{word}: found")
        else:
            print(f"{word}: NOT found")