import nltk
from nltk.corpus import treebank
from nltk.tokenize import sent_tokenize, word_tokenize

# nltk.download("punkt_tab")
# nltk.download("treebank")
# nltk.download("maxent_ne_chunker")
# nltk.download("words")


def read_file_and_tokenize(path: str) -> list:
    with open(path, "r") as f:
        raw_text = f.read()

    sentences = sent_tokenize(raw_text)
    tokenized = [word_tokenize(sent) for sent in sentences]

    return tokenized


def tokenize_treebank():
    print("\n--- Tokenization & Sentence Splitting ---")

    raw_sent = " ".join([word for word, tag in treebank.tagged_sents()[0]])

    sentences = sent_tokenize(raw_sent)
    tokens = [word_tokenize(s) for s in sentences]

    print("Sentences:", sentences)
    print("Tokens:", tokens)


def task() -> None:
    print("\n--- POS Tagging ---")

    tagged_sents = treebank.tagged_sents()

    train_data = tagged_sents[:3000]
    test_data = tagged_sents[3000:]

    # Unigram
    unigram_tagger = nltk.UnigramTagger(train_data)
    unigram_acc = unigram_tagger.evaluate(test_data)

    # Bigram
    bigram_tagger = nltk.BigramTagger(train_data, backoff=unigram_tagger)
    bigram_acc = bigram_tagger.evaluate(test_data)

    print(f"Bigram accuracy: {(bigram_acc * 100):.2f}%")
    print(f"Unigram accuracy: {(unigram_acc * 100):.2f}%")

    print("\n--- NER ---")

    sentence = test_data[0]

    ne_tree = nltk.ne_chunk(sentence)
    ne_tree.pretty_print()

    print("\nNamed Entities:")
    for subtree in ne_tree:
        if hasattr(subtree, "label"):
            entity = " ".join([word for word, tag in subtree])
            print(subtree.label(), ":", entity)

    print("\n--- NER Analysis ---")
    print("Sentence:", " ".join([word for word, tag in sentence]))

    tokenize_treebank()


def main():
    task()


if __name__ == "__main__":
    main()
