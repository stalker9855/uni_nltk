from typing import Any
from nltk import FreqDist, LancasterStemmer, PorterStemmer
import nltk
import requests
from nltk.corpus import words
from bs4 import BeautifulSoup
from nltk.corpus import brown

# nltk.download('brown')


def read_file_and_tokenize(path: str) -> list:
    with open(path, "r") as f:
        raw_text = f.read()
        f.close()
    token_text = nltk.word_tokenize(raw_text)
    return token_text


def main():
    # tokens = read_file_and_tokenize("./comparative_sentences/labeledSentences.txt")
    tagged_sents = brown.tagged_sents(categories='romance')

    size = int(len(tagged_sents) * 0.9)
    train_sents = tagged_sents[:size]
    test_sents = tagged_sents[size:]

    default_tagger = nltk.DefaultTagger('NN')
    unigram_tagger = nltk.UnigramTagger(train_sents)
    bigram_tagger = nltk.BigramTagger(train_sents)
    trigram_tagger = nltk.TrigramTagger(train_sents)

    print(f"Default Tagger: {default_tagger.accuracy(test_sents) * 100:.4f}%")
    print(f"Unigram Tagger: {unigram_tagger.accuracy(test_sents) * 100:.4f}%")
    print(f"Bigram Tagger: {bigram_tagger.accuracy(test_sents) * 100:.4f}%")
    print(f"Trigram Tagger: {trigram_tagger.accuracy(test_sents) * 100:.4f}%")

    t1 = nltk.UnigramTagger(train_sents, backoff=default_tagger)
    t2 = nltk.BigramTagger(train_sents, backoff=t1)
    t3 = nltk.TrigramTagger(train_sents, backoff=t2)
    accuracy_t0 = default_tagger.accuracy(test_sents)
    accuracy_t1 = t1.accuracy(test_sents)
    accuracy_t2 = t2.accuracy(test_sents)
    accuracy_t3 = t3.accuracy(test_sents)

    print("\n----------------------\n")
    print(f"Default (Baseline): {accuracy_t0 * 100:.4f}%")
    print(f"Unigram (+backoff): {accuracy_t1 * 100:.4f}%")
    print(f"Bigram (+backoff): {accuracy_t2 * 100:.4f}%")
    print(f"Trigram (+backoff): {accuracy_t3 * 100:.4f}%")





if __name__ == "__main__":
    main()
