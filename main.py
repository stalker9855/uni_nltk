from typing import Any
from nltk import FreqDist, LancasterStemmer, PorterStemmer
import nltk
import requests
from nltk.corpus import words
from bs4 import BeautifulSoup

# nltk.download('stopwords')
# nltk.download("names")
# nltk.download("punkt")
# nltk.download("averaged_perceptron_tagger")
# nltk.download("maxent_ne_chunker")
# nltk.download("words")

porter = PorterStemmer()
lancaster = LancasterStemmer()

def read_file_and_tokenize(path: str) -> list:
    with open(path, "r") as f:
        raw_text = f.read()
        f.close()
    token_text = tokenize_text(raw_text)
    return token_text

def tokenize_text(text: str) -> list:
    pattern = r"""
        \d{1,2}[/-]\d{1,2}[/-]\d{2,4}   
        | [A-Z][a-z]+(?:\s[A-Z][a-z]+)* 
        | \w+                           
        | [.,!?;:]                      
    """
    tokens = nltk.regexp_tokenize(text, pattern, flags=nltk.re.VERBOSE)
    return tokens

def stem_tokens(tokens: list) -> tuple[list, list]:
    porter_stem = [porter.stem(token) for token in tokens]
    lancaster_stem = [lancaster.stem(token) for token in tokens]
    return porter_stem, lancaster_stem


def get_list_words_from_url(url: str):

    response = requests.get(url)
    response.raise_for_status()
    soap = BeautifulSoup(response.text, "html.parser")
    text = soap.get_text(separator=" ")
    pattern = r"\w+"
    tokens = nltk.regexp_tokenize(text, pattern)

    return [token for token in tokens if token.lower() not in words.words()]


def main():
    tokens = read_file_and_tokenize("./comparative_sentences/labeledSentences.txt")
    print(nltk.Text(tokens))
    porter_tokens, lancaster_tokens = stem_tokens(tokens)
    print(tokens[:10])
    print(porter_tokens[:10])
    print(lancaster_tokens[:10])
    url = "https://www.nltk.org/"

    list_url_words = get_list_words_from_url(url=url)

    print(list_url_words)


if __name__ == "__main__":
    main()
