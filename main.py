import nltk
from nltk.corpus import conll2000, treebank
from nltk.draw import TreeWidget
from nltk.draw.util import CanvasFrame

nltk.download("conll2000")


def read_file_and_tokenize(path: str) -> list:
    with open(path, "r") as f:
        raw_text = f.read()
        f.close()
    token_text = nltk.word_tokenize(raw_text)
    return token_text


def evaluate_chunker(grammar, test_data):
    cp = nltk.RegexpParser(grammar)
    accuracy = cp.accuracy(test_data)
    print(f"\n--- Results ---")
    print(accuracy)


def chunker() -> None:
    train_data = conll2000.chunked_sents("train.txt")[:3000]
    test_data = conll2000.chunked_sents("test.txt")

    sentence = conll2000.sents()[5]
    tagged_sentence = nltk.pos_tag(sentence)
    # grammar = r"""
    # NP: {<DT>?<JJ>*<NN.*>+}
    #     {<NP><IN><NP>}
    # """
    grammar = r"""
                NP: {<DT>?<JJ>*<NN.*>+<IN>?<NN.*>*}  
                    }<VB.*|IN>{
                """
    chunk_parser = nltk.RegexpParser(grammar)
    chunk_tree = chunk_parser.parse(tagged_sentence)
    chunk_tree.pretty_print()

    evaluate_chunker(grammar, test_data)


def main():
    chunker()


if __name__ == "__main__":
    main()
