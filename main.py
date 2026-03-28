import spacy

nlp = spacy.load("en_core_web_sm")


def preprocess_text(text: str):
    print("\n--- Sentence segmentation & tokenization ---")

    doc = nlp(text)

    sentences = list(doc.sents)
    processed_sentences = []

    for sent in sentences:
        tokens = [
            token.lemma_.lower()
            for token in sent
            if not token.is_stop and not token.is_punct
        ]
        processed_sentences.append(tokens)

    print("\nSentences:")
    for s in sentences:
        print(s)

    print("\nFiltered tokens:")
    for t in processed_sentences:
        print(t)

    return sentences, processed_sentences


def get_question_type(question: str):
    q = question.lower()

    if "who" in q:
        return "PERSON_OR_ORG"
    elif "when" in q:
        return "DATE_TIME"
    elif "where" in q:
        return "LOCATION"
    else:
        return "UNKNOWN"


def find_relevant_sentence(question_tokens, sentences, processed_sentences):
    best_score = 0
    best_index = 0

    for i, sent_tokens in enumerate(processed_sentences):
        score = len(set(question_tokens) & set(sent_tokens))

        if score > best_score:
            best_score = score
            best_index = i

    return sentences[best_index]


def extract_answer(sentence, q_type):
    doc = nlp(sentence.text)

    for ent in doc.ents:
        if q_type == "PERSON_OR_ORG" and ent.label_ in ["PERSON", "ORG"]:
            return ent.text

        if q_type == "DATE_TIME" and ent.label_ in ["DATE", "TIME"]:
            return ent.text

        if q_type == "LOCATION" and ent.label_ in ["GPE", "LOC"]:
            return ent.text

    return "No answer found"


def answer_question(question, sentences, processed_sentences):
    print("\n--- Question ---")
    print(question)

    q_doc = nlp(question)

    question_tokens = [
        token.lemma_.lower()
        for token in q_doc
        if not token.is_stop and not token.is_punct
    ]

    print("Tokens:", question_tokens)

    q_type = get_question_type(question)
    print("Question type:", q_type)

    relevant_sentence = find_relevant_sentence(
        question_tokens, sentences, processed_sentences
    )

    print("Relevant sentence:", relevant_sentence)

    answer = extract_answer(relevant_sentence, q_type)

    return answer


def main():
    text = """
    Barack Obama was born in Hawaii.
    He became President of the United States in 2009.
    Microsoft was founded by Bill Gates in 1975.
    Apple is headquartered in Cupertino.
    """

    sentences, processed_sentences = preprocess_text(text)

    questions = [
        "Who founded Microsoft?",
        "When was Microsoft founded?",
        "Where was Barack Obama born?",
        "Who is the president?",
    ]

    for q in questions:
        ans = answer_question(q, sentences, processed_sentences)
        print("Answer:", ans)


if __name__ == "__main__":
    main()
