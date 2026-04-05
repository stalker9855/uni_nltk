import gensim.downloader as api
import numpy as np
from gensim.models import FastText
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import reuters

glove_model = api.load("glove-wiki-gigaword-100")
# nltk.download('reuters')
# nltk.download('punkt')

print("Розмір словника:", len(glove_model.index_to_key))
print("Розмір вектора:", glove_model.vector_size)


word_pairs = [
    ("king", "queen"),
    ("car", "vehicle"),
    ("computer", "laptop"),
    ("dog", "cat"),
    ("apple", "fruit"),
]

for w1, w2 in word_pairs:
    similarity = glove_model.similarity(w1, w2)
    print(f"{w1} - {w2}: {similarity:.4f}")


target_words = ["king", "computer", "music"]

for word in target_words:
    print(f"\nНайближчі слова до '{word}':")
    similar_words = glove_model.most_similar(word, topn=5)

    for similar_word, score in similar_words:
        print(f"{similar_word}: {score:.4f}")


sentences = [
    ["cat", "is", "an", "animal"],
    ["dog", "is", "a", "pet"],
    ["car", "is", "a", "vehicle"],
    ["bus", "is", "a", "vehicle"],
    ["computer", "works", "with", "data"],
    ["laptop", "is", "a", "computer"],
]


model = FastText(
    sentences=sentences,
    vector_size=100,
    window=3,
    min_count=1,
    workers=4,
    sg=1,
    min_n=3,
    max_n=6,
    epochs=20,
)

print("Computer:", model.wv.most_similar("computer", topn=5))
print("Computer:", model.wv.similarity("computer", "computers"))
print("Dog:", model.wv.similarity("dog", "doggy"))


file_ids = reuters.fileids()[:50]

documents = []

for i, file_id in enumerate(file_ids):
    words = reuters.words(file_id)
    documents.append(TaggedDocument(words=list(words), tags=[str(i)]))

print("Кількість документів:", len(documents))

model = Doc2Vec(documents, vector_size=100, window=5, min_count=2, workers=4, epochs=40)

print("Розмір вектора документа:", model.vector_size)

doc_vectors = []

for i in range(len(documents)):
    doc_vectors.append(model.dv[str(i)])

doc_vectors = np.array(doc_vectors)

print(doc_vectors.shape)

doc1 = model.dv["0"].reshape(1, -1)
doc2 = model.dv["1"].reshape(1, -1)

similarity = cosine_similarity(doc1, doc2)[0][0]

print(f"Подібність документів: {similarity:.4f}")

similar_docs = model.dv.most_similar("0", topn=5)

print("Найближчі документи до документа 0:")
for doc_id, score in similar_docs:
    print(f"Документ {doc_id}: {score:.4f}")

new_text = "oil prices increase in international market".split()

new_vector = model.infer_vector(new_text)

similar_docs = model.dv.most_similar([new_vector], topn=3)

print(similar_docs)
