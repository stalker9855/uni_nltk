import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

data = {
    "text": [
        "Цей продукт чудовий, я дуже задоволений",
        "Жахлива якість, нікому не раджу",
        "Все працює добре, рекомендую",
        "Марна трата грошей і часу",
        "Швидка доставка та гарний сервіс",
        "Продукт прийшов пошкодженим",
        "Найкращий вибір за свої гроші",
        "Не працює як слід, розчарований",
        "Якість на висоті, куплю ще",
        "Дуже поганий досвід використання",
        "Перевершило всі очікування",
        "Гроші на вітер, товар зламався",
        "Чудовий магазин і персонал",
        "Довго чекав, а прислали не те",
        "Ідеально підходить для моїх потреб",
        "Жахливий запах і колір",
        "Все супер, дякую за якість",
        "Нікому не раджу цей магазин",
        "Дуже задоволений покупкою",
        "Товар не відповідає опису",
    ],
    "label": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
}

df = pd.DataFrame(data)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=42, stratify=df["label"]
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Support Vector Machines": SVC(kernel="linear", probability=True),
    "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
}

results = []

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )

    results.append(
        {
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-score": round(f1, 4),
        }
    )

df_results = pd.DataFrame(results)
print("Results:")
print(df_results.to_string(index=False))

voting_clf = VotingClassifier(
    estimators=[
        ("mnb", models["Multinomial Naive Bayes"]),
        ("svm", models["Support Vector Machines"]),
        ("et", models["Extra Trees"]),
    ],
    voting="soft",
)

voting_clf.fit(X_train_tfidf, y_train)
voting_pred = voting_clf.predict(X_test_tfidf)
voting_acc = accuracy_score(y_test, voting_pred)

print(f"\nModel's accuracy of VotingClassifier: {voting_acc:.4f}")
