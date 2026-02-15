import pandas as pd
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# loading the dataset
def load_dataset(csv_path):
    # Automatically detect separator (handles \t or comma)
    df = pd.read_csv(csv_path, sep=None, engine='python')

    # Filter for only Sports and Politics as per assignment
    df = df[df["category"].isin(["sport", "politics"])]
    
    # Drop duplicates to ensure validation is meaningful
    df = df.drop_duplicates(subset=['content'])

    # Combine title and content
    texts = (df["title"] + " " + df["content"]).astype(str).tolist()
    labels = df["category"].map({"sport": 0, "politics": 1}).values

    return texts, labels

# preprocessing
def preprocess(text):
    text = text.lower()
    
    # LEAKAGE PREVENTION: Strip the class labels themselves from the text.
    # This prevents models from simply 'finding' the word 'sport' or 'politics'.
    text = text.replace("sport", "").replace("politics", "")
    
    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# training
def main():
    csv_path = "bbc-news-data.csv" 

    texts, labels = load_dataset(csv_path)
    texts = [preprocess(t) for t in texts]

    # Split data FIRST (80/20) with stratification
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    # 4. Feature Representation: TF-IDF with N-Grams
    # ngram_range=(1, 2) allows the model to see bigrams like "prime minister" 
    # or "penalty kick", which prevents overfitting on single ambiguous words.
    tfidf = TfidfVectorizer(
        stop_words="english", 
        ngram_range=(1, 2), 
        max_features=150 # Cap features to prevent memorizing rare noise
    )
    
    X_train = tfidf.fit_transform(X_train_raw)
    X_test = tfidf.transform(X_test_raw)

    # 5. ML Techniques for Comparison (Requirement: At least 3)
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000), # Regularized
        "Linear SVM": LinearSVC(C=0.5, dual=False) # Regularized hyperplane
    }

    print("\n===== Comparative Analysis: Sports vs Politics =====")

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        print(f"\nModel: {name}")
        print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
        print(classification_report(
            y_test, 
            preds, 
            target_names=["SPORTS", "POLITICS"]
        ))

if __name__ == "__main__":
    main()