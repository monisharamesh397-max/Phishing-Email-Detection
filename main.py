from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "emails.csv"
MODEL_FILE = BASE_DIR / "phishing_model.joblib"
MATRIX_FILE = BASE_DIR / "confusion_matrix.png"

def main():
    data = pd.read_csv(DATA_FILE)
    data = data.dropna(subset=["email_text", "label"])

    X = data["email_text"].astype(str)
    y = data["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print("\\nPHISHING EMAIL DETECTION RESULTS")
    print("--------------------------------")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    matrix = confusion_matrix(y_test, predictions, labels=["phishing", "safe"])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Phishing", "Safe"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MATRIX_FILE)
    print(f"\\nConfusion matrix saved to: {MATRIX_FILE.name}")

    joblib.dump(model, MODEL_FILE)
    print(f"Trained model saved to: {MODEL_FILE.name}")

    print("\\nTry a sample email:")
    sample = ["Urgent! Verify your password now to avoid account suspension"]
    print(f"Email: {sample[0]}")
    print(f"Prediction: {model.predict(sample)[0].upper()}")

if __name__ == "__main__":
    main()
