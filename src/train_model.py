import pandas as pd
import pickle

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


def train_and_save_model():

    df = pd.read_csv("data/cleaned_jobs.csv")

    df = df[df["Skills"].notna()]
    df["Skills"] = df["Skills"].str.lower()
    df["Title"] = df["Title"].str.lower()

    # Only train for Data Scientist role
    df = df[df["Title"].str.contains("data scientist")]

    df["Exp_Category"] = pd.cut(
        df["Avg_Exp"],
        bins=[0, 2, 5, 8, 20],
        labels=["Fresher", "Junior", "Mid-Level", "Senior"]
    )

    df = df[df["Exp_Category"].notna()]

    df["Target"] = df["Exp_Category"].apply(
        lambda x: 1 if x == "Senior" else 0
    )

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["Skills"])
    y = df["Target"]

    model = LogisticRegression()
    model.fit(X, y)

    # Save model and vectorizer
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("✅ Model and Vectorizer Saved Successfully!")


if __name__ == "__main__":
    train_and_save_model()