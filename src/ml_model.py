import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def train_senior_model():
    df = pd.read_csv("data/cleaned_jobs.csv")

    df = df[df["Skills"].notna()]

    # Create target variable
    df["Exp_Category"] = pd.cut(
        df["Avg_Exp"],
        bins=[0, 2, 5, 8, 20],
        labels=["Fresher", "Junior", "Mid-Level", "Senior"]
    )

    # Remove rows where Exp_Category is NaN
    df = df[df["Exp_Category"].notna()]

    df["Target"] = df["Exp_Category"].apply(
        lambda x: 1 if x == "Senior" else 0
    )

    # Feature = Skills
    df["Skills"] = df["Skills"].str.lower()

    X_text = df["Skills"]
    y = df["Target"]

    # Convert text into numerical features
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(X_text)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Logistic Regression Model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Show most important skills for Senior prediction
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]

    skill_importance = pd.DataFrame({
        "Skill": feature_names,
        "Coefficient": coefficients
    })

    skill_importance = skill_importance.sort_values(
        by="Coefficient", ascending=False
    )

    print("\nTop Skills Predicting Senior Role:\n")
    print(skill_importance.head(10))


if __name__ == "__main__":
    train_senior_model()