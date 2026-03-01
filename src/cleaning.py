import pandas as pd

def clean_data():
    df = pd.read_csv("data/raw_jobs.csv")

    print("Original Shape:", df.shape)

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    # Remove rows where Title is missing
    df.dropna(subset=["Title"], inplace=True)

    # Clean Experience column
    df["Experience"] = df["Experience"].str.replace("Yrs", "", regex=False)
    df["Experience"] = df["Experience"].str.strip()

    # Split experience into min and max
    df[["Min_Exp", "Max_Exp"]] = df["Experience"].str.split("-", expand=True)

    # Convert to numeric
    df["Min_Exp"] = pd.to_numeric(df["Min_Exp"], errors="coerce")
    df["Max_Exp"] = pd.to_numeric(df["Max_Exp"], errors="coerce")

    # Create Average Experience column
    df["Avg_Exp"] = (df["Min_Exp"] + df["Max_Exp"]) / 2

    print("Cleaned Shape:", df.shape)

    df.to_csv("data/cleaned_jobs.csv", index=False)

    print("Feature Engineering Completed 🚀")

if __name__ == "__main__":
    clean_data()