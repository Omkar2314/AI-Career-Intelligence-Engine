import pandas as pd
import matplotlib.pyplot as plt

def perform_eda():
    df = pd.read_csv("data/cleaned_jobs.csv")

    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns)

    # Average Experience
    print("\nAverage Experience Required:")
    print(df["Avg_Exp"].mean())

    # Top Locations
    print("\nTop 5 Hiring Locations:")
    print(df["Location"].value_counts().head())

    # Top Companies
    print("\nTop 5 Hiring Companies:")
    print(df["Company"].value_counts().head())

    # -------- NEW PART (MUST BE INSIDE FUNCTION) --------

    # Create Experience Category
    df["Exp_Category"] = pd.cut(
        df["Avg_Exp"],
        bins=[0, 2, 5, 8, 20],
        labels=["Fresher", "Junior", "Mid-Level", "Senior"]
    )

    print("\nExperience Category Distribution:")
    print(df["Exp_Category"].value_counts())
    
    # -------- SKILL ANALYSIS --------

    df_skills = df[df["Skills"].notna()]

    all_skills = df_skills["Skills"].str.lower().str.split(", ")

    flat_skills = [skill for sublist in all_skills if isinstance(sublist, list) for skill in sublist]

    skill_counts = pd.Series(flat_skills).value_counts().head(10)

    print("\nTop 10 Most Demanded Skills:")
    print(skill_counts)
    
    skill_counts.head(10).plot(kind="bar")
    plt.title("Top 10 Most Demanded Skills")
    plt.xlabel("Skills")
    plt.ylabel("Number of Job Listings")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Plot Experience Distribution
    plt.hist(df["Avg_Exp"].dropna(), bins=10)
    plt.title("Experience Distribution")
    plt.xlabel("Average Experience (Years)")
    plt.ylabel("Number of Jobs")
    plt.show()

if __name__ == "__main__":
    perform_eda()