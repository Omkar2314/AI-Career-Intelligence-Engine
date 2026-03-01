import pandas as pd
import pickle

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

ROLE_KEYWORDS = {
    "data scientist": ["data scientist"],
    "ml engineer": ["machine learning", "ml engineer"],
    "data analyst": ["data analyst", "analyst"]
}

# -------------------------------
# Skill Cleaning Rules
# -------------------------------

ALIAS_MAP = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "analytics": "data analysis",
    "analytical": "data analysis"
}
NOISE_SKILLS = {
    "data",
    "data science",
    "data scientist",
    "it",
    "basic",
    "science",
    "data analytics"
}

def clean_user_skills(user_skills):

    cleaned = []

    for skill in user_skills:
        skill = skill.lower().strip()

        if skill in ALIAS_MAP:
            skill = ALIAS_MAP[skill]

        if skill not in NOISE_SKILLS:
            cleaned.append(skill)

    return cleaned
# -------------------------------
# 1️⃣ Build Skill Weights
# -------------------------------

def build_skill_weights(role=None):
    df = pd.read_csv("data/cleaned_jobs.csv")

    df = df[df["Skills"].notna()]
    df["Skills"] = df["Skills"].str.lower()
    df["Title"] = df["Title"].str.lower()

    # 🎯 Filter by role if provided
    if role:
        role = role.lower()

    if role in ROLE_KEYWORDS:
        keywords = ROLE_KEYWORDS[role]
        pattern = "|".join(keywords)
        df = df[df["Title"].str.contains(pattern, case=False)]
    else:
        df = df[df["Title"].str.contains(role, case=False)]

    all_skills = df["Skills"].str.split(", ")

    flat_skills = []

    for sublist in all_skills:
        if isinstance(sublist, list):
            for skill in sublist:
                skill = skill.strip()

                if skill in ALIAS_MAP:
                    skill = ALIAS_MAP[skill]

                if skill not in NOISE_SKILLS:
                    flat_skills.append(skill)

    skill_counts = pd.Series(flat_skills).value_counts()

    if len(skill_counts) == 0:
        return None

    max_count = skill_counts.max()
    skill_weights = (skill_counts / max_count).round(2)

    return skill_weights

# -------------------------------
# 2️⃣ Career Readiness Score
# -------------------------------

def calculate_readiness(user_skills, role):

    skill_weights = build_skill_weights(role)

    if skill_weights is None:
        print("No data available for selected role.")
        return

    # ----- USER SKILL CLEANING -----
    cleaned_user_skills = []

    for skill in user_skills:
        skill = skill.lower().strip()

        if skill in ALIAS_MAP:
            skill = ALIAS_MAP[skill]

        if skill not in NOISE_SKILLS:
            cleaned_user_skills.append(skill)

    user_skills = cleaned_user_skills

    # ======= 👇 PASTE NEW SCORING BLOCK HERE 👇 =======

    top_market_skills = skill_weights.sort_values(ascending=False).head(15)

    total_market_weight = top_market_skills.sum()

    user_weight = 0

    for skill in user_skills:
        if skill in top_market_skills:
            user_weight += top_market_skills[skill]

    readiness_score = (user_weight / total_market_weight) * 100

    # ======= END OF SCORING BLOCK =======

    print("\n==============================")
    print(f"Target Role: {role.title()}")
    print(f"Market Readiness Score: {readiness_score:.2f}%")
    print("==============================")

    missing_skills = [
        skill for skill in top_market_skills.index
        if skill not in user_skills
    ]

    print("\nTop Missing High-Impact Skills:")
    print(missing_skills[:5])

    predict_senior_probability(user_skills, role)

def predict_senior_probability(user_skills, role):

    # Load saved model
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    # Clean user input same way as before
    cleaned_user_skills = []

    for skill in user_skills:
        skill = skill.lower().strip()

        if skill in ALIAS_MAP:
            skill = ALIAS_MAP[skill]

        if skill not in NOISE_SKILLS:
            cleaned_user_skills.append(skill)

    user_text = " ".join(cleaned_user_skills)

    user_vector = vectorizer.transform([user_text])

    probability = model.predict_proba(user_vector)[0][1]

    print(f"\n📈 Senior Role Probability: {probability*100:.2f}%")
# -------------------------------
# 3️⃣ Skill–Experience Correlation
# -------------------------------

def skill_experience_correlation():
    df = pd.read_csv("data/cleaned_jobs.csv")

    df = df[df["Skills"].notna()]
    df["Skills"] = df["Skills"].str.lower()

    # 🔥 Create Exp_Category inside this file
    df["Exp_Category"] = pd.cut(
        df["Avg_Exp"],
        bins=[0, 2, 5, 8, 20],
        labels=["Fresher", "Junior", "Mid-Level", "Senior"]
    )

    print("\n==============================")
    print("Skill Distribution by Experience Level")
    print("==============================")

    categories = df["Exp_Category"].dropna().unique()

    for category in categories:
        print(f"\n--- {category} Roles ---")

        subset = df[df["Exp_Category"] == category]

        all_skills = subset["Skills"].str.split(", ")

        flat_skills = [
            skill.strip()
            for sublist in all_skills if isinstance(sublist, list)
            for skill in sublist
        ]

        if flat_skills:
            skill_counts = pd.Series(flat_skills).value_counts().head(5)
            print(skill_counts)
        else:
            print("No skill data available.")

def skill_senior_probability():
    df = pd.read_csv("data/cleaned_jobs.csv")

    df = df[df["Skills"].notna()]
    df["Skills"] = df["Skills"].str.lower()

    # Create Exp_Category
    df["Exp_Category"] = pd.cut(
        df["Avg_Exp"],
        bins=[0, 2, 5, 8, 20],
        labels=["Fresher", "Junior", "Mid-Level", "Senior"]
    )

    skill_data = {}

    for _, row in df.iterrows():
        skills = row["Skills"].split(", ")
        category = row["Exp_Category"]

        for skill in skills:
            skill = skill.strip()

            if skill not in skill_data:
                skill_data[skill] = {"total": 0, "senior": 0}

            skill_data[skill]["total"] += 1

            if category == "Senior":
                skill_data[skill]["senior"] += 1

    results = []

    for skill, counts in skill_data.items():
        if counts["total"] >= 5:  # filter low-frequency noise
            prob = counts["senior"] / counts["total"]
            results.append((skill, round(prob, 2)))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nSkills Most Associated With Senior Roles:\n")

    for skill, prob in results[:10]:
        print(f"{skill} → {prob}")

# -------------------------------
# 🔥 Main Program Menu
# -------------------------------

'''if __name__ == "__main__":

    print("\n===== AI Career Intelligence Engine =====")
    print("1️⃣  Calculate Market Readiness Score")
    print("2️⃣  Analyze Skill–Experience Correlation")
    print("3️⃣  Senior Skill Probability Analysis")

    choice = input("Enter your choice (1 or 2 or 3): ")

    if choice == "1":
        user_input = input("\nEnter your skills separated by comma: ")
        user_skill_list = user_input.split(",")
        calculate_readiness(user_skill_list)

    elif choice == "2":
        skill_experience_correlation()
    
    elif choice == "3":
        skill_senior_probability()
    
    else:
        print("Invalid choice.")'''
if __name__ == "__main__":

    print("\n===== AI Career Intelligence Engine =====")
    print("1️⃣  Calculate Market Readiness Score (Role-Aware)")
    print("=========================================")

    role = input("\nEnter your target role (e.g., data scientist, data analyst, ml engineer): ")

    user_input = input("Enter your skills separated by comma: ")
    user_skill_list = user_input.split(",")

    calculate_readiness(user_skill_list, role)