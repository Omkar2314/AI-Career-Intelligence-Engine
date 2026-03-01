import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go

from career_engine import build_skill_weights, clean_user_skills

# -------------------------------
# Page Config
# -------------------------------

st.set_page_config(
    page_title="AI Career Intelligence Engine",
    layout="wide"
)

# -------------------------------
# Custom Styling
# -------------------------------

st.markdown("""
<style>
.main {
    background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
}
h1 {
    text-align: center;
    color: white;
}
h3 {
    text-align: center;
    color: #cfd8dc;
}
.block-container {
    padding-top: 2rem;
}
.stMetric {
    background-color: #1c2833;
    padding: 20px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Header
# -------------------------------

st.markdown("<h1>🚀 AI Career Intelligence Engine</h1>", unsafe_allow_html=True)
st.markdown("<h3>Market-Driven Skill Gap & Senior Role Predictor</h3>", unsafe_allow_html=True)

st.divider()

# -------------------------------
# Input Section
# -------------------------------

col1, col2 = st.columns([1, 2])

with col1:
    role = st.selectbox(
        "🎯 Target Role",
        ["data scientist","data analyst","ml engineer"]
    )

with col2:
    user_input = st.text_input(
        "🛠 Enter Your Skills (comma separated)",
        placeholder="python, machine learning, sql"
    )

# -------------------------------
# Processing
# -------------------------------

if user_input:

    user_skills = user_input.split(",")
    cleaned_user_skills = clean_user_skills(user_skills)

    skill_weights = build_skill_weights(role)

    if skill_weights is None or len(skill_weights) == 0:
        st.error("No data available for selected role.")
    else:

        top_market_skills = skill_weights.sort_values(ascending=False).head(15)
        total_market_weight = top_market_skills.sum()

        user_weight = 0
        for skill in cleaned_user_skills:
            if skill in top_market_skills:
                user_weight += top_market_skills[skill]

        readiness_score = (user_weight / total_market_weight) * 100

        # -------------------------------
        # Market Readiness Gauge
        # -------------------------------

        st.subheader("📊 Your Market Position")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=readiness_score,
            title={'text': "Market Readiness %"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#00c853"},
                'steps': [
                    {'range': [0, 40], 'color': "#d32f2f"},
                    {'range': [40, 70], 'color': "#fbc02d"},
                    {'range': [70, 100], 'color': "#2e7d32"}
                ],
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------
        # Senior Probability
        # -------------------------------

        with open("model.pkl", "rb") as f:
            model = pickle.load(f)

        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)

        user_text = " ".join(cleaned_user_skills)
        user_vector = vectorizer.transform([user_text])

        probability = model.predict_proba(user_vector)[0][1] * 100

        st.metric("📈 Senior Role Probability", f"{probability:.2f}%")

        # -------------------------------
        # Missing Skills
        # -------------------------------

        missing_skills = [
            skill for skill in top_market_skills.index
            if skill not in cleaned_user_skills
        ]

        st.subheader("⚠️ Top Missing High-Impact Skills")
        st.write(", ".join(missing_skills[:5]))

        # -------------------------------
        # Skill Comparison Chart
        # -------------------------------

        st.subheader("📊 Skill Comparison")

        market_values = []
        user_values = []

        for skill in top_market_skills.index[:10]:
            market_values.append(top_market_skills[skill])
            user_values.append(
                top_market_skills[skill] if skill in cleaned_user_skills else 0
            )

        chart_df = pd.DataFrame({
            "Skill": top_market_skills.index[:10],
            "Market Demand": market_values,
            "Your Coverage": user_values
        })

        st.bar_chart(chart_df.set_index("Skill"))