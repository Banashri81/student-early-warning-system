import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import streamlit as st

# ─────────────────────────────────────────
# LOAD DATA
# Your file uses comma separator
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\student-mat.csv", sep=",")
    return df

# ─────────────────────────────────────────
# PREPARE DATA
# Convert text columns to numbers
# G4 is total score (G1+G2+G3 combined = max 60)
# At risk = G4 < 24 (below 40% total)
# ─────────────────────────────────────────
def prepare_data(df):
    df = df.copy()
    le = LabelEncoder()

    text_columns = ["school", "sex", "address", "famsize",
                    "Pstatus", "Mjob", "Fjob", "reason",
                    "guardian", "schoolsup", "famsup",
                    "paid", "activities", "nursery",
                    "higher", "internet", "relationship"]

    for col in text_columns:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # G4 ranges 4-58, pass mark = 24 (40% of 60)
    df["at_risk"] = (df["G4"] < 24).astype(int)
    return df

# ─────────────────────────────────────────
# TRAIN MODEL
# Uses all relevant features from YOUR dataset
# ─────────────────────────────────────────
def train_model(df):
    features = ["age", "studytime", "failures", "absences",
                "health", "famrel", "freetime", "goout",
                "Dalc", "Walc", "G1", "G2", "G3",
                "internet", "higher", "relationship",
                "Medu", "Fedu"]

    X = df[features]
    y = df["at_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)

    return model, features, report, X_test, y_test

# ─────────────────────────────────────────
# FEATURE IMPORTANCE
# Shows WHY student is at risk
# ─────────────────────────────────────────
def get_feature_importance(model, features):
    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)
    return importance

# ─────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────
def main():
    st.set_page_config(page_title="Student Early Warning System",
                       page_icon="🎓", layout="wide")

    st.title("🎓 Student Early Warning System")
    st.write("Predicts which students are at risk of failing **before** the semester ends")

    df = load_data()
    df = prepare_data(df)

    # ── Overview Metrics ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", len(df))
    col2.metric("At Risk", int(df["at_risk"].sum()))
    col3.metric("Safe", int(len(df) - df["at_risk"].sum()))
    col4.metric("Avg Total Score (G4)", int(df["G4"].mean()))

    st.divider()

    # ── Raw Data ──
    st.subheader("📊 Raw Dataset")
    st.dataframe(df[["school", "sex", "age", "failures", "absences",
                      "studytime", "G1", "G2", "G3", "G4", "at_risk"]].head(10))

    st.divider()

    # ── Two Charts Side by Side ──
    left, right = st.columns(2)

    with left:
        st.subheader("⚠️ Risk Distribution")
        fig1, ax1 = plt.subplots()
        counts = df["at_risk"].value_counts().sort_index()
        ax1.bar(["Safe", "At Risk"], counts.values,
                color=["#2ecc71", "#e74c3c"])
        ax1.set_title("How many students are at risk?")
        ax1.set_ylabel("Number of Students")
        for i, v in enumerate(counts.values):
            ax1.text(i, v + 1, str(v), ha="center", fontweight="bold")
        st.pyplot(fig1)

    with right:
        st.subheader("📈 Total Score (G4) Distribution")
        fig2, ax2 = plt.subplots()
        sns.histplot(df["G4"], bins=20, kde=True,
                     color="purple", ax=ax2)
        ax2.axvline(x=24, color="red",
                    linestyle="--", label="Pass Line (24)")
        ax2.set_title("G4 Total Score Distribution")
        ax2.set_xlabel("Total Score G4 (max 60)")
        ax2.legend()
        st.pyplot(fig2)

    st.divider()

    # ── Grade Trend ──
    st.subheader("📉 Grade Trend G1 → G2 → G3")
    st.write("How grades change across 3 periods:")
    fig5, ax5 = plt.subplots(figsize=(10, 4))
    risk_df    = df[df["at_risk"] == 1]
    safe_df    = df[df["at_risk"] == 0]
    ax5.plot(["G1", "G2", "G3"],
             [risk_df["G1"].mean(), risk_df["G2"].mean(), risk_df["G3"].mean()],
             color="#e74c3c", marker="o", linewidth=2, label="At Risk Students")
    ax5.plot(["G1", "G2", "G3"],
             [safe_df["G1"].mean(), safe_df["G2"].mean(), safe_df["G3"].mean()],
             color="#2ecc71", marker="o", linewidth=2, label="Safe Students")
    ax5.set_title("Average Grade Trend — At Risk vs Safe")
    ax5.set_ylabel("Average Grade (0-20)")
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    st.pyplot(fig5)

    st.divider()

    # ── Model Training ──
    st.subheader("🤖 Model Training Results")
    model, features, report, X_test, y_test = train_model(df)
    st.text(report)

    st.divider()

    # ── Feature Importance ──
    st.subheader("🔍 Why Are Students Failing?")
    importance = get_feature_importance(model, features)
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.barplot(data=importance.head(8),
                x="Importance", y="Feature",
                palette="coolwarm", ax=ax3)
    ax3.set_title("Top 8 Factors That Predict Student Failure")
    st.pyplot(fig3)
    st.info("💡 Higher bar = stronger predictor of failure")

    st.divider()

    # ── Correlation Heatmap ──
    st.subheader("🔥 Correlation Heatmap")
    numeric_df = df[["age", "studytime", "failures", "absences",
                     "G1", "G2", "G3", "G4", "health", "goout", "Dalc"]].copy()
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f",
                cmap="coolwarm", ax=ax4)
    ax4.set_title("Correlation Between Key Factors")
    st.pyplot(fig4)

    st.divider()

    # ── Predict Single Student ──
    st.subheader("🔮 Predict a Student's Risk")
    st.write("Enter student details below and click predict:")

    col1, col2 = st.columns(2)
    with col1:
        age          = st.slider("Age", 15, 22, 17)
        studytime    = st.slider("Study Time (1=<2hrs, 4=>10hrs)", 1, 4, 2)
        failures     = st.slider("Past Failures", 0, 3, 0)
        absences     = st.slider("Number of Absences", 0, 90, 5)
        G1           = st.slider("Grade Period 1 (0-20)", 0, 20, 10)
        G2           = st.slider("Grade Period 2 (0-20)", 0, 20, 10)
        G3           = st.slider("Grade Period 3 (0-20)", 0, 20, 10)
        health       = st.slider("Health (1=bad, 5=great)", 1, 5, 3)
        famrel       = st.slider("Family Relations (1-5)", 1, 5, 3)

    with col2:
        freetime     = st.slider("Free Time After School (1-5)", 1, 5, 3)
        goout        = st.slider("Goes Out with Friends (1-5)", 1, 5, 3)
        Dalc         = st.slider("Weekday Alcohol Use (1-5)", 1, 5, 1)
        Walc         = st.slider("Weekend Alcohol Use (1-5)", 1, 5, 1)
        internet     = st.selectbox("Has Internet at Home?", [1, 0],
                                    format_func=lambda x: "Yes" if x==1 else "No")
        higher       = st.selectbox("Wants Higher Education?", [1, 0],
                                    format_func=lambda x: "Yes" if x==1 else "No")
        relationship = st.selectbox("In a Relationship?", [1, 0],
                                    format_func=lambda x: "Yes" if x==1 else "No")
        Medu         = st.slider("Mother Education (0-4)", 0, 4, 2)
        Fedu         = st.slider("Father Education (0-4)", 0, 4, 2)

    if st.button("🔍 Predict Risk", use_container_width=True):

        # ✅ Using DataFrame with column names — fixes the warning!
        input_data = pd.DataFrame([[age, studytime, failures,
                                    absences, health, famrel,
                                    freetime, goout, Dalc, Walc,
                                    G1, G2, G3, internet, higher,
                                    relationship, Medu, Fedu]],
                                   columns=["age", "studytime", "failures",
                                            "absences", "health", "famrel",
                                            "freetime", "goout", "Dalc", "Walc",
                                            "G1", "G2", "G3", "internet", "higher",
                                            "relationship", "Medu", "Fedu"])

        prediction  = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        # Show predicted G4 range
        predicted_g4 = G1 + G2 + G3

        st.divider()
        st.write(f"📊 **Combined Score (G4):** {predicted_g4} / 60")

        if prediction == 1:
            st.error(f"⚠️ AT RISK — {round(probability[1]*100)}% chance of failing")
            st.write("**Recommendations:**")
            st.write("- Assign a mentor or counselor immediately")
            st.write("- Monitor attendance closely")
            st.write("- Reduce alcohol usage and going out")
            st.write("- Provide extra study materials")
        else:
            st.success(f"✅ SAFE — {round(probability[0]*100)}% chance of passing")
            st.write("**Recommendations:**")
            st.write("- Keep monitoring attendance")
            st.write("- Encourage consistent study habits")
            st.write("- Maintain current performance")

if __name__ == "__main__":
    main()