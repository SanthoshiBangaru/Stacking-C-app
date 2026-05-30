import warnings
warnings.filterwarnings("ignore")

import os
import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.datasets import load_wine

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)

from sklearn.neighbors import KNeighborsClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Stacking Classifier Dashboard",
    page_icon="🍷",
    layout="wide"
)

# =====================================================
# CSS
# =====================================================

try:
    with open("style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )
except:
    pass

# =====================================================
# DATASET
# =====================================================

@st.cache_data
def load_data():

    os.makedirs("data", exist_ok=True)

    dataset_path = "data/wine.csv"

    if os.path.exists(dataset_path):
        return pd.read_csv(dataset_path)

    wine = load_wine()

    df = pd.DataFrame(
        wine.data,
        columns=wine.feature_names
    )

    df["target"] = wine.target

    df.to_csv(
        dataset_path,
        index=False
    )

    return df

df = load_data()

# =====================================================
# TITLE
# =====================================================

st.title("🍷 Stacking Classifier Dashboard")

st.markdown("""
### Wine Classification using Ensemble Learning

Base Models

- Random Forest Classifier
- Gradient Boosting Classifier
- KNN Classifier

Meta Learner

- Logistic Regression
""")

# =====================================================
# OVERVIEW
# =====================================================

st.header("📊 Dataset Overview")

c1,c2,c3,c4 = st.columns(4)

c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Missing", df.isnull().sum().sum())
c4.metric("Duplicates", df.duplicated().sum())

st.dataframe(df.head())

with st.expander("Dataset Statistics"):
    st.dataframe(df.describe())

# =====================================================
# TARGET DISTRIBUTION
# =====================================================

st.header("📈 Target Distribution")

fig = px.histogram(
    df,
    x="target",
    color="target",
    title="Wine Classes"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# CORRELATION
# =====================================================

st.header("🔥 Correlation Heatmap")

fig, ax = plt.subplots(
    figsize=(12,8)
)

sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)

# =====================================================
# FEATURES
# =====================================================

X = df.drop(
    "target",
    axis=1
)

y = df["target"]

# =====================================================
# SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# STACKING MODEL
# =====================================================

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

gb = GradientBoostingClassifier(
    random_state=42
)

knn = KNeighborsClassifier(
    n_neighbors=5
)

estimators = [
    ("rf", rf),
    ("gb", gb),
    ("knn", knn)
]

stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(
        max_iter=5000
    ),
    n_jobs=-1
)

stack_model.fit(
    X_train,
    y_train
)

y_pred = stack_model.predict(
    X_test
)

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

cv = cross_val_score(
    stack_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

st.header("📊 Model Performance")

m1,m2,m3,m4,m5 = st.columns(5)

m1.metric("Accuracy", round(accuracy,4))
m2.metric("Precision", round(precision,4))
m3.metric("Recall", round(recall,4))
m4.metric("F1 Score", round(f1,4))
m5.metric("CV Score", round(cv.mean(),4))

# =====================================================
# CONFUSION MATRIX
# =====================================================

st.header("📌 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

st.pyplot(fig)

# =====================================================
# REPORT
# =====================================================

st.header("📋 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

st.dataframe(
    pd.DataFrame(report).transpose()
)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.header("🔥 Feature Importance")

rf.fit(
    X_train,
    y_train
)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# MODEL COMPARISON
# =====================================================

st.header("⚔️ Model Comparison")

models = {
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "KNN": KNeighborsClassifier(),
    "Stacking Classifier": stack_model
}

results = []

for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    pred = model.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        pred
    )

    results.append(
        [name, acc]
    )

comparison_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy"
    ]
)

comparison_df = comparison_df.sort_values(
    by="Accuracy",
    ascending=False
)

comparison_df["Rank"] = range(
    1,
    len(comparison_df)+1
)

st.dataframe(
    comparison_df,
    use_container_width=True
)

fig = px.bar(
    comparison_df,
    x="Model",
    y="Accuracy",
    text="Accuracy",
    title="Model Comparison"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# INSIGHTS
# =====================================================

best_model = comparison_df.iloc[0]["Model"]

best_score = comparison_df.iloc[0]["Accuracy"]

top_feature = importance.iloc[0]["Feature"]

st.success(
f"""
🏆 Best Model: {best_model}

Accuracy: {best_score:.4f}

Most Important Feature:
{top_feature}

Stacking combines predictions
from multiple classifiers and
improves robustness.
"""
)

# =====================================================
# PREDICTION
# =====================================================

st.header("🔮 Predict Wine Class")

user_input = {}

cols = st.columns(3)

for i, feature in enumerate(X.columns):

    with cols[i % 3]:

        user_input[feature] = st.number_input(
            feature,
            value=float(
                X[feature].mean()
            )
        )

input_df = pd.DataFrame(
    [user_input]
)

if st.button("Predict Wine Class"):

    pred = stack_model.predict(
        input_df
    )[0]

    st.markdown(
        f"""
        <div class='prediction-box'>
        Predicted Wine Class
        <br><br>
        {pred}
        </div>
        """,
        unsafe_allow_html=True
    )

# =====================================================
# SAVE RESULTS
# =====================================================

st.header("💾 Save Results")

os.makedirs(
    "data",
    exist_ok=True
)

pred_file = (
    "data/stacking_classifier_predictions.csv"
)

comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

comparison.to_csv(
    pred_file,
    index=False
)

rank_file = (
    "data/model_comparison.csv"
)

comparison_df.to_csv(
    rank_file,
    index=False
)

st.success(
    f"Predictions saved to {pred_file}"
)

st.success(
    f"Rankings saved to {rank_file}"
)

with open(pred_file, "rb") as f:
    st.download_button(
        "Download Predictions CSV",
        f,
        "stacking_classifier_predictions.csv",
        "text/csv"
    )

st.success(
    "Dashboard Loaded Successfully ✅"
)