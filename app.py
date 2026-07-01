import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Late Delivery Prediction",
    page_icon="📦",
    layout="wide"
)

# Load files
model = joblib.load("final_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
feature_importance = pd.read_csv("feature_importance.csv")

st.title("📦 Supply Chain Late Delivery Prediction")

st.write(
    """
Predict whether an order is likely to be delivered late using the trained
Decision Tree model.
"""
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Project",
        "Predict",
        "Feature Importance"
    ]
)

# -------------------------------------------------------

if page == "Project":

    st.header("Project Overview")

    st.write("**Problem:** Predict late delivery risk.")

    st.write("**Model:** Decision Tree Classifier")

    st.write("**Accuracy:** 90.67%")

    st.write("**F1 Score:** 91.50%")

    st.write("**ROC AUC:** 90.56%")

# -------------------------------------------------------

elif page == "Predict":

    st.header("Batch Prediction")

    uploaded_file = st.file_uploader(
        "Upload Processed CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        missing = list(
            set(feature_columns) - set(data.columns)
        )

        if len(missing) > 0:

            st.error("Uploaded file has missing columns.")

            st.write(missing)

        else:

            predictions = model.predict(
                data[feature_columns]
            )

            probability = model.predict_proba(
                data[feature_columns]
            )[:,1]

            output = data.copy()

            output["Prediction"] = predictions

            output["Probability"] = probability

            st.success("Prediction Completed")

            st.dataframe(output.head())

            csv = output.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions",
                csv,
                "predictions.csv",
                "text/csv"
            )

# -------------------------------------------------------

elif page == "Feature Importance":

    st.header("Top Important Features")

    st.dataframe(feature_importance.head(20))

    st.bar_chart(
        feature_importance.head(20).set_index("Feature")
    )