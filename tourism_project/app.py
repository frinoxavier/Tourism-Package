
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

#page

st.set_page_config(
    page_title="Tourism Package Prediction",
    layout="wide"
)

st.title(" Wellness Tourism Package Prediction")

st.write(
    "Predict whether a customer is likely to purchase "
    "the Wellness Tourism Package."
)

# load model

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "model_building" / "best_model.joblib"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

st.success("Prediction model loaded successfully!")

# model feature

preprocessor = model.named_steps["preprocessor"]

numerical_columns = list(
    preprocessor.transformers_[0][2]
)

categorical_columns = list(
    preprocessor.transformers_[1][2]
)

feature_columns = list(model.feature_names_in_)

# Extract fitted categorical options
cat_pipeline = preprocessor.named_transformers_["cat"]

encoder = cat_pipeline.named_steps["encoder"]

category_options = dict(
    zip(categorical_columns, encoder.categories_)
)

# Get training medians for numerical defaults
num_pipeline = preprocessor.named_transformers_["num"]

medians = dict(
    zip(
        numerical_columns,
        num_pipeline.named_steps["imputer"].statistics_
    )
)

# customer details

st.header("Enter Customer Details")

st.write("Provide the following customer information.")

integer_columns = {
    "CityTier",
    "NumberOfPersonVisiting",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar"
}

with st.form("customer_form"):

    input_data = {}

    columns = st.columns(2)

    for i, feature in enumerate(feature_columns):

        with columns[i % 2]:

            if feature in categorical_columns:

                options = [
                    x.item() if hasattr(x, "item") else x
                    for x in category_options[feature]
                ]

                input_data[feature] = st.selectbox(
                    feature,
                    options=options
                )

            else:

                default_value = float(medians[feature])

                if feature in integer_columns:

                    input_data[feature] = st.number_input(
                        feature,
                        value=int(round(default_value)),
                        step=1
                    )

                else:

                    input_data[feature] = st.number_input(
                        feature,
                        value=default_value,
                        step=1.0
                    )

    submitted = st.form_submit_button(
        "Predict Purchase",
        use_container_width=True
    )

# prediction

if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    classifier = model.named_steps["classifier"]

    positive_index = list(classifier.classes_).index(1)

    purchase_probability = probabilities[positive_index]

    st.divider()

    st.header("Prediction Results")

    st.metric(
        "Purchase Probability",
        f"{purchase_probability * 100:.2f}%"
    )

    if prediction == 1:

        st.success(
            "The model predicts that this customer "
            "is likely to purchase the Wellness Tourism Package."
        )

    else:

        st.warning(
            "The model predicts that this customer "
            "is unlikely to purchase the Wellness Tourism Package."
        )

    st.caption(
        "Prediction is based on the trained Random Forest model. "
        "Probability is a model estimate, not a guaranteed outcome."
    )

    with st.expander("View customer input data"):

        st.dataframe(input_df, use_container_width=True)
