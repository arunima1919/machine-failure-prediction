import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Machine Failure Prediction",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------
# 2. Load Saved Model Files
# --------------------------------

@st.cache_resource
def load_files():

    folder = Path(__file__).parent / "models"

    model = joblib.load(
        folder / "random_forest_model.pkl"
    )

    encoder = joblib.load(
        folder / "type_encoder.pkl"
    )

    feature_cols = joblib.load(
        folder / "feature_columns.pkl"
    )

    return model, encoder, feature_cols


try:
    model, encoder, feature_cols = load_files()

except Exception as e:
    st.error("Unable to load model files.")
    st.exception(e)
    st.stop()


# --------------------------------
# 3. Application Heading
# --------------------------------

st.title("⚙️ Industrial Machine Failure Prediction")

st.write(
    "Enter machine operating parameters to predict "
    "possible machine failure using a trained "
    "Random Forest classification model."
)

st.divider()


# --------------------------------
# 4. Machine Input Section
# --------------------------------

st.header("Machine Operating Details")

col1, col2, col3 = st.columns(3)


with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=295.0,
        max_value=305.0,
        value=300.0,
        step=0.1
    )

    st.caption("Allowed range: 295 – 305 K")


with col2:

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=305.0,
        max_value=314.0,
        value=310.0,
        step=0.1
    )

    st.caption("Allowed range: 305 – 314 K")

    rot_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=1168,
        max_value=2886,
        value=1500
    )

    st.caption("Allowed range: 1168 – 2886 rpm")


with col3:

    torque = st.number_input(
        "Torque (Nm)",
        min_value=3.0,
        max_value=77.0,
        value=40.0,
        step=0.1
    )

    st.caption("Allowed range: 3 – 77 Nm")

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=253,
        value=100
    )

    st.caption("Allowed range: 0 – 253 minutes")


st.divider()


# --------------------------------
# 5. Prediction Button
# --------------------------------

if st.button(
    "Predict Machine Failure",
    type="primary"
):

    # Input validation

    if process_temp <= air_temp:

        st.warning(
            "Process temperature must be greater "
            "than air temperature."
        )

    else:

        # --------------------------------
        # 6. Create Input DataFrame
        # --------------------------------

        input_df = pd.DataFrame([{
            'Type': machine_type,
            'Air temperature [K]': air_temp,
            'Process temperature [K]': process_temp,
            'Rotational speed [rpm]': rot_speed,
            'Torque [Nm]': torque,
            'Tool wear [min]': tool_wear
        }])


        # --------------------------------
        # 7. Feature Engineering
        # --------------------------------

        input_df['Power [W]'] = (
            input_df['Torque [Nm]'] *
            input_df['Rotational speed [rpm]'] *
            (2 * np.pi / 60)
        )

        input_df['Temp Difference [K]'] = (
            input_df['Process temperature [K]'] -
            input_df['Air temperature [K]']
        )

        input_df['Stress Index'] = (
            input_df['Tool wear [min]'] *
            input_df['Torque [Nm]']
        )


        # --------------------------------
        # 8. Encoding
        # --------------------------------

        input_df[['Type']] = encoder.transform(
            input_df[['Type']]
        )


        # Arrange features in training order

        input_df = input_df[feature_cols]


        # --------------------------------
        # 9. Machine Failure Prediction
        # --------------------------------

        prediction = model.predict(input_df)[0]


        # --------------------------------
        # 10. Display Prediction Result
        # --------------------------------

        st.divider()

        st.header("Prediction Result")

        if prediction == 1:

            st.markdown(
                """
                <h3 style="color:#DC6262;">
                    ⚠️ MACHINE FAILURE PREDICTED
                </h3>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <h3 style="color:#16A34A;">
                    ✓ NO MACHINE FAILURE PREDICTED
                </h3>
                """,
                unsafe_allow_html=True
            )


        # --------------------------------
        # 11. Processed Features
        # --------------------------------

        with st.expander("View Processed Machine Features"):

            display_df = input_df.copy()

            display_df['Type'] = machine_type

            st.dataframe(
                display_df,
                use_container_width=True
            )


# --------------------------------
# 12. Project Information
# --------------------------------

st.divider()

st.subheader("About the Project")

st.write(
    "This application uses a trained Random Forest "
    "classification model to predict machine failure "
    "based on operating conditions."
)

with st.expander("Project Details"):

    st.write("""
    **Dataset:** AI4I 2020 Predictive Maintenance Dataset

    **Problem Type:** Binary Classification

    **Algorithm:** Random Forest Classifier

    **Data Balancing:** SMOTENC

    **Hyperparameter Tuning:** GridSearchCV

    **Interface:** Streamlit
    """)


st.caption(
    "Industrial Machine Failure Prediction | "
    "Machine Learning Project"
)