"""Streamlit app for Titanic survival EDA and prediction."""

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "training" / "train.csv"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "titanic.joblib"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_artifact() -> dict:
    return joblib.load(MODEL_PATH)


def explain(why: str, what: str, so_what: str) -> None:
    st.info(
        f"**WHY this chart?** {why}\n\n"
        f"**WHAT it shows:** {what}\n\n"
        f"**SO WHAT?** {so_what}"
    )


def main() -> None:
    st.set_page_config(page_title="Titanic Survival Predictor", layout="wide")
    st.title("Titanic Survival Explorer & Predictor")
    st.caption(
        "Exploratory data analysis and Random Forest survival prediction "
        "on the Kaggle Titanic dataset (891 passengers)."
    )

    df = load_data()
    artifact = load_model_artifact()

    # 1. Data + EDA
    st.header("1. Data & Exploratory Analysis")

    total_passengers = len(df)
    survival_rate = df["Survived"].mean()
    total_missing = int(df.isna().sum().sum())
    age_missing = int(df["Age"].isna().sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Passengers", f"{total_passengers:,}")
    col2.metric("Survival Rate", f"{survival_rate:.1%}")
    col3.metric("Missing Values (Total)", f"{total_missing:,}", delta=f"{age_missing} missing Age", delta_color="off")

    with st.expander("Preview Raw Dataset (`train.csv`)", expanded=False):
        st.dataframe(df, width="stretch")

    tab_bar, tab_hist, tab_box, tab_heat, tab_scatter = st.tabs(
        ["Class Balance", "Age Distribution", "Fare Outliers", "Correlations", "Age vs Fare"]
    )

    with tab_bar:
        counts = (
            df["Survived"]
            .map({0: "Did not survive (0)", 1: "Survived (1)"})
            .value_counts()
            .reset_index()
        )
        counts.columns = ["Outcome", "Count"]
        fig_bar = px.bar(
            counts,
            x="Outcome",
            y="Count",
            text="Count",
            color="Outcome",
            title="Target Class Balance: Survived vs. Did Not Survive",
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, width="stretch")

        share = df["Survived"].value_counts(normalize=True)
        explain(
            why="The target (`Survived`) is binary: checking class balance prevents misleading accuracy scores.",
            what=f"Did not survive makes up {share[0]:.1%} of passengers, while Survived is {share[1]:.1%}.",
            so_what="We use a stratified train/test split (`stratify=y`) and inspect the confusion matrix, not accuracy alone.",
        )

    with tab_hist:
        fig_hist = px.histogram(
            df.dropna(subset=["Age"]),
            x="Age",
            color="Survived",
            barmode="overlay",
            nbins=30,
            labels={"Age": "Age (years)", "Survived": "Survived"},
            title="Age Distribution by Survival",
        )
        st.plotly_chart(fig_hist, width="stretch")

        median_age = df["Age"].median()
        explain(
            why="Age is a key demographic feature with 177 missing values; its shape guides imputation.",
            what=f"Passenger ages are right-skewed around a median of {median_age:.1f} years, with higher survival among young children.",
            so_what="Imputing missing Age with the training-split median preserves the central tendency without leaking test statistics.",
        )

    with tab_box:
        fig_box = px.box(
            df,
            x="Pclass",
            y="Fare",
            color="Survived",
            labels={"Pclass": "Passenger Class", "Fare": "Fare (£)"},
            title="Fare Distribution & Outliers by Passenger Class",
        )
        st.plotly_chart(fig_box, width="stretch")

        max_fare = df["Fare"].max()
        p1_median = df.loc[df["Pclass"] == 1, "Fare"].median()
        p3_median = df.loc[df["Pclass"] == 3, "Fare"].median()
        explain(
            why="Fare spans a wide range; box plots expose extreme ticket prices and class separation.",
            what=f"1st-class median fare (£{p1_median:.2f}) is much higher than 3rd-class (£{p3_median:.2f}), with extreme outliers up to £{max_fare:.2f}.",
            so_what="Tree-based models (`RandomForestClassifier`) handle skewed features and outliers naturally without feature scaling.",
        )

    with tab_heat:
        num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
        corr = df[num_cols].corr(numeric_only=True).round(2)
        fig_heat = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap (Numeric Features)",
        )
        st.plotly_chart(fig_heat, width="stretch")

        pclass_corr = corr.loc["Survived", "Pclass"]
        fare_corr = corr.loc["Survived", "Fare"]
        explain(
            why="A correlation heatmap reveals linear relationships and potential collinearity across numeric features.",
            what=f"`Pclass` ({pclass_corr:+.2f}) and `Fare` ({fare_corr:+.2f}) have the strongest numeric correlations with `Survived`.",
            so_what="Socioeconomic proxy features (`Pclass`, `Fare`) carry strong signal alongside categorical `Sex`.",
        )

    with tab_scatter:
        fig_scatter = px.scatter(
            df.dropna(subset=["Age"]),
            x="Age",
            y="Fare",
            color=df.dropna(subset=["Age"])["Survived"].map({0: "Did not survive", 1: "Survived"}),
            symbol="Sex",
            opacity=0.75,
            labels={"Age": "Age (years)", "Fare": "Fare (£)", "color": "Outcome"},
            title="Age vs. Fare Colored by Survival",
        )
        st.plotly_chart(fig_scatter, width="stretch")

        explain(
            why="Scatter plots test whether survival follows a simple linear boundary or interacts across features.",
            what="Survivors cluster at higher fares and among female passengers across ages rather than along a single straight line.",
            so_what="A non-linear ensemble (`RandomForestClassifier`) captures these feature interactions better than a linear cutoff.",
        )

    # 2. Predict
    st.header("2. Predict Passenger Survival")
    st.caption(
        f"Loaded pre-trained `RandomForestClassifier` "
        f"(test accuracy: {artifact['accuracy']:.1%})."
    )

    embarked_labels = {
        "S — Southampton": "S",
        "C — Cherbourg": "C",
        "Q — Queenstown": "Q",
    }

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pclass = st.selectbox("Passenger Class (`Pclass`)", options=[1, 2, 3], index=2)
            sex = st.selectbox("Sex", options=["female", "male"], index=0)
        with c2:
            age = st.number_input(
                "Age (years)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=1.0,
                placeholder="e.g. 28",
            )
            fare = st.number_input(
                "Ticket Fare (£)",
                min_value=0.0,
                max_value=600.0,
                value=None,
                step=1.0,
                placeholder="e.g. 32.20",
            )
        with c3:
            sibsp = st.number_input(
                "Siblings / Spouses Aboard (`SibSp`, count)",
                min_value=0,
                max_value=8,
                value=0,
                step=1,
            )
            parch = st.number_input(
                "Parents / Children Aboard (`Parch`, count)",
                min_value=0,
                max_value=6,
                value=0,
                step=1,
            )

        embarked_choice = st.selectbox(
            "Port of Embarkation (`Embarked`)",
            options=list(embarked_labels.keys()),
            index=0,
        )

        submitted = st.form_submit_button("Predict Survival")

    if submitted:
        if age is None or fare is None:
            st.error("Please enter both Age (years) and Ticket Fare (£) before predicting.")
        else:
            raw_input = pd.DataFrame(
                [
                    {
                        "Pclass": pclass,
                        "Sex": sex,
                        "Age": float(age),
                        "SibSp": int(sibsp),
                        "Parch": int(parch),
                        "Fare": float(fare),
                        "Embarked": embarked_labels[embarked_choice],
                    }
                ]
            )
            encoded = pd.get_dummies(raw_input, columns=["Sex", "Embarked"], drop_first=True)
            encoded = encoded.reindex(columns=artifact["feature_columns"], fill_value=0)

            model = artifact["model"]
            pred = int(model.predict(encoded)[0])
            surv_prob = float(model.predict_proba(encoded)[0][1])

            if pred == 1:
                st.success(
                    f"Survived — Estimated survival probability: **{surv_prob:.1%}**. "
                    f"The model predicts this passenger profile has a higher likelihood of surviving."
                )
            else:
                st.success(
                    f"Did not survive — Estimated survival probability: **{surv_prob:.1%}**. "
                    f"The model predicts this passenger profile has a lower likelihood of surviving."
                )


if __name__ == "__main__":
    main()
