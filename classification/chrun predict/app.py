from __future__ import annotations

import copy
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


st.set_page_config(
    page_title="Telco Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "ink": "#14243A",
    "muted": "#66758A",
    "blue": "#356AE6",
    "cyan": "#21A7A1",
    "red": "#D95763",
    "amber": "#E7A63A",
    "canvas": "#F5F7FB",
}
dark_template = copy.deepcopy(pio.templates["plotly_dark"])
dark_template.layout.font.family = "Arial"
dark_template.layout.font.size = 13
dark_template.layout.paper_bgcolor = "rgba(0,0,0,0)"
dark_template.layout.plot_bgcolor = "rgba(0,0,0,0)"
pio.templates["telco_dark"] = dark_template
px.defaults.template = "telco_dark"
px.defaults.color_discrete_sequence = [COLORS["blue"], COLORS["cyan"], COLORS["amber"], COLORS["red"]]
TARGET = "Churn Label"
EXCLUDED_FEATURES = {
    "Customer ID",
    "Country",
    "State",
    "Quarter",
    "Zip Code",
    "City",
    "Latitude",
    "Longitude",
    "Population",
    "Customer Status",
    "Churn Score",
    "Churn Category",
    "Churn Reason",
    "Satisfaction Score",
}

st.markdown(
    """
    <style>
    /* Main background */
    .stApp {
        background:
            radial-gradient(ellipse at 85% 0%, #173C50 0%, transparent 35%),
            linear-gradient(135deg, #080F1D 0%, #101B2D 55%, #0B1423 100%);
        color: #F1F5FC;
    }

    /* Header */
    [data-testid="stHeader"] {
        background: rgba(8,15,29,0.92);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #14243A, #0B1423);
        border-right: 1px solid #29445B;
    }

    [data-testid="stSidebar"] h2 {
        color: #72DED5;
    }

    /* Main container */
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #F4F8FF !important;
        font-weight: 750 !important;
        letter-spacing: -0.6px;
    }

    /* Paragraphs */
    p, label, .stCaption {
        color: #B2C0D2;
    }

    /* Hero section */
    .hero {
        background:
            radial-gradient(circle at 90% 20%, rgba(33,167,161,.30), transparent 30%),
            linear-gradient(120deg, #172A45, #193B54 65%, #12505A);
        border: 1px solid #315C70;
        border-radius: 22px;
        padding: 36px;
        margin-bottom: 24px;
        box-shadow: 0 15px 40px rgba(0,0,0,.25);
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 2.35rem;
        font-weight: 800;
        margin-bottom: 10px;
    }

    .hero p {
        color: #D2E7F2 !important;
        font-size: 1.02rem;
    }

    .eyebrow {
        color: #70DED4;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 12px;
        text-transform: uppercase;
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #1B2D46, #142238);
        border: 1px solid #304963;
        border-radius: 18px;
        padding: 22px 20px;
        box-shadow: 0 8px 25px rgba(0,0,0,.18);
        transition: all .25s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: #36BDB5;
        transform: translateY(-3px);
        box-shadow: 0 12px 30px rgba(33,167,161,.12);
    }

    [data-testid="stMetricLabel"] {
        color: #AFC1D5 !important;
        font-size: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #75DED5 !important;
        font-size: 28px;
        font-weight: 800;
    }

    /* Tabs */
    div[data-testid="stTabs"] {
        border-bottom: 1px solid #30445D;
    }

    div[data-testid="stTabs"] button {
        color: #AABBD0;
        font-weight: 650;
        padding: 12px 16px;
    }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #6FE0D5 !important;
        border-bottom-color: #36C5BA !important;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(110deg, #2467D8, #159F9B);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 700;
        transition: all .2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    .stFormSubmitButton > button:hover {
        border: 1px solid #70DED5;
        color: white;
        box-shadow: 0 5px 18px rgba(33,167,161,.25);
    }

    /* Input fields */
    .stSelectbox > div > div,
    .stMultiSelect > div > div,
    .stNumberInput input {
        background: #17263B;
        border: 1px solid #344C66;
        border-radius: 9px;
        color: white;
    }

    /* Slider */
    .stSlider [data-baseweb="slider"] div {
        border-color: #32BDB5;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid #304963;
        border-radius: 13px;
        overflow: hidden;
    }

    /* Forms */
    div[data-testid="stForm"] {
        background: linear-gradient(145deg, #17263B, #111D30);
        border: 1px solid #304963;
        border-radius: 17px;
        padding: 22px;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* Section descriptions */
    .section-note {
        color: #9EADC1;
        font-size: .93rem;
        margin-top: -8px;
        margin-bottom: 18px;
    }

    /* Dividers */
    hr {
        border-color: #2B4059;
    }

    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #356AE6, #21A7A1);
    }

    /* Download button */
    .stDownloadButton > button {
        width: 100%;
    }

    /* Footer */
    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_csv(uploaded: Any) -> pd.DataFrame:
    if uploaded is not None:
        return pd.read_csv(BytesIO(uploaded.getvalue()))

    candidates = (
        Path(__file__).resolve().parent / "telco.csv",
        Path(__file__).resolve().parent / "Telco-Customer-Churn.csv",
        Path(__file__).resolve().parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    )
    for path in candidates:
        if path.is_file():
            return pd.read_csv(path)
    raise FileNotFoundError(
        "No local Telco CSV found. Put telco.csv beside app.py or upload a CSV."
    )


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    if TARGET not in raw.columns:
        raise ValueError(f"The CSV must contain a '{TARGET}' column.")
    df = raw.copy()
    df[TARGET] = df[TARGET].astype("string").str.strip().str.title()
    df = df[df[TARGET].isin(["Yes", "No"])].copy()
    if df.empty or df[TARGET].nunique() != 2:
        raise ValueError("The CSV must contain both Yes and No churn labels.")
    if "Monthly Charge" in df.columns:
        df["Monthly Charge"] = pd.to_numeric(df["Monthly Charge"], errors="coerce")
    return df.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = EXCLUDED_FEATURES | {TARGET}
    return [
        column
        for column in df.columns
        if column not in excluded and df[column].notna().any()
    ]


def make_pipeline(
    numeric_features: list[str], categorical_features: list[str], estimator: Any
) -> Pipeline:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", prep), ("classifier", estimator)])


@st.cache_resource(show_spinner="Training and evaluating churn models…")
def train_models(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, list[str]]:
    features = feature_columns(df)
    if not features:
        raise ValueError("The CSV has no usable input columns after excluding target leakage.")
    x = df[features]
    y = df[TARGET]
    numeric = x.select_dtypes(include=np.number).columns.tolist()
    categorical = [column for column in features if column not in numeric]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    specifications = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1500, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=6, min_samples_leaf=8, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160,
            class_weight="balanced",
            max_depth=8,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=42,
        ),
    }
    models: dict[str, Any] = {}
    rows = []
    for name, estimator in specifications.items():
        model = make_pipeline(numeric, categorical, estimator)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        yes_index = list(model.classes_).index("Yes")
        probability = model.predict_proba(x_test)[:, yes_index]
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, prediction),
                "Precision": precision_score(y_test, prediction, pos_label="Yes", zero_division=0),
                "Recall": recall_score(y_test, prediction, pos_label="Yes", zero_division=0),
                "F1 score": f1_score(y_test, prediction, pos_label="Yes", zero_division=0),
                "ROC AUC": roc_auc_score((y_test == "Yes").astype(int), probability),
            }
        )
        models[name] = model
    return models, pd.DataFrame(rows), features


def percent(value: float) -> str:
    return f"{value:.1%}"


def churn_by_group(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        df.groupby(column, dropna=False, observed=True)[TARGET]
        .agg(churn_rate=lambda values: (values == "Yes").mean(), customers="size")
        .reset_index()
        .query("customers >= 10")
        .sort_values("churn_rate", ascending=False)
    )


def main() -> None:
    st.sidebar.markdown("## 📡 Churn Intelligence")
    st.sidebar.caption("TELCO CUSTOMER ANALYTICS")
    try:
        raw = load_csv(None)
        df = prepare_data(raw)
        models, scorecard, features = train_models(df)
    except (FileNotFoundError, pd.errors.ParserError, ValueError, KeyError) as error:
        st.error(str(error))
        st.info("Expected data: a CSV with customer rows and a **Churn Label** column (Yes/No).")
        st.stop()

    st.sidebar.divider()
    filters: dict[str, list[str]] = {}
    for column, label in (
        ("Contract", "Contract"),
        ("Internet Type", "Internet type"),
        ("Gender", "Gender"),
    ):
        if column in df:
            values = sorted(df[column].dropna().astype(str).unique().tolist())
            chosen = st.sidebar.multiselect(label, values, default=values, key=f"filter_{column}")
            filters[column] = chosen

    view = df.copy()
    for column, chosen in filters.items():
        if chosen:
            view = view[view[column].astype(str).isin(chosen)]
        else:
            view = view.iloc[0:0]
    if view.empty:
        st.warning("No customers match these filters. Select at least one value in the sidebar.")
        st.stop()

    churned = view[view[TARGET] == "Yes"]
    overall_rate = float((view[TARGET] == "Yes").mean())
    churned_monthly = (
        float(churned["Monthly Charge"].sum())
        if "Monthly Charge" in churned and not churned.empty
        else 0.0
    )
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Customer retention · classification insights</div>
          <h1>Know the risk. Keep the relationship.</h1>
          <p>Explore who is leaving, compare churn models, and test a customer profile.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Analysis uses {len(view):,} of {len(df):,} customers · "
        "Model evaluation uses a reproducible 80/20 stratified holdout."
    )

    overview, drivers, explorer, predictor, model_tab = st.tabs(
        ["Overview", "Churn drivers", "Customer explorer", "Risk simulator", "Model quality"]
    )

    with overview:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Customers in view", f"{len(view):,}")
        metric_cols[1].metric("Churn rate", percent(overall_rate))
        metric_cols[2].metric("Customers churned", f"{len(churned):,}")
        metric_cols[3].metric(
            "Monthly charges of churned customers",
            f"${churned_monthly:,.0f}",
            help="Sum of their recorded monthly charges—not a forecast or confirmed revenue loss.",
        )
        st.markdown("#### Retention snapshot")
        st.markdown(
            '<p class="section-note">Rates describe the selected customer population. '
            "They are associations, not proof that a feature causes churn.</p>",
            unsafe_allow_html=True,
        )
        left, right = st.columns([1.12, 0.88], gap="large")
        with left:
            if "Contract" in view:
                contract = churn_by_group(view, "Contract").sort_values("churn_rate")
                chart = px.bar(
                    contract,
                    x="Contract",
                    y="churn_rate",
                    color="churn_rate",
                    color_continuous_scale=["#8BCFC7", COLORS["blue"], COLORS["red"]],
                    text=contract["churn_rate"].map(percent),
                    hover_data={"customers": True, "churn_rate": ":.1%"},
                    labels={"churn_rate": "Churn rate", "Contract": "Contract type"},
                    title="Churn rate by contract",
                )
                chart.update_traces(textposition="outside", cliponaxis=False)
                chart.update_yaxes(tickformat=".0%", range=[0, min(1, contract["churn_rate"].max() * 1.28 + .03)])
                chart.update_layout(coloraxis_showscale=False)
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("Add a Contract column to see churn by contract.")
        with right:
            if "Tenure in Months" in view:
                tenure = view[["Tenure in Months", TARGET]].copy()
                tenure["Tenure band"] = pd.cut(
                    tenure["Tenure in Months"],
                    bins=[-1, 6, 12, 24, 48, 72, np.inf],
                    labels=["0–6 mo", "7–12 mo", "13–24 mo", "25–48 mo", "49–72 mo", "73+ mo"],
                )
                cohort = churn_by_group(tenure, "Tenure band").sort_values("Tenure band")
                chart = px.bar(
                    cohort,
                    x="Tenure band",
                    y="churn_rate",
                    color="churn_rate",
                    color_continuous_scale=["#8BCFC7", COLORS["blue"], COLORS["red"]],
                    hover_data={"customers": True, "churn_rate": ":.1%"},
                    labels={"churn_rate": "Churn rate", "Tenure band": "Customer tenure"},
                    title="Churn rate by tenure",
                )
                chart.update_yaxes(tickformat=".0%")
                chart.update_layout(coloraxis_showscale=False)
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("Add Tenure in Months to see retention by customer tenure.")

        if "Monthly Charge" in view:
            hist = px.histogram(
                view,
                x="Monthly Charge",
                color=TARGET,
                barmode="overlay",
                opacity=0.72,
                color_discrete_map={"No": COLORS["blue"], "Yes": COLORS["red"]},
                labels={"Monthly Charge": "Monthly charge ($)", "count": "Customers"},
                title="Monthly charge distribution · churned vs retained",
            )
            hist.update_layout(legend_title_text="", bargap=0.06)
            st.plotly_chart(hist, use_container_width=True)

    with drivers:
        st.subheader("Where churn is concentrated")
        st.markdown(
            '<p class="section-note">Groups with fewer than 10 customers are hidden to avoid over-reading tiny samples.</p>',
            unsafe_allow_html=True,
        )
        group_options = [
            column
            for column in (
                "Contract",
                "Internet Type",
                "Payment Method",
                "Offer",
                "Online Security",
                "Premium Tech Support",
                "Paperless Billing",
                "Senior Citizen",
                "Married",
                "Dependents",
            )
            if column in view and view[column].nunique(dropna=False) > 1
        ]
        if group_options:
            selected_group = st.selectbox("Compare churn rate by", group_options)
            grouped = churn_by_group(view, selected_group).sort_values("churn_rate")
            grouped["Group"] = grouped[selected_group].fillna("Not recorded").astype(str)
            chart = px.bar(
                grouped,
                x="churn_rate",
                y="Group",
                orientation="h",
                color="churn_rate",
                color_continuous_scale=["#8BCFC7", COLORS["blue"], COLORS["red"]],
                text=grouped["churn_rate"].map(percent),
                hover_data={"customers": True, "churn_rate": ":.1%"},
                labels={"churn_rate": "Churn rate", "Group": selected_group},
            )
            chart.update_traces(textposition="outside", cliponaxis=False)
            chart.update_xaxes(tickformat=".0%", range=[0, min(1, grouped["churn_rate"].max() * 1.2 + .03)])
            chart.update_layout(coloraxis_showscale=False, height=max(360, 58 * len(grouped)))
            st.plotly_chart(chart, use_container_width=True)
            st.dataframe(
                grouped[["Group", "customers", "churn_rate"]]
                .rename(columns={"customers": "Customers", "churn_rate": "Churn rate"})
                .assign(**{"Churn rate": lambda table: table["Churn rate"].map(percent)}),
                hide_index=True,
                use_container_width=True,
            )

        if "Tenure in Months" in view and "Monthly Charge" in view:
            st.markdown("#### Tenure and monthly charges")
            st.caption("Each point is a customer; sample is capped for readability. This is descriptive, not causal.")
            sample = view.sample(n=min(1200, len(view)), random_state=42)
            scatter = px.scatter(
                sample,
                x="Tenure in Months",
                y="Monthly Charge",
                color=TARGET,
                color_discrete_map={"No": COLORS["blue"], "Yes": COLORS["red"]},
                opacity=0.55,
                labels={"Tenure in Months": "Tenure (months)", "Monthly Charge": "Monthly charge ($)"},
            )
            scatter.update_layout(legend_title_text="")
            st.plotly_chart(scatter, use_container_width=True)

    with explorer:
        st.subheader("Explore customer segments")
        columns = [
            column
            for column in (
                "Contract",
                "Internet Type",
                "Payment Method",
                "Offer",
                "Tenure in Months",
                "Monthly Charge",
                "Age",
                "Gender",
            )
            if column in view
        ]
        if columns:
            table = view.groupby(columns, dropna=False, observed=True)[TARGET].agg(
                Customers="size", Churned=lambda values: (values == "Yes").sum()
            ).reset_index()
            table["Churn rate"] = table["Churned"] / table["Customers"]
            max_segment_size = min(100, int(table["Customers"].max()))
            if max_segment_size > 1:
                minimum = st.slider(
                    "Minimum customers in a segment",
                    min_value=1,
                    max_value=max_segment_size,
                    value=min(10, max_segment_size),
                )
            else:
                minimum = 1
                st.caption("Each available segment contains one customer.")
            table = table[table["Customers"] >= minimum].sort_values(
                ["Churn rate", "Customers"], ascending=[False, False]
            )
            st.dataframe(
                table.style.format({"Churn rate": "{:.1%}"}),
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Download segment summary",
                data=table.to_csv(index=False).encode("utf-8"),
                file_name="telco_churn_segments.csv",
                mime="text/csv",
            )
        else:
            st.info("The CSV does not contain any supported segment columns.")

    with predictor:
        st.subheader("Test a customer profile")
        st.markdown(
            '<p class="section-note">Start from a real feature profile and adjust selected details. '
            "The customer outcome is not used as an input.</p>",
            unsafe_allow_html=True,
        )
        baseline_index = st.number_input(
            "Baseline profile row (0-based)",
            min_value=0,
            max_value=len(df) - 1,
            value=0,
            step=1,
            help="Selects a profile from the loaded CSV without displaying its actual churn outcome.",
        )
        baseline = df.loc[int(baseline_index), features].copy()
        with st.form("risk_simulator"):
            edits: dict[str, Any] = {}
            controls = st.columns(3)
            edit_columns = [
                column
                for column in (
                    "Contract",
                    "Internet Type",
                    "Payment Method",
                    "Offer",
                    "Online Security",
                    "Premium Tech Support",
                    "Tenure in Months",
                    "Monthly Charge",
                )
                if column in features
            ]
            for index, column in enumerate(edit_columns):
                with controls[index % 3]:
                    if column in ("Tenure in Months", "Monthly Charge"):
                        current = pd.to_numeric(baseline[column], errors="coerce")
                        current = 0.0 if pd.isna(current) else float(current)
                        max_value = max(120.0, current * 2.0, 1.0)
                        if column == "Tenure in Months":
                            edits[column] = st.number_input(
                                column, min_value=0, max_value=int(max_value),
                                value=min(int(current), int(max_value)), step=1,
                            )
                        else:
                            edits[column] = st.number_input(
                                f"{column} ($)", min_value=0.0, max_value=max_value,
                                value=min(current, max_value), step=1.0,
                            )
                    else:
                        choices = sorted(df[column].dropna().astype(str).unique().tolist())
                        current = str(baseline[column])
                        default_index = choices.index(current) if current in choices else 0
                        edits[column] = st.selectbox(
                            column, choices, index=default_index, key=f"sim_{column}"
                        )
            threshold = st.slider("Flag as high risk at", 0.10, 0.90, 0.50, 0.05)
            submitted = st.form_submit_button("Estimate churn risk", type="primary")
        if submitted:
            profile = baseline.to_frame().T
            for column, value in edits.items():
                profile.loc[:, column] = value
            model = models["Random Forest"]
            yes_index = list(model.classes_).index("Yes")
            probability = float(model.predict_proba(profile[features])[0, yes_index])
            if probability >= threshold:
                st.error(f"Elevated model-estimated risk · {probability:.0%}")
                st.write("The estimated churn probability is above your selected alert threshold.")
            else:
                st.success(f"Lower model-estimated risk · {probability:.0%}")
                st.write("The estimated churn probability is below your selected alert threshold.")
            st.progress(probability, text=f"Estimated churn probability: {probability:.1%}")
            st.caption(
                "This is a model estimate for prioritization—not a guarantee, causal explanation, "
                "or substitute for a customer conversation."
            )

    with model_tab:
        st.subheader("Model quality on unseen holdout customers")
        st.markdown(
            '<p class="section-note">All models share the same stratified 20% test split and preprocessing. '
            "Recall measures how many churners the model catches; ROC AUC measures ranking quality.</p>",
            unsafe_allow_html=True,
        )
        best_row = scorecard.sort_values("ROC AUC", ascending=False).iloc[0]
        st.metric(
            f"Highest holdout ROC AUC · {best_row['Model']}",
            percent(float(best_row["ROC AUC"])),
        )
        st.dataframe(
            scorecard.style.format(
                {column: "{:.1%}" for column in ("Accuracy", "Precision", "Recall", "F1 score", "ROC AUC")}
            ),
            hide_index=True,
            use_container_width=True,
        )
        metric_name = st.selectbox(
            "Compare models by", ["ROC AUC", "Recall", "Precision", "F1 score", "Accuracy"]
        )
        comparison = px.bar(
            scorecard.sort_values(metric_name, ascending=False),
            x="Model",
            y=metric_name,
            color="Model",
            color_discrete_sequence=[COLORS["blue"], COLORS["cyan"], COLORS["amber"]],
            text=scorecard.sort_values(metric_name, ascending=False)[metric_name].map(percent),
        )
        comparison.update_traces(textposition="outside")
        comparison.update_yaxes(tickformat=".0%", range=[0, 1.12])
        comparison.update_layout(showlegend=False, yaxis_title=metric_name)
        st.plotly_chart(comparison, use_container_width=True)

        selected_model_name = st.selectbox("Inspect confusion matrix", list(models))
        matrix_model = models[selected_model_name]
        _, x_test_index = train_test_split(
            np.arange(len(df)),
            test_size=0.2,
            random_state=42,
            stratify=df[TARGET],
        )
        matrix_x = df.iloc[x_test_index][features]
        matrix_y = df.iloc[x_test_index][TARGET]
        matrix_pred = matrix_model.predict(matrix_x)
        matrix = confusion_matrix(matrix_y, matrix_pred, labels=["No", "Yes"])
        heatmap = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted stayed", "Predicted churned"],
                y=["Actual stayed", "Actual churned"],
                colorscale=[[0, "#E7EFFB"], [1, COLORS["blue"]]],
                text=matrix,
                texttemplate="%{text}",
                showscale=False,
            )
        )
        heatmap.update_layout(
            title=f"{selected_model_name} · holdout confusion matrix",
            xaxis_title="Model prediction",
            yaxis_title="Actual outcome",
            height=360,
        )
        st.plotly_chart(heatmap, use_container_width=True)
        st.caption(
            "Features that reflect the outcome itself (such as Churn Score, Churn Reason, "
            "and Customer Status) are excluded to reduce target leakage. "
            "Evaluation metrics can vary if you change the source data."
        )

    st.divider()
    st.caption(
        "Data source: the loaded Telco CSV · This dashboard describes the supplied data; "
        "model patterns should be validated before operational decisions."
    )


if __name__ == "__main__":
    main()
