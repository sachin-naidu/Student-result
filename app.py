from pathlib import Path
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NUMERIC_COLUMNS = [
    "Study_Hours_Per_Day",
    "Attendance_Percent",
    "Previous_Exam_Score",
    "Assignments_Completed_Out_Of_10",
    "Sleep_Hours_Per_Day",
]
CATEGORICAL_COLUMNS = ["Extracurricular_Activity", "Internet_Access"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
TARGET_COLUMN = "Result"
DEFAULT_DATASET = Path(__file__).parent / "decision_tree_students_1000_rows.xlsx"


def prepare_data(frame: pd.DataFrame) -> pd.DataFrame:
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    data = frame.copy().drop_duplicates().dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    if data.empty:
        raise ValueError("The dataset has no rows with a Result value.")

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].notna().sum() == 0:
            raise ValueError(f"'{column}' has no usable numeric values.")

    for column in CATEGORICAL_COLUMNS:
        data[column] = data[column].astype(object).where(data[column].notna(), np.nan)
        if data[column].notna().sum() == 0:
            raise ValueError(f"'{column}' has no usable values.")

    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str)
    if data[TARGET_COLUMN].nunique() < 2:
        raise ValueError("The Result column must contain at least two different classes.")
    if data[TARGET_COLUMN].value_counts().min() < 2 or len(data) < 10:
        raise ValueError("Provide at least 10 usable rows and at least two rows per Result class.")

    return data


def train_student_model(
    frame: pd.DataFrame, max_depth: int
) -> tuple[Pipeline, float, pd.DataFrame, pd.DataFrame]:
    data = prepare_data(frame)
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    row_indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(
        row_indices,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    numeric_pipeline = SimpleImputer(strategy="median")
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", DecisionTreeClassifier(max_depth=max_depth, random_state=42)),
        ]
    )
    model.fit(features.iloc[train_indices], target.iloc[train_indices])

    actual = target.iloc[test_indices]
    predicted = model.predict(features.iloc[test_indices])
    predictions = pd.DataFrame(
        {
            "Actual_Result": actual.to_numpy(),
            "Predicted_Result": predicted,
        }
    )
    if "Student_ID" in data.columns:
        predictions.insert(0, "Student_ID", data["Student_ID"].iloc[test_indices].to_numpy())

    report = pd.DataFrame(
        classification_report(actual, predicted, output_dict=True, zero_division=0)
    ).transpose()
    return model, accuracy_score(actual, predicted), predictions, report


def read_dataset(uploaded_file: object) -> pd.DataFrame:
    filename = getattr(uploaded_file, "name", "")
    try:
        if filename.lower().endswith(".xlsx"):
            return pd.read_excel(uploaded_file)
        return pd.read_csv(uploaded_file)
    except (ImportError, OSError, ValueError, zipfile.BadZipFile, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read the uploaded file: {exc}") from exc


def main() -> None:
    st.set_page_config(page_title="Student Results Dashboard", page_icon="🎓", layout="wide")
    st.title("Student Results Dashboard")
    st.write("Explore a decision-tree model and predict a student's result.")
    st.caption(
        "Upload only data you are authorized to use. Avoid sharing personally identifying "
        "or confidential student information."
    )

    uploaded_file = st.file_uploader("Upload a student dataset", type=["xlsx", "csv"])
    if uploaded_file is not None:
        try:
            raw_data = read_dataset(uploaded_file)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    elif DEFAULT_DATASET.exists():
        try:
            raw_data = pd.read_excel(DEFAULT_DATASET)
        except (ImportError, OSError, ValueError, zipfile.BadZipFile) as exc:
            st.error(f"Could not read the local workbook: {exc}")
            st.stop()
    else:
        st.info("Upload the Excel or CSV dataset to get started.")
        st.stop()

    try:
        data = prepare_data(raw_data)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    max_depth = st.sidebar.slider("Decision tree maximum depth", min_value=2, max_value=12, value=4)
    try:
        model, test_accuracy, predictions, report = train_student_model(data, max_depth)
    except ValueError as exc:
        st.error(f"Unable to train the model: {exc}")
        st.stop()

    st.subheader("Dataset overview")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Usable student records", f"{len(data):,}")
    metric_columns[1].metric("Result classes", data[TARGET_COLUMN].nunique())
    metric_columns[2].metric("Test accuracy", f"{test_accuracy:.1%}")

    with st.expander("Preview dataset"):
        st.dataframe(data.head(20), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Held-out test report")
        st.dataframe(report.round(3), width="stretch")
        st.download_button(
            "Download test predictions",
            predictions.to_csv(index=False).encode("utf-8"),
            file_name="student_test_predictions.csv",
            mime="text/csv",
        )

    with right:
        st.subheader("Confusion matrix")
        classes = model.classes_
        matrix = confusion_matrix(
            predictions["Actual_Result"],
            predictions["Predicted_Result"],
            labels=classes,
        )
        st.dataframe(
            pd.DataFrame(matrix, index=classes, columns=classes),
            width="stretch",
        )

    st.subheader("Predict a student result")
    with st.form("student_prediction"):
        inputs: dict[str, object] = {}
        numeric_inputs = st.columns(len(NUMERIC_COLUMNS))
        for column, container in zip(NUMERIC_COLUMNS, numeric_inputs):
            median = float(data[column].median())
            inputs[column] = container.number_input(
                column.replace("_", " "),
                value=median,
                step=1.0,
            )

        categorical_inputs = st.columns(len(CATEGORICAL_COLUMNS))
        for column, container in zip(CATEGORICAL_COLUMNS, categorical_inputs):
            options = sorted(data[column].dropna().astype(str).unique().tolist())
            inputs[column] = container.selectbox(column.replace("_", " "), options)

        submitted = st.form_submit_button("Predict result")

    if submitted:
        prediction_input = pd.DataFrame([inputs], columns=FEATURE_COLUMNS)
        predicted_result = model.predict(prediction_input)[0]
        st.success(f"Predicted result: **{predicted_result}**")
        probabilities = model.predict_proba(prediction_input)[0]
        st.write(
            {
                str(class_name): f"{probability:.1%}"
                for class_name, probability in zip(model.classes_, probabilities)
            }
        )

    with st.expander("Decision tree"):
        preprocessing = model.named_steps["preprocessing"]
        feature_names = preprocessing.get_feature_names_out()
        figure, axis = plt.subplots(figsize=(18, 8))
        plot_tree(
            model.named_steps["classifier"],
            feature_names=feature_names,
            class_names=[str(value) for value in model.classes_],
            filled=True,
            rounded=True,
            ax=axis,
        )
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)


if __name__ == "__main__":
    main()
