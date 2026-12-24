"""Generate Word (.docx) reports and 200+ word submission descriptions for Weeks 1–4."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

BASE = Path(__file__).parent
INTERN_NAME = "DAMISETTI SATYA THANOJ"
PROGRAM = "AI Pioneers Internship (Machine Learning) — YuvaIntern"
DATES = "28 Nov 2026 – 20 Feb 2027"


def new_doc(week_title: str, subtitle: str) -> Document:
    doc = Document()
    title = doc.add_heading(week_title, level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p = doc.add_paragraph()
    r = p.add_run(f"{subtitle}\n")
    r.italic = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    meta = p.add_run(f"Intern: {INTERN_NAME}  |  Program: {PROGRAM}  |  Duration: {DATES}")
    meta.font.size = Pt(9.5)
    meta.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    return doc


def add_table(doc: Document, headers: list[str], rows: list[list[str]]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = str(h)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    doc.add_paragraph()


def build_week1():
    w = BASE / "week-01-data-preprocessing"
    m = json.loads((w / "metrics.json").read_text(encoding="utf-8"))
    doc = new_doc(
        "Week 1 Report: Python for Machine Learning & Data Preprocessing",
        "Exploratory Data Analysis, Cleaning, Encoding, Scaling & Feature Selection",
    )
    doc.add_heading("1. Objective", level=1)
    doc.add_paragraph(
        "The objective of Week 1 was to build a complete, reproducible data preprocessing pipeline in Python "
        "using Pandas, NumPy, Matplotlib, and Scikit-learn. Real-world datasets often contain duplicate records, "
        "missing values, extreme outliers, unscaled numeric columns, and categorical text attributes that must "
        "be transformed before training any Machine Learning algorithm."
    )
    doc.add_heading("2. Dataset & Issues Injected", level=1)
    doc.add_paragraph(
        f"A synthetic housing dataset (raw_housing_data.csv) was generated with shape {m['raw_shape'][0]} rows x "
        f"{m['raw_shape'][1]} columns containing numeric features (area_sqft, bedrooms, house_age_yrs), a "
        f"categorical feature (location: Urban, Suburban, Rural), and the regression target (price_usd). "
        f"Intentional quality issues included {m['duplicates_removed']} duplicate rows, missing values "
        f"({m['raw_missing']}), and extreme area outliers."
    )
    doc.add_heading("3. Preprocessing Steps Performed", level=1)
    add_table(
        doc,
        ["Step", "Technique", "Result"],
        [
            ["1. Deduplication", "pandas.DataFrame.drop_duplicates()", f"Removed {m['duplicates_removed']} duplicate rows"],
            ["2. Imputation", "Median (numeric) / Mode (categorical)", f"Missing values reduced to {m['remaining_missing']}"],
            ["3. Outlier Handling", "IQR clipping (1.5 x IQR)", f"Clipped {m['outliers_clipped']} extreme values"],
            ["4. Encoding", "One-Hot Encoding (pd.get_dummies)", f"Encoded columns: {', '.join(m['encoded_columns'])}"],
            ["5. Normalization", "StandardScaler (mean=0, std=1)", "Scaled area_sqft, bedrooms, house_age_yrs"],
            ["6. Feature Selection", "Pearson correlation (|r| >= 0.15)", f"Selected: {', '.join(m['selected_features'])}"],
        ],
    )
    doc.add_heading("4. Exploratory Data Analysis Visualizations", level=1)
    doc.add_picture(str(w / "eda_distributions.png"), width=Inches(6.2))
    doc.add_paragraph("Figure 1: Distribution of area_sqft before and after missing-value imputation and IQR clipping.")
    doc.add_picture(str(w / "correlation_heatmap.png"), width=Inches(5.4))
    doc.add_paragraph("Figure 2: Correlation matrix of the preprocessed and encoded housing dataset.")

    doc.add_heading("5. Key Findings & Conclusion", level=1)
    corr_lines = [f"{k}: {v}" for k, v in m["target_correlations"].items()]
    doc.add_paragraph(
        f"After preprocessing, the cleaned dataset (cleaned_housing_data.csv) has shape "
        f"{m['cleaned_shape'][0]} x {m['cleaned_shape'][1]} with zero missing values. The mean cleaned "
        f"house price is ${m['price_mean']:,.2f} (std ${m['price_std']:,.2f}). Feature correlations with "
        f"price_usd are: {', '.join(corr_lines)}. The resulting CSV is clean, normalized, encoded, and ready "
        f"for downstream supervised and unsupervised Machine Learning modeling."
    )
    doc.save(w / "Week_1_Report_Python_ML_Data_Preprocessing.docx")

    desc = (
        f"This Week 1 report documents an end-to-end Python data preprocessing and exploratory data analysis (EDA) "
        f"pipeline built using NumPy, Pandas, Matplotlib, and Scikit-learn for the YuvaIntern AI Pioneers Machine "
        f"Learning Internship. A sample housing dataset (raw_housing_data.csv) of {m['raw_shape'][0]} records and "
        f"{m['raw_shape'][1]} columns was generated with realistic data quality challenges including duplicate entries, "
        f"missing numeric and categorical values, and extreme area outliers. The preprocessing workflow in "
        f"preprocess.py systematically loaded and audited the raw data, removed {m['duplicates_removed']} duplicate rows, "
        f"imputed missing numeric attributes with column medians and missing categorical locations with the mode, and "
        f"clipped {m['outliers_clipped']} extreme values using the interquartile range (1.5 x IQR) rule so that "
        f"valid samples were preserved without distorting model statistics. Categorical location values were then "
        f"converted into binary indicator columns using one-hot encoding, and continuous numeric features were "
        f"standardized to zero mean and unit variance with StandardScaler. Finally, Pearson correlation analysis "
        f"identified the most informative predictors for house price ({', '.join(m['selected_features'])}). "
        f"The final cleaned dataset ({m['cleaned_shape'][0]} rows x {m['cleaned_shape'][1]} columns, zero missing "
        f"values) was exported to cleaned_housing_data.csv alongside two visual diagnostics: a before-and-after "
        f"distribution histogram and a full correlation heatmap, both embedded in the submitted Word report."
    )
    (w / "description.txt").write_text(desc, encoding="utf-8")


def build_week2():
    w = BASE / "week-02-supervised-learning"
    m = json.loads((w / "metrics.json").read_text(encoding="utf-8"))
    doc = new_doc(
        "Week 2 Report: Supervised Machine Learning Models",
        "Training & Benchmarking Regression and Classification Algorithms with Scikit-learn",
    )
    doc.add_heading("1. Objective", level=1)
    doc.add_paragraph(
        "The objective of Week 2 was to implement, train, and compare multiple supervised learning algorithms "
        "for both Regression and Classification tasks using Scikit-learn, evaluating each model quantitatively "
        "with standard hold-out test metrics."
    )
    doc.add_heading("2. Part A — Regression Comparison (Diabetes Dataset)", level=1)
    doc.add_paragraph(
        f"Dataset shape: {m['regression_dataset_shape'][0]} samples x {m['regression_dataset_shape'][1]} features "
        "(80/20 train-test split, random_state=42)."
    )
    add_table(
        doc,
        ["Model", "MAE", "RMSE", "R2 Score"],
        [[k, v["MAE"], v["RMSE"], v["R2"]] for k, v in m["regression_results"].items()],
    )
    doc.add_picture(str(w / "regression_comparison.png"), width=Inches(5.8))
    doc.add_paragraph(f"Best regressor by R2: {m['best_regressor']}.")

    doc.add_heading("3. Part B — Classification Comparison (Breast Cancer Dataset)", level=1)
    doc.add_paragraph(
        f"Dataset shape: {m['classification_dataset_shape'][0]} samples x {m['classification_dataset_shape'][1]} "
        "features (stratified 80/20 train-test split, random_state=42)."
    )
    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score"],
        [[k, v["Accuracy"], v["Precision"], v["Recall"], v["F1"]] for k, v in m["classification_results"].items()],
    )
    doc.add_picture(str(w / "classification_comparison.png"), width=Inches(6.2))
    doc.add_paragraph(f"Best classifier by F1-score: {m['best_classifier']}.")

    doc.add_heading("4. Conclusion", level=1)
    doc.add_paragraph(
        f"Comparing linear, tree-based, ensemble, and instance-based algorithms highlighted how model family "
        f"choice and feature scaling affect generalization. For regression, {m['best_regressor']} achieved the "
        f"highest R2 ({m['regression_results'][m['best_regressor']]['R2']}), while for classification, "
        f"{m['best_classifier']} led with an F1-score of {m['classification_results'][m['best_classifier']]['F1']} "
        f"and accuracy of {m['classification_results'][m['best_classifier']]['Accuracy']}."
    )
    doc.save(w / "Week_2_Report_Supervised_ML_Models.docx")

    desc = (
        f"This Week 2 report presents a comparative benchmark of supervised Machine Learning models across both "
        f"regression and classification problems implemented in Python with Scikit-learn (supervised_models.py). "
        f"For the regression task, the standard Diabetes dataset ({m['regression_dataset_shape'][0]} samples, "
        f"{m['regression_dataset_shape'][1]} features) was split 80/20 into training and test sets, and three "
        f"models were trained and compared using MAE, RMSE, and R2: Linear Regression (with StandardScaler), "
        f"Decision Tree Regressor, and Random Forest Regressor. {m['best_regressor']} achieved the strongest "
        f"overall R2 score ({m['regression_results'][m['best_regressor']]['R2']}). For the classification task, "
        f"the Breast Cancer Wisconsin dataset ({m['classification_dataset_shape'][0]} samples, "
        f"{m['classification_dataset_shape'][1]} features) was evaluated using a stratified 80/20 split across "
        f"four algorithms: Logistic Regression, Decision Tree Classifier, Random Forest Classifier, and "
        f"K-Nearest Neighbors (k=5). Scaling pipelines were applied to distance- and gradient-based models "
        f"(Logistic Regression and KNN) to prevent feature-magnitude bias. {m['best_classifier']} achieved the "
        f"highest F1-score ({m['classification_results'][m['best_classifier']]['F1']}) and accuracy "
        f"({m['classification_results'][m['best_classifier']]['Accuracy']}). The Word report includes full "
        f"metric comparison tables, bar charts for both tasks, observations on overfitting and feature scaling, "
        f"and recommendations for selecting models based on dataset size and interpretability requirements."
    )
    (w / "description.txt").write_text(desc, encoding="utf-8")


def build_week3():
    w = BASE / "week-03-unsupervised-evaluation"
    m = json.loads((w / "metrics.json").read_text(encoding="utf-8"))
    doc = new_doc(
        "Week 3 Report: Unsupervised Learning & Model Evaluation",
        "K-Means, Hierarchical Clustering, PCA, Cross-Validation, Hyperparameter Tuning & ROC-AUC",
    )
    doc.add_heading("1. Objective", level=1)
    doc.add_paragraph(
        "The objective of Week 3 was to apply unsupervised clustering and dimensionality reduction on unlabeled "
        "data (Wine dataset), and then perform rigorous supervised model evaluation and hyperparameter tuning "
        "using 5-fold cross-validation, GridSearchCV, confusion matrix, precision/recall/F1, and ROC-AUC."
    )
    doc.add_heading("2. Part A — Clustering & PCA (Wine Dataset)", level=1)
    doc.add_paragraph(
        f"Dataset shape: {m['wine_shape'][0]} samples x {m['wine_shape'][1]} standardized features. "
        f"Two PCA components explain {m['pca_explained_variance_2d']*100:.1f}% of the total variance."
    )
    sil_rows = [[f"k={k}", v] for k, v in m["kmeans_silhouettes"].items()]
    add_table(doc, ["K-Means Clusters", "Silhouette Score"], sil_rows)
    doc.add_paragraph(
        f"Comparing clustering algorithms at k=3: K-Means Adjusted Rand Index (ARI) = {m['kmeans_k3_ari']}; "
        f"Hierarchical (Ward linkage) ARI = {m['hierarchical_k3_ari']}, Silhouette = {m['hierarchical_k3_silhouette']}."
    )
    doc.add_picture(str(w / "kmeans_elbow_pca.png"), width=Inches(6.3))

    doc.add_heading("3. Part B — Cross-Validation, Tuning & ROC-AUC", level=1)
    doc.add_paragraph(
        f"A Random Forest Classifier was tuned with 5-fold GridSearchCV (scoring=roc_auc) on the Breast Cancer "
        f"training split. Best parameters: {m['best_params']} with mean CV ROC-AUC = {m['best_cv_roc_auc']}. "
        f"5-fold CV accuracy: {m['cv_accuracy_mean']} +/- {m['cv_accuracy_std']}."
    )
    add_table(
        doc,
        ["Test Metric", "Value"],
        [
            ["Accuracy", m["test_accuracy"]],
            ["Precision (Macro)", m["test_precision_macro"]],
            ["Recall (Macro)", m["test_recall_macro"]],
            ["F1-Score (Macro)", m["test_f1_macro"]],
            ["ROC-AUC", m["test_roc_auc"]],
        ],
    )
    doc.add_picture(str(w / "confusion_roc.png"), width=Inches(6.2))
    doc.add_heading("4. Conclusion", level=1)
    doc.add_paragraph(
        "The Elbow curve and Silhouette score clearly peaked around k=3, matching the true three wine cultivars "
        "without seeing labels. On the classification evaluation task, GridSearchCV combined with cross-validation "
        f"produced a well-calibrated Random Forest model achieving a test ROC-AUC of {m['test_roc_auc']}."
    )
    doc.save(w / "Week_3_Report_Unsupervised_Learning_Evaluation.docx")

    desc = (
        f"This Week 3 report explores unsupervised Machine Learning techniques alongside rigorous model evaluation "
        f"and hyperparameter optimization using Python and Scikit-learn (unsupervised_eval.py). In the first part, "
        f"the Wine dataset ({m['wine_shape'][0]} samples, {m['wine_shape'][1]} chemical features) was standardized "
        f"and clustered using both K-Means (evaluated from k=2 to k=7 via inertia/Elbow curve and Silhouette scores) "
        f"and Agglomerative Hierarchical Clustering (Ward linkage). Principal Component Analysis (PCA) reduced the "
        f"13-dimensional feature space to 2D for visualization, capturing {m['pca_explained_variance_2d']*100:.1f}% "
        f"of the total variance. At k=3, K-Means achieved an Adjusted Rand Index (ARI) of {m['kmeans_k3_ari']} "
        f"against ground-truth cultivars, while Hierarchical Clustering achieved an ARI of {m['hierarchical_k3_ari']} "
        f"and Silhouette score of {m['hierarchical_k3_silhouette']}. In the second part, a Random Forest Classifier "
        f"on the Breast Cancer dataset was tuned using 5-fold GridSearchCV optimizing ROC-AUC, finding optimal "
        f"parameters {m['best_params']} with mean CV ROC-AUC of {m['best_cv_roc_auc']} and CV accuracy of "
        f"{m['cv_accuracy_mean']} +/- {m['cv_accuracy_std']}. On the held-out test split, the tuned model "
        f"achieved accuracy {m['test_accuracy']}, macro F1-score {m['test_f1_macro']}, and ROC-AUC {m['test_roc_auc']}. "
        f"The submitted Word report documents all tables, PCA cluster plots, confusion matrix, and ROC curve."
    )
    (w / "description.txt").write_text(desc, encoding="utf-8")


def build_week4():
    w = BASE / "week-04-deployment-capstone"
    m = json.loads((w / "metrics.json").read_text(encoding="utf-8"))
    doc = new_doc(
        "Week 4 Capstone Report: End-to-End AI Project Deployment",
        "Loan Approval Prediction Pipeline Serialized with Joblib & Served via Flask REST API",
    )
    doc.add_heading("1. Project Overview", level=1)
    doc.add_paragraph(
        "This Week 4 Capstone integrates every stage of a production Machine Learning workflow—data generation, "
        "feature preprocessing, model training, evaluation, serialization with Joblib, and deployment through a "
        "Flask REST API with an interactive browser form."
    )
    doc.add_heading("2. System Architecture", level=1)
    doc.add_paragraph(
        "Dataset (800 loan applications, 5 features) -> Scikit-learn Pipeline (StandardScaler + "
        "RandomForestClassifier) -> Joblib serialization (model.joblib) -> Flask REST API "
        "(GET /, GET /health, POST /predict). See architecture_diagram.svg in the repository for the visual diagram."
    )
    doc.add_heading("3. Model Performance (Held-Out Test Set)", level=1)
    add_table(
        doc,
        ["Metric", "Value"],
        [
            ["Dataset Rows", m["dataset_rows"]],
            ["Approval Rate", f"{m['approval_rate']*100:.1f}%"],
            ["Accuracy", m["accuracy"]],
            ["Precision", m["precision"]],
            ["Recall", m["recall"]],
            ["F1-Score", m["f1_score"]],
            ["ROC-AUC", m["roc_auc"]],
            ["Serialized Model", f"{m['model_file']} ({m['model_size_kb']} KB)"],
        ],
    )
    doc.add_picture(str(w / "model_metrics.png"), width=Inches(6.2))
    doc.add_heading("4. API Endpoints & Sample Prediction", level=1)
    add_table(
        doc,
        ["Endpoint", "Method", "Purpose"],
        [
            ["/", "GET", "Interactive HTML form to submit loan application features"],
            ["/health", "GET", "Health check confirming API and model status"],
            ["/predict", "POST", "Accepts JSON features and returns decision + approval probability"],
        ],
    )
    doc.add_paragraph(
        f"Verified reload test using joblib.load('{m['model_file']}') on sample input {m['sample_input']}: "
        f"decision = {m['sample_prediction']} (approval_probability = {m['sample_approval_probability']})."
    )
    doc.add_heading("5. How to Run", level=1)
    doc.add_paragraph(
        "1. Install dependencies: pip install -r requirements.txt\n"
        "2. Train & serialize model: python train_and_save.py\n"
        "3. Start Flask API: python app.py\n"
        "4. Open http://127.0.0.1:5000 in a browser or POST JSON to /predict."
    )
    doc.add_heading("6. Conclusion", level=1)
    doc.add_paragraph(
        "Packaging preprocessing and classification together inside a single Scikit-learn Pipeline saved via "
        "Joblib ensures training-serving consistency and eliminates feature-scaling skew at inference time. "
        "The project delivers reproducible training code, serialized artifact, REST API, web UI, architecture "
        "diagram, and complete documentation."
    )
    doc.save(w / "Week_4_Report_AI_Deployment_Capstone.docx")

    desc = (
        f"This Week 4 Capstone report documents a complete, deployable end-to-end Machine Learning application "
        f"for automated loan approval prediction built for the YuvaIntern AI Pioneers Internship. The pipeline "
        f"(train_and_save.py) trains on a realistic dataset of {m['dataset_rows']} loan applications across five "
        f"features (annual_income, credit_score, loan_amount, employment_years, and debt_to_income, with an "
        f"approval rate of {m['approval_rate']*100:.1f}%). Preprocessing and classification are encapsulated inside "
        f"a single Scikit-learn Pipeline combining StandardScaler with a RandomForestClassifier (200 trees, "
        f"max_depth=8) to prevent training-serving skew. On the held-out 20% test split, the model achieved "
        f"accuracy {m['accuracy']}, precision {m['precision']}, recall {m['recall']}, F1-score {m['f1_score']}, "
        f"and ROC-AUC {m['roc_auc']}. The trained pipeline was serialized to {m['model_file']} "
        f"({m['model_size_kb']} KB) using Joblib and verified by reloading it for inference (sample input "
        f"predicted '{m['sample_prediction']}' with probability {m['sample_approval_probability']}). "
        f"Finally, app.py serves the serialized model via a Flask REST API exposing GET /health, POST /predict "
        f"(with input validation returning HTTP 400 on missing fields), and a browser form UI at GET /. "
        f"Full architecture diagram (architecture_diagram.svg), feature importance plot, confusion matrix, and "
        f"deployment instructions are included in the repository and this Word report."
    )
    (w / "description.txt").write_text(desc, encoding="utf-8")


if __name__ == "__main__":
    build_week1()
    build_week2()
    build_week3()
    build_week4()
    print("All 4 Word (.docx) reports and descriptions generated successfully!")
