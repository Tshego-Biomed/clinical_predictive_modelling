# Project Purpose and Disclaimer

## About this project
This is my first Python machine-learning project. It compares models for classifying the diabetes outcome recorded in the Pima diabetes dataset.
I used it to practise Python data analysis, training pipelines, cross-validation, model evaluation and interpretation, building on my earlier R projects.

## Educational scope
This is a beginner portfolio project. It is not a validated clinical model, medical device or future-diabetes-risk calculator. Its outputs should not be used for diagnosis, screening, triage, treatment or individual medical decisions.
The models classify the outcome supplied in the dataset. Their scores do not establish clinical usefulness, calibrated individual probabilities or performance in other populations.

## Data source
The author did not collect the original data. The analysis uses an existing historical dataset, commonly called the Pima Indians Diabetes dataset and attributed to the US National Institute of Diabetes and Digestive and Kidney Diseases.
The download script retrieves a CSV copy from Jason Brownlee's public GitHub Datasets repository. It does not download directly from UCI.
The dataset represents women aged 21 or older of Pima heritage. The models should not be assumed to generalise to other demographic groups or present-day clinical settings.

## Analysis limitations
Evaluation uses one stratified train/test split. Hyperparameters and the preferred model are selected using training cross-validation. Those CV scores were used for selection and are not independent final estimates.
The test results have been inspected during development. Small differences between model scores do not establish reliable superiority.
Calibration and external validation were not assessed. Missing values are handled with median imputation. Engineered ratio features are exploratory. Tree-model training-versus-test gaps suggest overfitting.
Feature importance, logistic coefficients and SHAP explain aspects of fitted models; they do not establish causal relationships or validated clinical risk factors.

## Learning and assistance
I developed and refined this project through self-study, online courses, reference examples and documentation. Internet resources and AI tools assisted with debugging, explanations and code refinement.
The project is presented as work completed with learning support. I aim to understand and explain each stage and continue strengthening my ability to adapt the code independently.

## Skills practised
- Importing and inspecting tabular data.
- Handling missing values and stratified splitting.
- Building preprocessing and classification pipelines.
- Training and tuning Logistic Regression, Random Forest and XGBoost.
- Reporting confusion matrices, ROC-AUC and precision-recall metrics.
- Interpreting fitted models with appropriate limitations.
- Documenting a reproducible workflow.

## Reuse
Code and results may contain errors and may behave differently across dependency versions. Users should inspect the workflow and regenerate outputs before relying on them for their own learning.
See README.md for the methods, saved results, run instructions and limitations.