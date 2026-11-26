# Diabetes Outcome Classification with Python

## Project overview
This is my first Python machine-learning portfolio project. It compares Logistic Regression, Random Forest and XGBoost for classifying the diabetes outcome recorded in the Pima diabetes dataset.
The project demonstrates data inspection, missing-value handling, exploratory analysis, pipeline-based preprocessing, cross-validation, hyperparameter tuning, evaluation and model interpretation. It is a beginner learning project, not a validated clinical or future-risk prediction tool.

## Data source
Script 1 downloads a GitHub-hosted CSV copy maintained in Jason Brownlee's Datasets repository. The historical dataset is commonly known as the Pima Indians Diabetes dataset and is attributed to the US National Institute of Diabetes and Digestive and Kidney Diseases.
The code does not download directly from UCI. The population comprises women aged 21 or older of Pima heritage; results should not be assumed to generalise to other populations.
Dataset detail	Value
Records	768
Original predictors	8
Negative outcomes	500
Positive outcomes	268
Training observations	537
Test observations	231
Test negatives / positives	150 / 81

The target is diabetes: 0 for negative and 1 for positive. The task concerns this recorded outcome, not prospective 
## prediction of future disease.
Predictors and preprocessing
The original predictors are pregnancy count (pregnant), glucose, diastolic blood pressure (pressure), triceps skinfold thickness (triceps), insulin, BMI (mass), diabetes pedigree score and age.
Zeros in glucose, pressure, triceps, insulin and BMI are treated as missing values. Zero pregnancies remains a valid value. The split is stratified, with 30% reserved for testing and random_state=42.
Each model is saved as a complete pipeline:
1. Replace designated zeros with missing values.
2. Impute missing values using training medians.
3. Add two exploratory ratios: glucose/BMI and age/glucose.
4. Standardise predictors.
5. Fit the classifier.
Imputation and scaling are fitted within each training fold during cross-validation. The ratios are exploratory features, not established clinical indicators. Tree models do not require standardisation, but use the same preprocessing structure for simplicity.
Script 4 performs exploratory analysis on the training split. Script 5 produces a training-only reference dataset and feature scores; that reference CSV is not used to train the models.

## Training and model selection
Five-fold training cross-validation evaluates ROC-AUC. GridSearchCV searches:
Model	Parameters searched
Logistic Regression	C: 0.01, 0.1, 1, 10
Random Forest	Trees: 50, 100, 200; maximum depth: unrestricted, 10, 20
XGBoost	Trees: 50, 100, 200; maximum depth: 3, 6, 9

The selected pipeline for each model family is refitted on the training set. The preferred family is selected by its best mean training-CV AUC, not by test performance.
Model	Best mean CV AUC	Fold-score SD	Selected settings
Logistic Regression	0.835	0.026	C = 1
Random Forest	0.811	0.022	200 trees; depth 10
XGBoost	0.798	0.022	50 trees; depth 3

Logistic Regression is the preferred model under this selection rule. These CV scores were used for tuning and selection; they are not independent final performance estimates. Fold-score SD is not a confidence interval.
Test results have been inspected during project development. The test set should not be described as never previously examined, and further tuning to improve these test scores is avoided.

## Test results
Classification metrics use the models' default decision rule, approximately a 0.5 positive-class probability threshold.
Model	Accuracy	Sensitivity	Specificity	Precision	F1	ROC-AUC	Average Precision
Logistic Regression	0.740	0.519	0.860	0.667	0.583	0.836	0.723
Random Forest	0.736	0.556	0.833	0.643	0.596	0.823	0.714
XGBoost	0.779	0.630	0.860	0.708	0.667	0.830	0.698

Model	True negatives	False positives	False negatives	True positives
Logistic Regression	129	21	39	42
Random Forest	125	25	36	45
XGBoost	129	21	30	51

Logistic Regression has the highest observed test ROC-AUC and Average Precision. XGBoost has higher observed sensitivity, accuracy and F1 at the default decision rule. These descriptive differences on one small split do not establish reliable superiority or clinical suitability.
For the preferred Logistic Regression model, 39 of 81 positive observations are missed at the default threshold. Its discrimination score should therefore not be interpreted as evidence of screening readiness. Average Precision is the precision-recall summary reported here; it is not interchangeable with every definition of PR-AUC.

## Interpretation
- Random Forest impurity importance ranks glucose, BMI and age/glucose ratio highest in the saved model.
- Logistic coefficients describe standardised predictors within the fitted, regularised model. Correlated predictors and engineered ratios affect their interpretation.
- SHAP summarises contributions to the Random Forest's diabetes-class output for the test observations. It explains that model, not necessarily the preferred Logistic Regression model.
Different interpretation methods need not rank features identically. Importance, coefficient signs and SHAP values do not establish causal effects or independent clinical risk factors.

## Limitations
The dataset is small, historical and restricted to one population. No external validation or probability-calibration assessment was performed.
Results depend on a single split. Hyperparameter grids are small, and tuning-CV scores are subject to selection optimism. Test results were inspected during development.
The target is imbalanced. Stratification and several evaluation metrics are used, but no resampling, class weighting or threshold optimisation is included. These are optional extensions, not requirements for completing this beginner project.
Median imputation is simple, and insulin has substantial missingness. Missingness mechanisms were not modelled. Ratio features lack clinical validation.
Random Forest and XGBoost have substantial training-versus-test AUC gaps, consistent with overfitting. Expanding the search or using a more complex model would not guarantee improvement.
Random Forest impurity importance may favour some feature types and distribute importance across correlated predictors. The analysis is descriptive and educational.

## Project files
Location	Contents
01_RAW_DATA/	Downloaded CSV and saved train/test splits
02_SCRIPTS/	Eight numbered scripts and custom_transformers.py
03_OUTPUTS/figures/	Exploratory, evaluation and interpretation plots
03_OUTPUTS/tables/	CV results, test metrics and interpretation
03_OUTPUTS/models/	Full fitted pipelines saved with joblib
requirements.txt	Package dependencies
DISCLAIMER.md	Purpose, limitations and learning acknowledgements

Data splits, CSV outputs and saved models may be excluded from Git by the supplied ignore rules. The scripts regenerate them.

## How to run
Extract or clone the project. Open a terminal in the main folder containing 02_SCRIPTS and requirements.txt. Run commands in the terminal, not inside the Python interactive prompt.
Install dependencies:
python -m pip install -r requirements.txt
Run each script in order, waiting for it to finish:
python 02_SCRIPTS/01_Download_data.py
python 02_SCRIPTS/02_Data_Inspection.py
python 02_SCRIPTS/03_Data_Preprocessing.py
python 02_SCRIPTS/04_Exploratory_Analysis.py
python 02_SCRIPTS/05_Feature_Engineering.py
python 02_SCRIPTS/06_Model_Training.py
python 02_SCRIPTS/07_Model-evaluation.py
python 02_SCRIPTS/08_Model_Interpretation.py
On Windows, use py instead of python if that is the available launcher. Internet access is required for installation and the dataset download. Script 1 creates the folders.
Scripts 4 and 5 are exploratory and can be skipped without changing model training. Script 6 must precede scripts 7 and 8; script 7 must precede script 8. Training takes longer because it fits many models during cross-validation.
Keep custom_transformers.py inside 02_SCRIPTS; it is required to load the saved pipelines. The listed terminal commands make the module available to the scripts.
If a command fails, resolve the first error before continuing. Otherwise, old outputs may be mistaken for newly generated results.

## Outputs
Key tables in 03_OUTPUTS/tables/:
- cv_results.csv: selected parameters, mean training-CV AUC and fold-score SD.
- preferred_model.txt: preferred model family under the CV rule.
- evaluation_summary.csv: test counts and metrics.
- model_comparison.csv: training and test AUC.
- summary_by_outcome.csv: training-set means.
- engineered_reference.csv: training-only exploratory reference.
- feature_importance_rf.csv: Random Forest impurity importance.
- logistic_coefficients.csv: standardised-model coefficients.
- model_interpretation.txt: generated summary.
Figures include feature distributions, outcome boxplots, a correlation heatmap, feature scores, train/test comparison, confusion matrices, ROC and precision-recall curves, feature importance, logistic coefficients and the SHAP summary.
Models in 03_OUTPUTS/models/:
- LogisticRegression.pkl
- RandomForest.pkl
- XGBoost.pkl
These contain full pipelines. Saved models can be sensitive to dependency-version changes; rebuilding with the scripts is preferable when environments differ. Load joblib/pickle files only from trusted sources.
SHAP is optional in script 8. If it is not installed, its plot is skipped. If installed but an explanation error occurs, resolve it before claiming a successful full run.

## Author and acknowledgements
Tshegofatso Leope
BHSc Biomedical Sciences, University of the Witwatersrand
Initially developed in September 2026; refined in October 2026.
This first Python ML project was developed through self-study, course examples, documentation and assistance with debugging and refinement. See DISCLAIMER.md for further context.