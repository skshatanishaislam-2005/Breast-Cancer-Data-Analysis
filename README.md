# Breast Cancer Data Analysis

An exploratory data analysis project using Python, Pandas, Matplotlib, and statistical methods to investigate patterns in breast cancer patient data.

## 🎯 Project Objective

The goal of this project is to explore breast cancer data and identify relationships between patient characteristics, lifestyle factors, cancer stages, incidence rates, and mortality rates.

This project focuses on statistical analysis rather than claiming that any particular factor causes breast cancer.

## 🛠️ Technologies Used

- Python
- Pandas
- Matplotlib
- Statistics
- Jupyter Notebook / VS Code

## 📊 Analysis Performed

### Exploratory Data Analysis
- Age distribution
- BMI distribution
- Smoking status
- Cancer stage distribution
- Incidence rate distribution
- Mortality rate distribution

### Relationship Analysis
- Screening status vs cancer stage
- Smoking status vs cancer stage
- Cancer stage vs mortality rate
- Age vs BMI
- Age vs incidence rate
- Incidence rate vs mortality rate

### Statistical Analysis
- Mean
- Frequency distributions
- PMF
- CDF
- Conditional probability
- Correlation analysis
- Correlation matrix

## 🔎 Key Findings

The correlation analysis showed:

- Age and incidence rate had a moderate positive correlation.
- Incidence rate and mortality rate had a moderate positive correlation.
- Age and mortality rate showed a weaker positive correlation.
- BMI showed weaker relationships with incidence and mortality rates.
- Age and BMI had almost no linear correlation.

Correlation indicates association in this dataset and does not prove causation.

## 📈 Visualizations

The project contains multiple visualizations created using Matplotlib to understand distributions and relationships between variables.

## 📁 Project Structure

```text
breast-cancer-data-analysis/
│
├── Stats_analysis.py
├── breast_cancer_data.csv
├── README.md
└── visualizations/

🚀 How to Run

Clone the repository and install the required libraries:

pip install pandas matplotlib

Then run:

python3 Stats_analysis.py
⚠️ Disclaimer

This project is an educational data-analysis project. The findings represent patterns in the dataset and should not be interpreted as medical conclusions or causal evidence.


### Before uploading

Your repository should ideally contain:

```text
📁 breast-cancer-data-analysis
   ├── Stats_analysis.py
   ├── breast_cancer_data.csv
   ├── README.md
   └── visualizations/