# Data Science Assignment

## Title
Data Visualization and Basic Prediction Using the Real-World Diabetes Dataset

## Objective
To study a real-world dataset, create multiple visualizations, identify important patterns, and build a simple predictive model for disease progression.

## Dataset Details
- Dataset name: Diabetes dataset
- Domain / application: Medical data analysis and prediction of diabetes disease progression after one year
- Total number of samples: 442
- Total number of input attributes: 10
- Target variable: Quantitative measure of disease progression after one year
- Originator / source: Bradley Efron, Trevor Hastie, Iain Johnstone, and Robert Tibshirani
- Dataset available through: `sklearn.datasets.load_diabetes()`

## Attributes Used
- `age`: age in years
- `sex`: patient sex
- `bmi`: body mass index
- `bp`: average blood pressure
- `s1`: total serum cholesterol
- `s2`: low-density lipoproteins
- `s3`: high-density lipoproteins
- `s4`: total cholesterol / HDL
- `s5`: triglyceride-related measurement
- `s6`: blood sugar level
- `target`: diabetes disease progression after one year

## Tools Used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Data Preparation
- Loaded the dataset directly from scikit-learn
- Converted the dataset into a pandas DataFrame
- Created a readable `sex_label` column for plotting
- Divided BMI into 4 quartile-based groups for comparison
- No missing values were present in the dataset

## Train-Test Split and Model Details
- Model used: `MLPRegressor`
- Training samples: 353
- Testing samples: 89
- Train-test ratio: 80:20
- Evaluation parameters: MAE, RMSE, and R² Score
- Maximum iterations given: 1500
- Actual iterations completed by the model: 1387
- Epochs: In this scikit-learn model, iterations act as the training passes used for optimization

## Model Evaluation Result
- Mean Absolute Error (MAE): 41.06
- Root Mean Squared Error (RMSE): 51.45
- R² Score: 0.500

## Plot 1: Scatter Plot
- Plot name: BMI vs Diabetes Progression
- Type: Scatter Plot
- X-axis: `bmi`
- Y-axis: `target`
- Legend: `sex_label`

### Insight
The scatter plot shows a positive relationship between BMI and diabetes progression. Patients with higher BMI tend to have higher progression scores. The trend is not perfect, but the upward pattern is clearly visible.

## Plot 2: Histogram
- Plot name: Distribution of Diabetes Progression
- Type: Histogram
- X-axis: `target`
- Y-axis: Frequency

### Insight
The progression scores are spread across a wide range. Most observations are concentrated in the middle range, with fewer patients at the extreme low and high ends.

## Plot 3: Box Plot
- Plot name: Disease Progression by Sex
- Type: Box Plot
- X-axis: `sex_label`
- Y-axis: `target`

### Insight
The male and female distributions are fairly similar. Their median progression values are close, so sex alone is not a strong separator in this dataset.

## Plot 4: Bar Plot
- Plot name: Average Disease Progression by BMI Group
- Type: Bar Plot
- X-axis: BMI Group
- Y-axis: Average `target`

### Insight
Average disease progression rises steadily from the lowest BMI group to the highest BMI group. This supports the idea that BMI is one of the most important features in the dataset.

## Plot 5: Heatmap
- Plot name: Correlation Heatmap of Diabetes Features
- Type: Heatmap

### Insight
BMI has the strongest positive correlation with the target. `s5` and `bp` also show notable positive relationships, while `s3` has a negative relationship with disease progression.

## Plot 6: Actual vs Predicted Scatter Plot
- Plot name: Actual vs Predicted Disease Progression
- Type: Scatter Plot

### Insight
The predicted values follow the general direction of the actual values, but they do not match perfectly. This means the model captures the overall pattern, while still leaving room for improvement.

## Key Findings
- BMI is the most influential feature among the available attributes.
- Higher BMI groups show much higher average disease progression.
- `s5` and blood pressure also contribute positively to progression.
- Sex has only a small effect compared with BMI and biochemical measurements.
- The model gives moderate prediction performance with an R² score of 0.500.

## Conclusion
This real-world diabetes dataset is suitable for both visualization and prediction tasks. The plots clearly show that BMI and a few blood-related measurements are strongly associated with disease progression. The machine learning model gives a reasonable baseline result and helps complete the extra details requested for training, testing, evaluation, and iterations.

## Files Generated
- Plot script: `generate_plots.py`
- Written report: `assignment.md`
- Output images: `plots/`

## How To Run
```bash
python3 generate_plots.py
```

## What To Submit
- Soft copy:
  - `assignment.md`
  - The plot images saved in the `plots/` folder
- Hard copy:
  - Title
  - Dataset details
  - At least four plots
  - Key insights
  - Model details
  - Conclusion
