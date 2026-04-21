# A4 Assignment Content

## Title
Data Visualization and Prediction Using the Real-World Diabetes Dataset

## Objective
To analyze a real-world dataset, generate multiple visualizations, study the important patterns in the data, and build a simple model to predict diabetes disease progression after one year.

## Dataset Details
- Dataset name: Diabetes dataset
- Type: Real-world medical dataset
- Application: Predicting diabetes disease progression after one year
- Total number of samples: 442
- Number of input attributes: 10
- Number of target outputs: 1
- Originator: Bradley Efron, Trevor Hastie, Iain Johnstone, and Robert Tibshirani
- Source used: `sklearn.datasets.load_diabetes()`

## Attributes In Dataset
- `age`: age in years
- `sex`: sex of the patient
- `bmi`: body mass index
- `bp`: average blood pressure
- `s1`: total serum cholesterol
- `s2`: low-density lipoproteins (LDL)
- `s3`: high-density lipoproteins (HDL)
- `s4`: total cholesterol / HDL ratio
- `s5`: triglyceride-related measurement
- `s6`: blood sugar level
- `target`: disease progression after one year

## Data Preparation
- Loaded the dataset from scikit-learn
- Converted it into a pandas DataFrame
- Checked the structure of the dataset
- No missing values were found
- Created a readable sex label column for plotting
- Divided BMI into groups for comparison

## Train-Test and Model Details
- Model used: MLP Regressor
- Training samples: 353
- Testing samples: 89
- Train-test split: 80:20
- Evaluation parameters: MAE, RMSE, and R² Score
- Maximum iterations given to model: 1500
- Number of iterations completed: 1387
- Number of epochs: 1387

## Evaluation Result
- MAE: 41.06
- RMSE: 51.45
- R² Score: 0.500

## Plots Generated
1. Scatter Plot: BMI vs Disease Progression
2. Histogram: Distribution of Disease Progression
3. Box Plot: Disease Progression by Sex
4. Bar Plot: Average Disease Progression by BMI Group
5. Heatmap: Correlation of Features
6. Scatter Plot: Actual vs Predicted Disease Progression

## Plot Explanations And Insights

### 1. Scatter Plot: BMI vs Disease Progression
- This plot shows the relationship between BMI and disease progression.
- Observation: As BMI increases, disease progression also tends to increase.
- Insight: BMI is one of the strongest features influencing the target.

### 2. Histogram: Distribution of Disease Progression
- This plot shows how the target values are distributed.
- Observation: Most values are concentrated in the middle range, with fewer extreme values.
- Insight: The target is spread over a wide range but does not have equal frequency everywhere.

### 3. Box Plot: Disease Progression by Sex
- This plot compares disease progression between male and female patients.
- Observation: The medians are very close for both groups.
- Insight: Sex alone is not a strong factor in separating disease progression in this dataset.

### 4. Bar Plot: Average Disease Progression by BMI Group
- This plot compares average progression across BMI groups.
- Observation: Higher BMI groups show higher average progression.
- Insight: BMI has a clear positive influence on diabetes progression.

### 5. Heatmap: Correlation of Features
- This plot shows the correlation between all attributes and the target.
- Observation: `bmi`, `s5`, and `bp` have positive correlation with the target, while `s3` has negative correlation.
- Insight: BMI is the strongest positively correlated feature in the dataset.

### 6. Scatter Plot: Actual vs Predicted Values
- This plot compares actual target values and model predictions.
- Observation: The predicted values follow the overall trend of the actual values.
- Insight: The model gives moderate performance and can capture the general pattern.

## Key Findings
- BMI has the strongest positive relationship with diabetes progression.
- Higher BMI groups have higher average disease progression.
- `s5` and blood pressure also influence the target.
- `s3` has a negative relationship with disease progression.
- Sex has only a small effect in this dataset.
- The model gives moderate prediction accuracy.

## Conclusion
The diabetes dataset is a real-world dataset suitable for both visualization and prediction. By using different plots, it is possible to understand how BMI, blood pressure, and serum measurements affect diabetes progression. The machine learning model gives a reasonable baseline result and completes the teacher-requested details such as training, testing, evaluation parameters, and number of iterations or epochs.

## Small Coding Lines
```python
from sklearn.datasets import load_diabetes
data = load_diabetes(as_frame=True)
df = data.frame
```

```python
from sklearn.model_selection import train_test_split
X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

```python
from sklearn.neural_network import MLPRegressor
model = MLPRegressor(hidden_layer_sizes=(64, 32), learning_rate_init=0.01, max_iter=1500, random_state=42)
model.fit(X_train, y_train)
```

```python
sns.scatterplot(data=df, x="bmi", y="target", hue="sex_label")
plt.title("BMI vs Diabetes Progression")
plt.xlabel("BMI")
plt.ylabel("Disease Progression")
```

## What To Draw At The End
- Draw any 4 or more plots from the generated images
- Write the plot title below each figure
- Mention 1 or 2 key insights below each plot
