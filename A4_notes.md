# A4 Notes For Submission

## Title
Data Visualization and Prediction Using the Diabetes Dataset

## Dataset
- Real-world diabetes dataset from scikit-learn
- 442 samples
- 10 input features and 1 target output
- Originators: Bradley Efron, Trevor Hastie, Iain Johnstone, Robert Tibshirani
- Application: predict diabetes disease progression after one year

## Train-Test Details
- Training samples: 353
- Testing samples: 89
- Model: MLP Regressor
- Evaluation parameters: MAE, RMSE, R² Score
- Max iterations: 1500
- Completed iterations: 1387

## Result
- MAE: 41.06
- RMSE: 51.45
- R² Score: 0.500

## Plots Used
1. Scatter Plot: BMI vs disease progression
2. Histogram: distribution of disease progression
3. Box Plot: disease progression by sex
4. Bar Plot: average disease progression by BMI group
5. Heatmap: feature correlation
6. Scatter Plot: actual vs predicted values

## Key Insights
- BMI has the strongest positive relationship with disease progression
- Higher BMI groups show higher average target values
- `s5` and blood pressure also affect progression
- Sex has only a small effect in this dataset
- The model gives moderate prediction performance

## Conclusion
The diabetes dataset is useful for both visualization and prediction. The analysis shows that BMI and blood-related measurements are important in disease progression, and the model gives a reasonable baseline prediction.
