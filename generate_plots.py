import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor


BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"


def add_figure_caption(title: str) -> None:
    plt.suptitle(title, fontsize=15, fontweight="bold", y=1.02)


def main() -> int:
    PLOTS_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    bundle = load_diabetes(as_frame=True)
    df = bundle.frame.copy()
    df["sex_label"] = df["sex"].apply(lambda value: "Male" if value > 0 else "Female")
    df["bmi_group"] = pd.qcut(
        df["bmi"],
        q=4,
        labels=["Q1 Low BMI", "Q2 Mid-Low", "Q3 Mid-High", "Q4 High BMI"],
    )

    X = df[bundle.feature_names]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        learning_rate_init=0.01,
        max_iter=1500,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = math.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    bmi_group_mean = (
        df.groupby("bmi_group", observed=False)["target"]
        .mean()
        .reset_index()
    )
    corr = df[bundle.feature_names + ["target"]].corr(numeric_only=True)
    top_corr = corr["target"].drop("target").sort_values(ascending=False)

    print("Dataset: Diabetes dataset")
    print("Application: Predicting diabetes disease progression after one year")
    print("Originator: Bradley Efron, Trevor Hastie, Iain Johnstone, Robert Tibshirani")
    print(f"Total samples: {len(df)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print("Evaluation parameters: MAE, RMSE, R^2")
    print(f"Iterations / epochs completed by model: {model.n_iter_}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R^2 Score: {r2:.3f}")
    print("\nTop feature correlations with target:")
    print(top_corr.to_string())

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="bmi",
        y="target",
        hue="sex_label",
        alpha=0.75,
        s=65,
    )
    plt.title("BMI vs Diabetes Progression")
    plt.xlabel("Body Mass Index (standardized)")
    plt.ylabel("Disease Progression After 1 Year")
    plt.legend(title="Sex")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_scatter_bmi_vs_progression.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.histplot(df["target"], bins=25, kde=True, color="#dd8452")
    plt.title("Distribution of Diabetes Progression")
    plt.xlabel("Disease Progression Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_histogram_progression_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.boxplot(data=df, x="sex_label", y="target", hue="sex_label", legend=False)
    plt.title("Disease Progression by Sex")
    plt.xlabel("Sex")
    plt.ylabel("Disease Progression Score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_boxplot_sex_vs_progression.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.barplot(data=bmi_group_mean, x="bmi_group", y="target", color="#4c72b0")
    plt.title("Average Disease Progression by BMI Group")
    plt.xlabel("BMI Group")
    plt.ylabel("Average Disease Progression Score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_bar_bmi_group_vs_progression.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Correlation Heatmap of Diabetes Features")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_heatmap_feature_correlation.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=predictions, color="#55a868", s=65, alpha=0.8)
    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())
    plt.plot([low, high], [low, high], linestyle="--", color="black", label="Ideal fit")
    plt.title("Actual vs Predicted Disease Progression")
    plt.xlabel("Actual Progression")
    plt.ylabel("Predicted Progression")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_scatter_actual_vs_predicted.png", dpi=300)
    plt.close()

    print(f"\nSaved plots to: {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
