import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load and clean the dataset
data = pd.read_csv("insurance.csv")
data = data.drop_duplicates()

# Separate features and target
X = data.drop("charges", axis=1)
y = data["charges"]

# Define columns
numerical_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

# Create the preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_features),
        (
            "categorical",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# Create the complete model pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=6,
                random_state=42
            )
        )
    ]
)

# Train and save the model
model.fit(X, y)
joblib.dump(model, "insurance_model.pkl")

print("The model was trained and saved successfully.")