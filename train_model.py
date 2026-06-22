import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------

# LOAD DATA

# -------------------------

df = pd.read_csv("churn.csv")

print("Original Shape:", df.shape)

# -------------------------

# DATA CLEANING

# -------------------------

# Convert TotalCharges to numeric

df["TotalCharges"] = pd.to_numeric(
df["TotalCharges"],
errors="coerce"
)

# Remove missing values

df = df.dropna()

print("After Cleaning:", df.shape)

# -------------------------

# DROP CUSTOMER ID

# -------------------------

df = df.drop("customerID", axis=1)

# -------------------------

# ENCODE TARGET COLUMN

# -------------------------

df["Churn"] = df["Churn"].map({
"No": 0,
"Yes": 1
})

# -------------------------

# ENCODE CATEGORICAL COLUMNS

# -------------------------

df = pd.get_dummies(
df,
drop_first=True
)

print("After Encoding:", df.shape)

# -------------------------

# FEATURES & TARGET

# -------------------------

x = df.drop("Churn", axis=1)
y = df["Churn"]

print("X Shape:", x.shape)
print("Y Shape:", y.shape)

# -------------------------

# TRAIN TEST SPLIT

# -------------------------

x_train, x_test, y_train, y_test = train_test_split(
x,
y,
test_size=0.2,
random_state=42
)

print("Training Shape:", x_train.shape)
print("Testing Shape:", x_test.shape)

# -------------------------

# MODEL TRAINING

# -------------------------

model = RandomForestClassifier(
random_state=42
)

model.fit(x_train, y_train)

# -------------------------

# PREDICTIONS

# -------------------------

predictions = model.predict(x_test)

# -------------------------

# ACCURACY

# -------------------------

accuracy = accuracy_score(
y_test,
predictions
)

print("\nAccuracy:", accuracy)

# -------------------------

# CLASSIFICATION REPORT

# -------------------------

print("\nClassification Report:\n")

print(
classification_report(
y_test,
predictions
)
)

# -------------------------

# FEATURE IMPORTANCE

# -------------------------

feature_importance = pd.DataFrame({
"Feature": x.columns,
"Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
by="Importance",
ascending=False
)

print("\nTop 10 Important Features:\n")
print(feature_importance.head(10))

# -------------------------

# SAVE MODEL

# -------------------------

joblib.dump(
model,
"churn_model.pkl"
)

joblib.dump(
x.columns.tolist(),
"model_columns.pkl"
)

print("\nFiles Saved Successfully!")
print("churn_model.pkl")
print("model_columns.pkl")
