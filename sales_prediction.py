import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 🔥 FIX for VS Code plot display
plt.switch_backend('TkAgg')

print("🚀 Program Started\n")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("Walmart.csv")  # Make sure filename matches exactly

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nMissing Values:\n", df.isnull().sum())

# Drop missing values (safe)
df = df.dropna()

# =========================
# FEATURES & TARGET
# =========================
x = df[["Temperature", "Fuel_Price", "CPI", "Unemployment"]]
y = df["Weekly_Sales"]

# =========================
# TRAIN TEST SPLIT
# =========================
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# =========================
# MODEL TRAINING
# =========================
model = LinearRegression()
model.fit(x_train, y_train)

# =========================
# PREDICTION
# =========================
y_pred = model.predict(x_test)

# =========================
# EVALUATION
# =========================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# =========================
# RESULTS TABLE
# =========================
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\nSample Predictions:\n", results.head(10))

# =========================
# ACTUAL vs PREDICTED
# =========================
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.show()

# =========================
# RESIDUAL PLOT
# =========================
residuals = y_test - y_pred

plt.figure()
plt.scatter(y_pred, residuals)
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()

print("\n✅ ALL GRAPHS COMPLETED")