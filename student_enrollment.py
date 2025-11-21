import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

# ============================================
# LOAD SAMPLE DATA (you can replace with real data)
# ============================================
data = pd.DataFrame({
    "student_id": range(1, 51),
    "age": np.random.randint(18, 25, size=50),
    "gender": np.random.randint(0, 2, size=50),
    "high_school_gpa": np.random.uniform(2.0, 4.0, size=50),
    "credits_completed": np.random.randint(10, 40, size=50),
    "attendance_rate": np.random.uniform(0.5, 1.0, size=50),
    "enrolled": np.random.randint(0, 2, size=50)   # Target: 1 = enrol, 0 = struggle
})

print("First 5 rows of data:")
print(data.head())

# ============================================
# PREPROCESSING
# ============================================
X = data[["age", "gender", "high_school_gpa", "credits_completed", "attendance_rate"]]
y = data["enrolled"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================================
# TRAIN MODEL
# ============================================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ============================================
# EVALUATION
# ============================================
predictions = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# ============================================
# FEATURE IMPORTANCE PLOT
# ============================================
importances = model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(8, 4))
plt.barh(feature_names, importances)
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ============================================
# STUDENT SUPPORT REPORT
# ============================================

# Add predictions back to the dataframe
data["prediction"] = model.predict(X)

# Risk reason analyzer
def get_risk_reason(row):
    reasons = []
    if row["attendance_rate"] < 0.75:
        reasons.append("Low attendance")
    if row["high_school_gpa"] < 2.5:
        reasons.append("Low GPA")
    if row["credits_completed"] < 20:
        reasons.append("Low completed credits")

    if len(reasons) == 0:
        return "Good standing"
    return ", ".join(reasons)

# Add risk reasons
data["risk_reason"] = data.apply(get_risk_reason, axis=1)

# Separate groups
likely_to_enroll = data[data["prediction"] == 1]
needs_support = data[data["prediction"] == 0]

print("\n==============================")
print("STUDENTS LIKELY TO ENROLL")
print("==============================")
for _, row in likely_to_enroll.iterrows():
    print(f"Student {row['student_id']} → Likely to Enroll (Reason: {row['risk_reason']})")

print("\n==============================")
print("STUDENTS WHO NEED SUPPORT")
print("==============================")
for _, row in needs_support.iterrows():
    print(f"Student {row['student_id']} → Needs Support (Reason: {row['risk_reason']})")
