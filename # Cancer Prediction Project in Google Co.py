# Cancer Prediction Project in Google Colab

# Step 1: Import Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load the Breast Cancer Dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Step 3: Display Basic Information
print("✅ Dataset Loaded Successfully\n")
print("🔍 First 5 rows:")
display(df.head())

print("\n🧪 Dataset Info:")
print(df.info())

print("\n📊 Class Distribution:")
print(df['target'].value_counts())  # 0 = Malignant, 1 = Benign

# Step 4: Visualizations (Optional but Good for Understanding)
plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df)
plt.title('Cancer Diagnosis (0 = Malignant, 1 = Benign)')
plt.show()

# Step 5: Train-Test Split
X = df.drop(['target'], axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Step 6: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 7: Train the Model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Step 8: Make Predictions
y_pred = model.predict(X_test_scaled)

# Step 9: Evaluation
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {acc * 100:.2f}%")

print("\n📉 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))
