import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score,mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

# --------------------------
# 1. Load Dataset
# --------------------------
df = pd.read_csv("online_shoppers_intention.csv")
# --------------------------
# 2. Basic EDA
# --------------------------
print(df.head())
print(df.info())
print(df.describe())
df.isnull().sum()
df['Weekend'] = df['Weekend'].astype(int)
df['Revenue'] = df['Revenue'].astype(int)

sns.boxplot(df['Administrative_Duration'])
plt.show()

sns.boxplot(df['ProductRelated_Duration'])
plt.show()

df_encoded = pd.get_dummies(df, 
                            columns=['Month', 'VisitorType'], 
                            drop_first=True)
# --------------------------
# 3. Select ONLY Numeric Features
# --------------------------

num_cols = [
    'Administrative', 'Administrative_Duration',
    'Informational', 'Informational_Duration',
    'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay'
]



# --------------------------
# 4. Scale Numerical Features
# --------------------------

scaler = StandardScaler()
df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])

# --------------------------
# 5. Train-Test Split
# --------------------------


X = df_encoded.drop('Revenue', axis=1)
y = df_encoded['Revenue']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
df_encoded['EngagementScore'] = (
    df['Administrative'] + 
    df['Informational'] + 
    df['ProductRelated']
)

df_encoded['DurationScore'] = (
    df['Administrative_Duration'] + 
    df['Informational_Duration'] + 
    df['ProductRelated_Duration']
)

df_encoded['ExitMinusBounce'] = df['ExitRates'] - df['BounceRates']

df_encoded[['EngagementScore','DurationScore','ExitMinusBounce']] = scaler.fit_transform(
    df_encoded[['EngagementScore','DurationScore','ExitMinusBounce']]
)

#Revenue distribution

sns.countplot(x='Revenue', data=df)
plt.title("Revenue Distribution")
plt.show()

month_map = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,
    'May': 5, 'June': 6, 'Jul': 7, 'Aug': 8,
    'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}

df['MonthNumber'] = df['Month'].map(month_map)

print(df[['Month', 'MonthNumber']].head())

#Correlation Heatmap 
numeric_df = df.select_dtypes(include=['int64', 'float64'])
plt.figure(figsize=(12,6))
sns.heatmap(numeric_df.corr(), cmap='coolwarm', annot=True)
plt.title("Correlation Heatmap Including MonthNumber")
plt.show()

#Boxplot BounceRates vs Revenue

sns.boxplot(x='Revenue', y='BounceRates', data=df)
plt.show()

# --------------------------
# 6. MODELS
# --------------------------

#Logistic Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

y_pred_lr = log_reg.predict(X_test)
y_pred_lr_proba = log_reg.predict_proba(X_test)[:, 1]

print("Logistic Regression Accuracy:", accuracy_score(y_test,y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_lr_proba))
print(classification_report(y_test, y_pred_lr))

#Decision Tree Classifier
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))

#KNN

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)

print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))

#svm
svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train, y_train)

y_pred_svm = svm.predict(X_test)
y_pred_svm_proba = svm.predict_proba(X_test)[:, 1]

print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_svm_proba))
print(classification_report(y_test, y_pred_svm))

cm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
plt.title("SVM Confusion Matrix")
plt.show()


def evaluate(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = (mean_squared_error(y_true, y_pred)) ** 0.5  # manual RMSE
    r2 = r2_score(y_true, y_pred)

# --------------------------
# 7. Evaluate All Regression Models
# --------------------------
evaluate("Logistic Regression", y_test, y_pred_lr)
evaluate("Decision Tree Regression", y_test, y_pred_dt)
evaluate("KNN Regression", y_test, y_pred_knn)
evaluate("SVR Regression", y_test, y_pred_svm)

# --------------------------
# 8. Regression Model Comparison Table
# --------------------------
model_names = ["Logistic", "Decision Tree", "KNN", "SVR"]
model_r2_scores = [
    r2_score(y_test, y_pred_lr),
    r2_score(y_test, y_pred_dt),
    r2_score(y_test, y_pred_knn),
    r2_score(y_test, y_pred_svm)
]

comparison_df = pd.DataFrame({
    "Model": model_names,
    "R2 Score": model_r2_scores
})

print("\n========= REGRESSION MODEL COMPARISON =========")
print(comparison_df.sort_values(by="R2 Score", ascending=False))

# --------------------------
# 9. Identify Best Regression Model
# --------------------------
best_index = np.argmax(model_r2_scores)
best_model_name = model_names[best_index]

print("\nBEST MODEL (Regression):", best_model_name)

sns.scatterplot(x='ExitRates', y='PageValues', hue='Revenue', data=df)
plt.title("Exit Rate vs Page Value")
plt.show()







