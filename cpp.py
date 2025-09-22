import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("/content/customer_churn_dataset-training-master.csv")
df.head()
df2= pd.read_csv("/content/customer_churn_dataset-testing-master.csv")
df2.head()
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV


from sklearn.linear_model import LogisticRegression


from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
df2= df2.drop(['CustomerID'], axis=1)
df2.head()
cat_cols = ["Gender", "Contract Length", "Subscription Type"]

# Display value counts and percentages for each categorical column
for col in cat_cols:
    print(f"\nColumn: {col}")
    print(df2[col].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
# Columns to plot
bar_cols = ["Gender", "Contract Length", "Subscription Type", "Support Calls"]

# Set up grid
n_cols = 2
n_rows = (len(bar_cols) + n_cols - 1) // n_cols

plt.figure(figsize=(15, 4 * n_rows))

for i, col in enumerate(bar_cols, 1):
    plt.subplot(n_rows, n_cols, i)
    order = df[col].value_counts().index  # sort bars by frequency
    sns.countplot(x=col, data=df, order=order, palette="Set2")
    plt.title(f"Distribution of {col}")
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
print('picture1')
df2 = df2.drop(columns=['Payment Delay'], axis=1)
X = df2.drop('Churn', axis=1)
y = df2['Churn']
label_encoders = {}

for col in X.select_dtypes(include=['object', 'category']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))  # Convert to string to handle mixed types
    label_encoders[col] = le
numeric_cols = ['Age', 'Tenure', 'Usage Frequency', 
                'Support Calls', 'Total Spend', 'Last Interaction']

# Initialize scaler
scaler = StandardScaler()

# Copy before scaling
X_scaled = X.copy()

# Scale only numeric columns
X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=50
)
models = { 
          'LogisticRegression' : (LogisticRegression(), {'C': [1, 10], 'max_iter': [50, 100]})}
metrics_cols = ['model_name','test_accuracy','test_precision','test_recall','test_f1']

model_name=[]
test_accuracy=[]
test_precision=[]
test_recall=[]
test_f1=[]
best_params = []

from sklearn.model_selection import cross_validate

# Metrics
scoring = ['accuracy', 'precision', 'recall', 'f1']

# Cross-validation for each model
for name, (model, params) in models.items():
    grid = GridSearchCV(model, param_grid=params, cv=7, scoring='accuracy')
    grid.fit(X, y)
    
    best_model = grid.best_estimator_
    cv_results = cross_validate(best_model, X, y, cv=7, scoring=scoring, return_train_score=False)
    
    model_name.append(name)  # use the dict key
    test_accuracy.append(round(cv_results['test_accuracy'].mean(), 3) * 100)
    test_precision.append(round(cv_results['test_precision'].mean(), 3) * 100)
    test_recall.append(round(cv_results['test_recall'].mean(), 3) * 100)
    test_f1.append(round(cv_results['test_f1'].mean(), 3) * 100)
    best_params.append(grid.best_params_)


# Create DataFrame
metrics_dict = {
    'model': model_name,
    'test_accuracy': test_accuracy,
    'test_precision': test_precision,
    'test_recall': test_recall,
    'test_f1': test_f1,
    'best_params': best_params
}

model_metrics = pd.DataFrame(metrics_dict).sort_values('test_accuracy', ascending=False)

# Style output
metrics_styled = model_metrics.style.background_gradient(
    subset=['test_accuracy', 'test_f1'], cmap='YlGn'
)

metrics_styled
from sklearn.metrics import ConfusionMatrixDisplay

# Make predictions
y_pred = best_model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title('Confusion Matrix of Logistic Regression')
plt.show()
