# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM for Spam Mail Detection using Python.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter Notebook
3. Dataset – spam.csv

## Algorithm
1. Import the required Python libraries for data handling, text processing, SVM classification and visualization.
2. Load the spam dataset and select the message category (`v1`) and message text (`v2`).
3. Convert the text messages into numerical features using TF-IDF vectorization.
4. Split the dataset into training and testing sets.
5. Train the Support Vector Machine (SVM) classifier using the training data.
6. Predict the message categories using the testing data and evaluate the model.
7. Display the confusion matrix and save the output image as `sam.png`.

## Program:
```python
# Program to implement SVM for Spam Mail Detection.
# Developed by: nikkil varshan
# RegisterNumber: 212225040280

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset
data = pd.read_csv("spam.csv", encoding="latin1")

# Select required columns and remove unnecessary columns
data = data[["v1", "v2"]]
data.columns = ["Category", "Message"]
data = data.dropna()

# Separate input and output
X = data["Message"]
y = data["Category"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create and train the SVM model
model = LinearSVC()
model.fit(X_train, y_train)

# Predict the test data
y_pred = model.predict(X_test)

# Evaluate the model
print("SVM Spam Mail Detection")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.title("SVM - Spam Mail Detection")
plt.tight_layout()

# Save the output image
plt.savefig("sam.png", dpi=300)
plt.show()

print("Output image saved as sam.png")
```

## Output:

<img width="713" height="278" alt="image" src="https://github.com/user-attachments/assets/9d58b4de-4886-4d32-8012-7d49e2121ac5" />
<img width="1800" height="1500" alt="exp-12" src="https://github.com/user-attachments/assets/35dd8cfc-a5a9-4fbb-b2f3-39777a43a5d2" />


## Result:
Thus the program to implement the SVM for Spam Mail Detection is written and verified using Python programming.
