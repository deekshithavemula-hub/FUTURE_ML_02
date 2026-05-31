# FUTURE_ML_02
Support Ticket Classification 
Project: Support Ticket Classification System
Objective
Classify customer support tickets into categories such as:
Technical Issue
Billing Issue
Account Issue
Python Code
Python
# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Sample Dataset
data = {
    "ticket": [
        "Unable to login to my account",
        "Payment deducted but service not activated",
        "App crashes when I open it",
        "Need refund for my subscription",
        "Forgot my password",
        "Website is loading very slowly",
        "Incorrect bill charged",
        "Account locked after multiple attempts"
    ],
    "category": [
        "Account",
        "Billing",
        "Technical",
        "Billing",
        "Account",
        "Technical",
        "Billing",
        "Account"
    ]
}

df = pd.DataFrame(data)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    df["ticket"],
    df["category"],
    test_size=0.2,
    random_state=42
)

# Create Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train Model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
print("Classification Report:")
print(classification_report(y_test, predictions))

# Test New Ticket
new_ticket = ["My account password is not working"]
result = model.predict(new_ticket)

print("\nPredicted Category:", result[0])
Expected Output
Plain text
Classification Report:
(Accuracy and Precision Scores)

Predicted Category: Account
Project Structure
Plain text
FUTURE_ML_02/
│
├── support_ticket_classification.py
├── dataset.csv
├── README.md
└── screenshots/
