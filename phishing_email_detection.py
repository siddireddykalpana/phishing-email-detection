# ==========================================
# PHISHING EMAIL DETECTION MODEL
# ==========================================

# Install Required Libraries:
# pip install pandas scikit-learn

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================
# Sample Dataset
# ==========================================

data = {
    "email": [
        "Your bank account has been suspended. Click here to verify.",
        "Win a free iPhone now!!!",
        "Meeting scheduled tomorrow at 10 AM",
        "Update your password immediately",
        "Project submission deadline extended",
        "Congratulations! You won a lottery prize",
        "Invoice attached for your purchase",
        "Urgent action required for account verification",
        "Team meeting postponed to Friday",
        "Claim your free cashback reward now"
    ],

    "label": [
        "Phishing",
        "Phishing",
        "Safe",
        "Phishing",
        "Safe",
        "Phishing",
        "Safe",
        "Phishing",
        "Safe",
        "Phishing"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# ==========================================
# Convert Text into Numerical Features
# ==========================================

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["email"])

y = df["label"]

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ==========================================
# Train Machine Learning Model
# ==========================================

model = MultinomialNB()

model.fit(X_train, y_train)

# ==========================================
# Predictions
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# Accuracy and Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===================================")
print(" PHISHING EMAIL DETECTION RESULTS ")
print("===================================\n")

print(f"Accuracy: {accuracy * 100:.2f}%\n")

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# Test Custom Email
# ==========================================

print("\n===================================")
print(" TEST YOUR OWN EMAIL ")
print("===================================\n")

custom_email = input("Enter Email Text: ")

custom_data = vectorizer.transform([custom_email])

prediction = model.predict(custom_data)

print("\nPrediction Result:")

if prediction[0] == "Phishing":
    print("⚠️ This Email is PHISHING")
else:
    print("✅ This Email is SAFE")

# ==========================================
# Save Results
# ==========================================

with open("phishing_report.txt", "w") as file:
    file.write("PHISHING EMAIL DETECTION REPORT\n")
    file.write("=" * 40 + "\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write("\nConfusion Matrix:\n")
    file.write(str(confusion_matrix(y_test, y_pred)))

print("\nReport Saved as phishing_report.txt")