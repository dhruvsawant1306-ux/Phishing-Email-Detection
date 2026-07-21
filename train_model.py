import pandas as pd
import re
import nltk
import joblib
nltk.download("stopwords")
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
# Load dataset
df = pd.read_csv("dataset/combined_data.csv")

# Stop words
stop_words = set(stopwords.words("english"))

# Cleaning function
def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
df["clean_text"] = df["text"].apply(clean_text)

# Show original and cleaned text
print("\nOriginal Email:\n")
print(df["text"][0])

print("\nCleaned Email:\n")
print(df["clean_text"][0])
# Convert cleaned text into numbers using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])

# Labels
y = df["label"]

print("\nTF-IDF Matrix Shape:")
print(X.shape)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\n" + "="*50)
print("NAIVE BAYES")
print("="*50)

# Create model
nb_model = MultinomialNB()

# Train
nb_model.fit(X_train, y_train)

# Predict
nb_pred = nb_model.predict(X_test)

# Accuracy
nb_accuracy = accuracy_score(y_test, nb_pred)

print("Accuracy:", nb_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, nb_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, nb_pred))
print("\n" + "="*50)
print("RANDOM FOREST")
print("="*50)

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))
print("\n" + "="*50)
print("NEURAL NETWORK")
print("="*50)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(100,),
    max_iter=10,
    random_state=42
)

mlp_model.fit(X_train, y_train)

mlp_pred = mlp_model.predict(X_test)

mlp_accuracy = accuracy_score(y_test, mlp_pred)

print("Accuracy:", mlp_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, mlp_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, mlp_pred))
# Save the best model (Random Forest)
joblib.dump(rf_model, "model/model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("\n✅ Model saved successfully!")