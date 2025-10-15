"""
Student Success Predictor
Predicts whether a student will PASS (1) or FAIL (0) based on:
- hours_studied (numeric)
- attendance (percentage, numeric)

Model: Logistic Regression
"""
# step 1- Imported important libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# step 2- creating a small dataset (It has 10 rows)
def create_dataset():
    data = {
        'hours_studied': [1,2,3,4,5,6,7,8,9,10],
        'attendance':    [50,60,65,70,75,80,85,90,95,100],
        'pass':          [0,0,0,0,1,1,1,1,1,1]  # 0 = Fail, 1 = Pass
    }
    return pd.DataFrame(data)

# step 3 - Training the model
def train_model(df):
    X = df[['hours_studied', 'attendance']]  # feature
    y = df['pass']                           # target

    # Spliting 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(      # train_test_split ensures we evaluate on unseen data
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_test, y_test, y_pred

# step 4 - Evaluating the model
def evaluate(y_test, y_pred):
    print("\n=== Model Evaluation ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# step 5 - predicting new examples
def predict_example(model, hours=4, attendance=70):
    new_data = pd.DataFrame({'hours_studied': [hours], 'attendance': [attendance]})
    pred = model.predict(new_data)[0]
    prob = model.predict_proba(new_data)[0][1]  # probability of PASS
    label = "PASS" if pred == 1 else "FAIL"
    print(f"\nInput -> hours: {hours}, attendance: {attendance}")
    print(f"Predicted: {label} (probability of PASS = {prob:.2f})")

# step 6 - main workflow
def main():
    print("=== Student Success Predictor ===")
    df = create_dataset()
    print("\nSample Data:\n", df)

    model, X_test, y_test, y_pred = train_model(df)
    evaluate(y_test, y_pred)

    # Example predictions
    predict_example(model, hours=4, attendance=70)
    predict_example(model, hours=7, attendance=85)
    predict_example(model, hours=2, attendance=55)
    predict_example(model, hours=8, attendance=30)

if __name__ == "__main__":
    main()
