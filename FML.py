#Author: Rutuja Wankhede

import pandas as pd

# Load dataset
def load_data():
    """
    Load the diabetes dataset (Pima Indians dataset).
    Columns: Pregnancies, Glucose, BloodPressure, SkinThickness,
             Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
    """
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    df = pd.read_csv(url)
    return df

# "Train" (find average values for diabetic and non-diabetic)
def train_model(df):
    diabetic = df[df["Outcome"] == 1]
    non_diabetic = df[df["Outcome"] == 0]

    # Compute averages
    avg_diabetic = diabetic.mean()
    avg_non_diabetic = non_diabetic.mean()

    print("\n✅ Model 'trained' using statistical averages!")
    print(f"📊 Total Records: {len(df)}")
    print(f"📈 Average Glucose (Diabetic): {avg_diabetic['Glucose']:.2f}")
    print(f"📉 Average Glucose (Non-Diabetic): {avg_non_diabetic['Glucose']:.2f}")

    return avg_diabetic, avg_non_diabetic

# Predict for new patient (using thresholds)
def predict_diabetes(avg_d, avg_nd, input_data):
    """
    input_data: [Pregnancies, Glucose, BloodPressure, SkinThickness,
                 Insulin, BMI, DiabetesPedigreeFunction, Age]
    """
    (preg, glu, bp, skin, ins, bmi, dpf, age) = input_data
    score = 0

    # Simple rule-based decision (hand-crafted)
    if glu > avg_d["Glucose"] - 5:
        score += 2
    if bmi > avg_d["BMI"] - 3:
        score += 1
    if age > avg_d["Age"] - 5:
        score += 1
    if bp > avg_d["BloodPressure"] - 5:
        score += 1
    if ins > avg_d["Insulin"] - 20:
        score += 1

    if score >= 3:
        print("\n⚠️ The person is likely to have Diabetes.")
    else:
        print("\n✅ The person is unlikely to have Diabetes.")

#  Main
def main():
    print("=== Diabetes Prediction System (No sklearn) ===\n")
    df = load_data()
    print("Sample Data:\n", df.head())

    avg_d, avg_nd = train_model(df)
    print("\nEnter patient data for prediction:")
    # Example: [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age]
    example_input = [2, 145, 70, 25, 80, 30.5, 0.5, 38]
    print(f"\nUsing sample data: {example_input}")
    predict_diabetes(avg_d, avg_nd, example_input)

if __name__ == "__main__":
    main()
