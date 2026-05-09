import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_marks.csv")

# Input and output
X = data[['Hours_Studied']]
y = data['Marks']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
prediction = model.predict(X_test)

# Print prediction
print("Predicted Marks:", prediction)

# Graph
plt.scatter(X, y)
plt.plot(X_test, prediction)
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.show()