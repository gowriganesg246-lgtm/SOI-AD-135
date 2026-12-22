
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Step 1: Create dataset
# Study hours
X = np.array([[1], [2], [3], [4], [5]])

# Student marks
y = np.array([20, 35, 50, 65, 80])

# Step 2: Create Linear Regression model
model = LinearRegression()

# Step 3: Train the model
model.fit(X, y)

# Step 4: Predict marks
hours = np.array([[6]])
prediction = model.predict(hours)

print("Linear Regression Model")
print("-----------------------")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Study Hours:", hours[0][0])
print("Predicted Marks:", prediction[0])

# Step 5: Visualize the result
plt.scatter(X, y, color="blue", label="Actual Data")

plt.plot(X, model.predict(X),
         color="red", label="Regression Line")

plt.xlabel("Study Hours")
plt.ylabel("Student Marks")
plt.title("Linear Regression")
plt.legend()

plt.show()
