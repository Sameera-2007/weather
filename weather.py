
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Create weather dataset
data = pd.read_csv("temperature.csv")

df = pd.DataFrame(data)

# Step 2: Separate input and output
X = df[['Temperature', 'Humidity']]
y = df['Weather']

# Step 3: Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create Decision Tree Classifier
model = DecisionTreeClassifier(criterion='entropy', random_state=42)

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Predict test data
y_pred = model.predict(X_test)

# Step 7: Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")

# Step 8: Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 9: Predict new weather condition
new_weather = pd.DataFrame({
    'Temperature': [34],
    'Humidity': [75]
})

prediction = model.predict(new_weather)

print("\nPredicted Weather Condition:", prediction[0])
