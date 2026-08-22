import pandas   

import  joblib 


from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score 
from sklearn.preprocessing import LabelEncoder

data  = pandas.read_csv("Iris.csv")


X = data[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]


y = data["Species"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

flower_name = LabelEncoder()
y_train = flower_name.fit_transform(y_train) 
y_test = flower_name.transform(y_test)

model = LogisticRegression(max_iter=400) 

model.fit(X_train, y_train) 


#One option to get the accuracy of the model is to use the score method of the model object.
#  This method returns the mean accuracy on the given test data and labels.
accuracy = model.score(X_test, y_test) 

print(accuracy) 

predictions = model.predict(X_test) 
accuracy = accuracy_score(y_test, predictions)
print("Accuracy option 2:", accuracy)


joblib.dump(model, "iris_model.joblib")

sepal_length = float(input("Enter sepal length: "))
sepal_width = float(input("Enter sepal width: "))
petal_length = float(input("Enter petal length: "))
petal_width = float(input("Enter petal width: "))

new_flower = pandas.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=X.columns
)

prediction = model.predict(new_flower)

# flower = flower_name.inverse_transform(prediction)

# print("Predicted flower:", flower[0])

#Load our saved model
loaded_model = joblib.load("iris_model.joblib")

prediction2 = loaded_model.predict(new_flower)
flower = flower_name.inverse_transform(prediction2)
print("Predicted flower:", flower[0]) 

