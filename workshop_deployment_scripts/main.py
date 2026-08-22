import pandas  
import joblib

from fastapi import FastAPI, Form 
app = FastAPI()


loaded_model = joblib.load("iris_model.joblib")


FEATURES = [ 
    "SepalLengthCm", 
    "SepalWidthCm", 
    "PetalLengthCm",
    "PetalWidthCm"
]

@app.post("/predict")
def predict_flower(
    sepal_length: float = Form(), 
    sepal_width: float = Form(),
    petal_length: float = Form(),
    petal_width: float = Form()
    ): 


    new_flower  = pandas.DataFrame(
        [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
        ]], 
        columns= FEATURES

        )
    prediction2 = loaded_model.predict(new_flower)


    return { 
        "Predicted Flower": int(prediction2[0])

    }

@app.post("/login")
def login(username: str = Form(), 
          password: str = Form()):
    return  {
       "username" :username,
       "password" : password
    }
