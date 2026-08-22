from fastapi import FastAPI 

app = FastAPI()

@app.get("/")
def index(): 
    return "Hello world from homepage"

@app.get("/contact")
def contact(): 
    return {"Message" : "This is the contact page how may we be o f help"}