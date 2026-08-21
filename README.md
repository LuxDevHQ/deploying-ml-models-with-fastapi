# Deploying Machine Learning Models with FastAPI

This repository is a **LuxDevHQ hands-on workshop** demonstrating how trained machine learning models move from exploratory Jupyter notebooks into reusable model artifacts and, in the next stage, APIs.

## Projects

### 1. Iris Flower Classification

A beginner-friendly multiclass classification example that predicts flower species from sepal and petal measurements.

### 2. Smartphone Usage and Addiction Prediction

A binary classification project that predicts smartphone-addiction risk from user behavior and wellbeing features, while excluding identifiers and a leakage-prone post-assessment category.

### 3. Telco Customer Churn

A binary classification project that predicts whether a telecommunications customer is likely to churn from account, service, contract, and billing information.

## Overall Learning Flow

```text
Dataset
   ↓
Jupyter Notebook
   ↓
Data Preparation
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Scikit-learn Pipeline
   ↓
Joblib Model
   ↓
FastAPI
   ↓
REST API
   ↓
Frontend / Mobile App / Dashboard
```

The current stage covers everything through the Joblib artifact: understanding data, leakage-safe preparation, comparing classifiers, choosing a model, and saving preprocessing plus prediction logic as one pipeline. It does **not** implement FastAPI or a frontend. The next stage will expose these prepared models through FastAPI.

## Repository Structure

```text
deploying-ml-models-with-fastapi/
│
├── Iris Flower Classification/
│   ├── Iris.csv
│   ├── model_training.ipynb
│   ├── models/
│   │   └── iris_model.joblib
│   └── README.md
│
├── Smartphone Usage and Addiction Prediction/
│   ├── Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv
│   ├── model_training.ipynb
│   ├── models/
│   │   └── smartphone_addiction_model.joblib
│   └── README.md
│
├── Telco Customer Churn/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── model_training.ipynb
│   ├── models/
│   │   └── churn_model.joblib
│   └── README.md
│
├── requirements.txt
└── README.md
```

## Run the Notebooks

Create an environment, install the dependencies, launch Jupyter, then run each notebook from its own project directory so its relative dataset and `models/` paths resolve naturally.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Each notebook trains Logistic Regression and Random Forest pipelines, compares held-out metrics, serializes the macro-F1 winner, reloads it, and verifies a prediction on a new observation.

---

# From Trained Models to APIs: A Beginner's FastAPI Guide

> **Class goal:** start with the meaning of an application and finish able to expose the saved Iris, smartphone-addiction-risk, and Telco churn pipelines to other applications. Read the sections in order; later examples build on earlier ideas.

## API Tutorial Contents

1. [Why are we learning APIs?](#why-are-we-learning-apis)
2. [Applications, frontend, and backend](#applications-frontend-and-backend)
3. [Clients, servers, and APIs](#clients-servers-and-apis)
4. [HTTP, URLs, localhost, and ports](#http-urls-localhost-and-ports)
5. [Requests, responses, methods, and endpoints](#requests-responses-methods-and-endpoints)
6. [Parameters, request bodies, JSON, and headers](#parameters-request-bodies-json-and-headers)
7. [Status codes and REST](#status-codes-and-rest)
8. [Our first FastAPI application](#our-first-fastapi-application)
9. [Swagger, GET, and POST](#swagger-get-and-post)
10. [Pydantic, validation, response models, and errors](#pydantic-validation-response-models-and-errors)
11. [Testing APIs](#testing-apis)
12. [Organizing a larger project](#organizing-a-larger-project)
13. [Connecting the saved ML models](#connecting-the-saved-ml-models)
14. [Frontend integration and CORS](#frontend-integration-and-cors)
15. [Development, production, and troubleshooting](#development-production-and-troubleshooting)
16. [Practice exercises and knowledge check](#practice-exercises-and-knowledge-check)
17. [FastAPI Quick Reference](#fastapi-quick-reference)
18. [Final architecture and takeaways](#final-architecture-and-takeaways)

## Why are we learning APIs?

We have already trained models for **Iris Flower Classification**, **Smartphone Usage and Addiction Prediction**, and **Telco Customer Churn**. In a notebook, making a prediction can be as simple as:

```python
prediction = model.predict(new_data)
```

That works for the data scientist sitting inside the notebook. A website, mobile application, dashboard, or another company's system cannot conveniently open our notebook, find the correct cell, and execute it. It should not need our training code or unrestricted access to our files either.

We need a stable **communication layer**:

```text
Machine Learning Model
        ↓
       API
        ↓
Other Applications
```

The other application sends input in an agreed format. The API checks it, calls the saved model, and returns the result. This turns a local model artifact into reusable functionality.

### What is an application?

An **application** is software created to perform useful tasks. Familiar examples include a website, a mobile or banking app, an e-commerce application, a Power BI dashboard, and a Python application. Applications often cooperate rather than doing everything themselves:

```text
Mobile Banking App
        ↓
Bank Backend
        ↓
Database
```

The mobile app displays buttons and balances; the backend applies banking rules; the database stores accounts and transactions.

## Applications, frontend, and backend

### Frontend

The **frontend** is the part a user sees and interacts with: buttons, forms, text, charts, input fields, and pages. It may be built with HTML, CSS, JavaScript, React, or Next.js. We do not need to learn frontend development deeply in this workshop.

### Backend

The **backend** runs behind the interface. It can handle authentication, database operations, business rules, payments, and machine learning predictions. For this workshop:

```text
FastAPI = Backend

USER
 │
 ▼
FRONTEND
 │
 ▼
BACKEND
 │
 ▼
MACHINE LEARNING MODEL
```

The frontend gathers an observation; the backend validates it and safely coordinates the prediction.

## Clients, servers, and APIs

### Client and server

A **client** sends a request. A browser, mobile app, Python script, Power BI dashboard, or another backend can be a client. A **server** receives the request, processes it, and returns a response.

```text
CLIENT
   │
   │ Request
   ▼
SERVER
   │
   │ Response
   ▼
CLIENT
```

These are roles, not permanently different kinds of computers. Your laptop's browser can be a client while a FastAPI process on the same laptop is the server. A backend can be a server for a mobile app and then become a client when it calls a payment service.

### What is an API?

**API** means **Application Programming Interface**. In beginner-friendly terms, an API is an agreed way for one piece of software to request data or an action from another. It defines what can be requested, what input is required, and what response to expect.

Think of a restaurant:

```text
CUSTOMER                 CLIENT
   │                        │
   ▼                        ▼
WAITER                    API
   │                        │
   ▼                        ▼
KITCHEN          APPLICATION / MODEL / DATABASE
   │                        │
   ▼                        ▼
WAITER                    API
   │                        │
   ▼                        ▼
CUSTOMER                 CLIENT
```

The customer orders through the waiter rather than entering the kitchen. Likewise, another application communicates through the API instead of directly accessing our model's internal code.

### Why do APIs exist?

APIs support application-to-application communication, separate frontend from backend, expose functionality through controlled operations, integrate different technologies, reuse business logic, connect mobile apps and dashboards, and expose ML predictions.

```text
Weather Website       E-commerce Website        Website
      ↓                       ↓                     ↓
Weather API              Payment API         POST /predict
      ↓                       ↓                     ↓
Weather Data          Payment Provider          FastAPI
                                                    ↓
                                                 ML Model
```

A JavaScript website can call a Python API without understanding Python. Multiple clients can reuse the same prediction rules.

## HTTP, URLs, localhost, and ports

### What is HTTP?

**HTTP** means **Hypertext Transfer Protocol**. A protocol is a set of communication rules. HTTP defines a common way for applications to communicate over the web:

```text
Client sends HTTP Request
Server sends HTTP Response
```

We only need the practical rules—not advanced networking—to build this API.

### Reading a URL

Consider:

```text
http://127.0.0.1:8000/predict
```

| Part | Meaning |
| --- | --- |
| `http://` | Protocol used for communication. |
| `127.0.0.1` | Loopback address: this local computer. |
| `8000` | Port on which the server is listening. |
| `/predict` | Path to a particular API operation. |

`localhost` is a friendly name for the local computer. During development, `http://localhost:8000` and `http://127.0.0.1:8000` usually reach the same machine. They do **not** make your API publicly available on the internet.

### What is a port?

Imagine a computer as a building, ports as numbered doors, and applications as services behind those doors:

```text
Computer = Building
Ports    = Doors

FastAPI   → commonly 8000 in our examples
PostgreSQL → commonly 5432
MySQL      → commonly 3306
```

The host identifies the computer; the port identifies which service on it should receive the request. A port is not permanently reserved for one technology, and only one process can normally listen on the same host/port combination at a time.

## Requests, responses, methods, and endpoints

### HTTP request

An HTTP request commonly contains:

```text
Method   → requested kind of action
URL      → destination
Headers  → metadata about the request
Body     → optional data sent to the server
```

Example:

```http
POST /predict HTTP/1.1
Content-Type: application/json

{
  "age": 24,
  "screen_time": 9.5
}
```

`POST` is the method, `/predict` is the path, `Content-Type` describes the body, and the JSON body contains the observation. (The later real smartphone schema uses its exact trained feature names.)

### HTTP response

A response commonly contains a **status code**, **headers**, and a **body**:

```http
HTTP/1.1 200 OK
Content-Type: application/json

{
  "prediction": "Addicted"
}
```

`200` reports success, a header describes the returned format, and the body holds the result.

```text
CLIENT                           SERVER

POST /predict                    FastAPI
{"age": 24,                         ↓
 "screen_time": 9.5}              Model
        ─────────────────────────►

200 OK
{"prediction": "Addicted"}
        ◄─────────────────────────
```

### HTTP methods

| Method | Purpose | Example |
| --- | --- | --- |
| `GET` | Retrieve information | `/students` |
| `POST` | Send/create information | `/students` |
| `PUT` | Replace an existing resource | `/students/10` |
| `PATCH` | Partially update a resource | `/students/10` |
| `DELETE` | Delete a resource | `/students/10` |

`GET /students` asks for students. `POST /students` sends a new student. `PUT` usually supplies a full replacement, `PATCH` supplies selected changes, and `DELETE` removes a resource. This workshop mainly uses **GET** for information/health checks and **POST** for structured prediction inputs. HTTP does not enforce business meaning by itself; our API code does.

### What is an endpoint?

An **endpoint** is a specific API location and HTTP method that performs an operation. The method matters: `GET /predict` and `POST /predict` are not the same operation.

```text
Machine Learning API
│
├── GET  /
├── GET  /health
├── GET  /model-info
└── POST /predict
```

## Parameters, request bodies, JSON, and headers

### Path parameters

A path parameter is a changing value inside the URL path:

```python
@app.get("/students/{student_id}")
def get_student(student_id: int):
    return {"student_id": student_id}
```

`/students/1`, `/students/20`, and `/students/500` run the same function with different `student_id` values. `{student_id}` is a placeholder. The `int` hint lets FastAPI validate and convert it.

### Query parameters

Query parameters follow `?`; additional ones are joined by `&`:

```text
/search?name=Brigid
/products?category=laptop&limit=10
```

```python
@app.get("/search")
def search(name: str):
    return {"searching_for": name}
```

Compare their common uses:

```text
Path parameter:  /students/10          identifies student 10
Query parameter: /students?name=John   filters/searches students
```

### Request body

Large or structured input is commonly placed in the body rather than the URL:

```http
POST /students
```

```json
{
  "name": "Brigid",
  "course": "Data Science"
}
```

ML input follows the same pattern:

```http
POST /predict
```

```json
{
  "age": 25,
  "screen_time": 8.4,
  "sleep_hours": 6
}
```

That small body illustrates the idea only; a production endpoint must send every field its trained pipeline requires.

### JSON from absolute basics

**JSON** means **JavaScript Object Notation**. It is a text format used to exchange structured data. A JSON **object** is enclosed by `{}` and contains key/value pairs. Keys are double-quoted strings. Values can be strings, numbers, booleans, `null`, arrays, or nested objects.

```json
{
  "name": "Brigid",
  "age": 25,
  "student": true,
  "skills": ["Python", "SQL", "Power BI"],
  "address": {
    "city": "Nairobi"
  }
}
```

An **array** uses `[]`; a nested object is simply an object inside another. The similar Python dictionary is:

```python
person = {
    "name": "Brigid",
    "age": 25,
    "student": True,
    "skills": ["Python", "SQL", "Power BI"],
    "address": {"city": "Nairobi"},
}
```

Important differences include JSON `true` versus Python `True`, JSON `false` versus Python `False`, and JSON `null` versus Python `None`. JSON requires double quotes around keys and strings; it is data, not executable Python.

### Headers

Headers are request or response metadata. For example:

```text
Content-Type: application/json
```

This tells the server, “The body I am sending contains JSON.” Common headers include:

| Header | Simple purpose |
| --- | --- |
| `Content-Type` | Format of the body being sent. |
| `Accept` | Format the client would like back. |
| `Authorization` | Credentials/token used to prove access. |

Authentication is important in real systems but is outside this beginner example.

## Status codes and REST

### HTTP status codes

Status codes summarize the outcome:

```text
2xx → Success
4xx → Client-side request problem
5xx → Server-side problem
```

| Code | Meaning | Beginner example |
| --- | --- | --- |
| `200 OK` | Successful request | Prediction returned. |
| `201 Created` | Resource created | New student stored. |
| `400 Bad Request` | Request is invalid for an application rule | Student ID is zero. |
| `401 Unauthorized` | Valid authentication is missing | No API token supplied. |
| `403 Forbidden` | Identity is known but access is refused | User lacks permission. |
| `404 Not Found` | URL does not match a resource/route | Requested `/heath` instead of `/health`. |
| `405 Method Not Allowed` | Path exists, method is wrong | Sent `GET /predict` when only `POST /predict` exists. |
| `422 Unprocessable Entity` | Input did not match the expected schema | `age` could not be validated as an integer. |
| `500 Internal Server Error` | Code failed inside the server | Model file/code raised an unexpected error. |

Read the response body because it often contains a useful `detail`. Fix 404 by checking the URL, 405 by checking the HTTP method, and 422 by comparing JSON with the documented schema. A 500 should be investigated in server logs; do not reveal sensitive internals to clients.

### What is REST?

**REST** means **Representational State Transfer**. REST has deeper architectural constraints, but at this stage remember that REST-style APIs commonly use HTTP, expose resource-oriented endpoints, use HTTP methods, exchange JSON, and communicate outcomes with status codes. We are building REST APIs with FastAPI.

## Our first FastAPI application

### Install FastAPI in an isolated environment

From a new project directory, create a virtual environment so this project's packages do not conflict with other Python projects:

```bash
python -m venv venv
```

Activate it using the command for your shell:

```powershell
# Windows PowerShell
venv\Scripts\Activate.ps1
```

```bash
# Windows Git Bash
source venv/Scripts/activate
```

```bash
# macOS/Linux
source venv/bin/activate
```

Then install the framework and server:

```bash
python -m pip install fastapi uvicorn
```

FastAPI defines routes, validation, and responses. Uvicorn serves that application over HTTP.

### Create the smallest project

```text
first-api/
│
└── main.py
```

Put this in `main.py`:

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def home():
    return {"message": "Hello LuxDevHQ"}
```

Line by line:

1. `from fastapi import FastAPI` imports the application class.
2. `app = FastAPI()` creates our API application object.
3. `@app.get("/")` registers a GET endpoint at the root path `/`.
4. `def home():` defines the Python function FastAPI runs for that request.
5. `return {...}` returns a Python dictionary; FastAPI serializes it to JSON.

### What is a decorator?

A decorator is the line beginning with `@`. For now, think of it as a label that connects an HTTP request to a function—no advanced metaprogramming knowledge is needed.

```python
@app.get("/hello")
def hello():
    return {"message": "Hello"}
```

```text
GET /hello
     ↓
hello()
     ↓
JSON response
```

### Run FastAPI

From the directory containing `main.py`, run:

```bash
uvicorn main:app --reload
```

Each piece matters:

| Piece | Meaning |
| --- | --- |
| `uvicorn` | The ASGI web server executable. ASGI is the Python interface through which this server runs the app. |
| `main` | Import module—the file `main.py` without `.py`. |
| `:` | Separates module name from object name. |
| `app` | The variable created by `app = FastAPI()`. |
| `--reload` | Restarts after code changes; useful only during development. |

Open `http://127.0.0.1:8000`. Expected JSON:

```json
{
  "message": "Hello LuxDevHQ"
}
```

### FastAPI is not Uvicorn

```text
FASTAPI
Defines the API
     ↓
UVICORN
Runs it as a server
     ↓
HTTP
     ↓
CLIENT
```

FastAPI supplies application behavior; Uvicorn listens for traffic and invokes it. We need both roles.

## Swagger, GET, and POST

### Automatic documentation

Visit `http://127.0.0.1:8000/docs`. FastAPI generates **Swagger UI**, interactive documentation based on routes and type hints. For each endpoint:

1. Expand it.
2. Click **Try it out**.
3. Enter path/query/body data.
4. Click **Execute**.
5. Inspect the generated request.
6. Inspect the response body.
7. Inspect the status code.

Read-only alternative documentation is at `http://127.0.0.1:8000/redoc`. Documentation helps us explore an API, but it does not replace tests or security.

### Multiple GET endpoints

Add these to `main.py` (keep only one definition of `/`):

```python
@app.get("/")
def home():
    return {"message": "Welcome to LuxDevHQ"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/about")
def about():
    return {"workshop": "Deploying ML Models with FastAPI"}
```

Test `/`, `/health`, and `/about` in a browser or Swagger. A health endpoint gives people and monitoring systems a simple way to check that the process answers.

### First POST endpoint

Before adding ML, learn POST with ordinary student data. Add the import and schema:

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Student(BaseModel):
    name: str
    age: int
    course: str


@app.post("/students")
def create_student(student: Student):
    return {
        "message": "Student received",
        "student": student,
    }
```

Send in Swagger:

```json
{
  "name": "Brigid",
  "age": 25,
  "course": "Data Science"
}
```

The client converts data to JSON and sends POST; Uvicorn receives it; FastAPI selects `/students`; Pydantic validates it as `Student`; the function runs; FastAPI converts the returned value into a JSON response.

## Pydantic, validation, response models, and errors

### Pydantic from scratch

Pydantic validates data entering our Python application. In:

```python
class Student(BaseModel):
    name: str
    age: int
```

`BaseModel` makes this a data schema, `name: str` says name must be a string, and `age: int` says age must be an integer. Try deliberately invalid JSON:

```json
{
  "name": "Brigid",
  "age": "not-an-age"
}
```

FastAPI returns a **422** validation response before `create_student()` runs. Its detail identifies the bad location, expected type, and received input. This protects later logic from malformed data.

### Field validation

Types alone do not express every business rule:

```python
from pydantic import BaseModel, Field


class Student(BaseModel):
    name: str
    age: int = Field(gt=0, le=120)
```

`gt=0` means greater than zero; `le=120` means less than or equal to 120. Age 25 passes, while 0 and 121 produce 422 responses. Validation rules should reflect the meaning and training domain of each feature.

### Response models

We can define the expected output as well as the input:

```python
class StudentResponse(BaseModel):
    message: str
    student_name: str


@app.post("/students", response_model=StudentResponse)
def create_student(student: Student):
    return {
        "message": "Student received",
        "student_name": student.name,
    }
```

A response model documents and validates a predictable client contract and can filter accidental extra fields. Do not return secrets just because a response model may filter them; construct safe responses deliberately.

### Understandable error handling

Use `HTTPException` for an expected request problem:

```python
from fastapi import HTTPException


@app.get("/students/{student_id}")
def get_student(student_id: int):
    if student_id <= 0:
        raise HTTPException(
            status_code=400,
            detail="Student ID must be greater than zero",
        )

    return {"student_id": student_id}
```

`/students/7` returns 200; `/students/0` returns 400 and a clear message. Use exceptions for errors, rather than returning an error-shaped dictionary with a misleading 200. Unexpected errors should be logged server-side and normally remain 500 responses.

## Testing APIs

### Swagger class checklist

With the combined beginner app running, test:

| Endpoint | Correct test | Incorrect test and lesson |
| --- | --- | --- |
| `GET /` | Expect welcome message | Misspell path to observe 404. |
| `GET /health` | Expect `healthy` | POST to it to observe 405. |
| `GET /about` | Expect workshop name | Inspect response headers. |
| `GET /students/{student_id}` | Try `10` | Try `0` for 400 and text for 422. |
| `POST /students` | Send valid student JSON | Send invalid age for 422. |

Test success and failure paths. A test is more useful when it checks the status code **and** body.

### cURL

cURL is a command-line HTTP client. GET:

```bash
curl http://127.0.0.1:8000/health
```

POST on macOS, Linux, or Git Bash:

```bash
curl -X POST \
  "http://127.0.0.1:8000/students" \
  -H "Content-Type: application/json" \
  -d '{"name":"Brigid","age":25,"course":"Data Science"}'
```

`-X POST` selects the method, `-H` adds a header, and `-d` sends the body. In Windows PowerShell, line continuation and quoting differ; use `curl.exe` on one line:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/students" -H "Content-Type: application/json" -d '{"name":"Brigid","age":25,"course":"Data Science"}'
```

PowerShell's native alternative is `Invoke-RestMethod` with a JSON body.

### Python requests

Install the client library with `python -m pip install requests`, then GET:

```python
import requests

url = "http://127.0.0.1:8000/health"
response = requests.get(url, timeout=10)

print(response.status_code)
print(response.json())
```

POST:

```python
import requests

url = "http://127.0.0.1:8000/students"
data = {
    "name": "Brigid",
    "age": 25,
    "course": "Data Science",
}

response = requests.post(url, json=data, timeout=10)

print(response.status_code)
print(response.json())
```

`requests.get()` sends GET; `requests.post()` sends POST. The `json=data` argument serializes the dictionary and sets the JSON content type. `response.status_code` is the numeric outcome; `response.json()` parses a JSON response back into Python data. A timeout prevents waiting forever.

## Organizing a larger project

First learn everything together in `main.py`; organize it only after the request flow makes sense. A larger application might become:

```text
app/
│
├── __init__.py      # marks a conventional Python package
├── main.py          # creates FastAPI and connects routes
├── schemas.py       # Pydantic request/response models
├── routes.py        # endpoint functions
├── model_loader.py  # loads and exposes saved pipeline
└── prediction.py    # input conversion and inference logic
```

Run that layout from the project root with `uvicorn app.main:app --reload`. Keep responsibilities clear without creating complexity merely for its own sake:

```text
Learn everything together first.
Organize after understanding.
```

## Connecting the saved ML models

Only now do we add inference. `joblib` restores a Python object saved by the notebooks:

```python
import joblib

model = joblib.load("models/model.joblib")
```

Load trusted artifacts only: joblib/pickle-style files can execute code while loading. The relative path is resolved from the process's current working directory, not automatically from the Python file.

### Training versus inference

```text
TRAINING                         INFERENCE

Historical Data                 New Observation
      ↓                               ↓
Model Training                  Saved Model
      ↓                               ↓
Learn Patterns                  Prediction
      ↓
Saved Model
```

Training fits preprocessing and model parameters using historical labeled data; it can be slow and happens deliberately. **Inference** applies the already-fitted pipeline to new observations. FastAPI performs inference. It should **not retrain for every `/predict` request**: doing so is slow, inconsistent, wasteful, and could leak or corrupt data. Load the artifact once when the application starts, then reuse it.

### First ML API: the actual Iris pipeline

The saved Iris pipeline expects the notebook's exact case-sensitive columns: `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, and `PetalWidthCm`. We can keep beginner-friendly JSON names while explicitly mapping them to those trained names.

```text
Flower Measurements
        ↓ JSON
POST /predict
        ↓
Pydantic validation
        ↓
Saved Iris Pipeline
        ↓
Prediction
        ↓ JSON
```

Create `main.py` **inside `Iris Flower Classification/`** so the documented relative model path works:

```python
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Iris Prediction API")
model = joblib.load("models/iris_model.joblib")


class IrisInput(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(data: IrisInput):
    values = data.model_dump()
    input_data = pd.DataFrame(
        [{
            "SepalLengthCm": values["sepal_length"],
            "SepalWidthCm": values["sepal_width"],
            "PetalLengthCm": values["petal_length"],
            "PetalWidthCm": values["petal_width"],
        }]
    )
    prediction = model.predict(input_data)
    return {"prediction": str(prediction[0])}
```

`joblib.load()` restores the fitted preprocessing/model pipeline once. `IrisInput` defines valid JSON. `data.model_dump()` makes a dictionary (Pydantic v2). `pd.DataFrame([...])` creates one row with the exact trained feature names and order. `model.predict()` runs preprocessing and classification. `[0]` selects the first—and only—row's answer; `str()` makes its JSON representation predictable.

Run from that project directory:

```bash
uvicorn main:app --reload
```

Try this in Swagger:

```json
{
  "sepal_length": 5.9,
  "sepal_width": 3.0,
  "petal_length": 5.1,
  "petal_width": 1.8
}
```

The schema names deliberately differ from the artifact only because the endpoint maps them explicitly. An equally valid design uses the original names directly. Never silently rename or omit model features.

### Complete `/predict` request lifecycle

1. The client creates a new observation.
2. The client converts it to JSON.
3. The client sends a POST request.
4. Uvicorn receives the HTTP traffic.
5. FastAPI routes it to `/predict`.
6. Pydantic validates the JSON.
7. FastAPI gives validated data to `predict()`.
8. Our code converts it to the exact format expected by the pipeline.
9. The pipeline's preprocessing transforms the data.
10. The trained classifier performs inference.
11. The model returns a prediction.
12. Python prepares a response dictionary.
13. FastAPI serializes it into JSON.
14. Uvicorn returns the HTTP response.
15. The client receives and uses the prediction.

### The same pattern for all three projects

```text
Different Data + Different Features + Different Models
                         BUT
                  Same API Pattern

LOAD → VALIDATE → TRANSFORM → PREDICT → RETURN
```

Each API schema must reflect the artifact that it serves. Do not assume one project's fields fit another.

#### Smartphone addiction-risk API: actual fields

The pipeline excludes identifiers (`transaction_id`, `user_id`), the target (`addicted_label`), and leakage-prone `addiction_level`. Its actual inputs are:

```text
age, gender, daily_screen_time_hours, social_media_hours,
gaming_hours, work_study_hours, sleep_hours, notifications_per_day,
app_opens_per_day, weekend_screen_time, stress_level,
academic_work_impact
```

A complete request matching the notebook's sample observation is:

```json
{
  "age": 24,
  "gender": "Female",
  "daily_screen_time_hours": 8.2,
  "social_media_hours": 4.1,
  "gaming_hours": 1.3,
  "work_study_hours": 5.0,
  "sleep_hours": 5.8,
  "notifications_per_day": 210,
  "app_opens_per_day": 130,
  "weekend_screen_time": 9.0,
  "stress_level": "High",
  "academic_work_impact": "Yes"
}
```

One matching schema is:

```python
class SmartphoneInput(BaseModel):
    age: int = Field(gt=0)
    gender: str
    daily_screen_time_hours: float = Field(ge=0)
    social_media_hours: float = Field(ge=0)
    gaming_hours: float = Field(ge=0)
    work_study_hours: float = Field(ge=0)
    sleep_hours: float = Field(ge=0)
    notifications_per_day: int = Field(ge=0)
    app_opens_per_day: int = Field(ge=0)
    weekend_screen_time: float = Field(ge=0)
    stress_level: str
    academic_work_impact: str


@app.post("/predict")
def predict(data: SmartphoneInput):
    input_data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_data)[0]
    return {"prediction": str(prediction)}
```

Run this version from `Smartphone Usage and Addiction Prediction/` and load `models/smartphone_addiction_model.joblib`. Category spelling should match training data. This output is a statistical prediction from this dataset—not a medical diagnosis—and must not replace evaluation by a qualified health professional.

#### Telco churn API: actual fields

The churn pipeline excludes `customerID` and target `Churn`. It expects all 19 remaining fields:

```python
class ChurnInput(BaseModel):
    gender: str
    SeniorCitizen: str
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
```

The unusual capital letters are intentional: they exactly match the trained DataFrame columns. Example request:

```json
{
  "gender": "Female",
  "SeniorCitizen": "No",
  "Partner": "No",
  "Dependents": "No",
  "tenure": 3,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.5,
  "TotalCharges": 286.5
}
```

```text
Customer Data → FastAPI → Churn Pipeline → Churn Prediction
```

Load `models/churn_model.joblib` from `Telco Customer Churn/`, convert with `pd.DataFrame([data.model_dump()])`, predict, and return a JSON-safe string exactly as in the smartphone pattern.

### Prediction probability

Both classifiers saved by these notebooks support probability estimates. A typical addition is:

```python
probabilities = model.predict_proba(input_data)[0]
classes = model.classes_
probability_by_class = {
    str(label): float(probability)
    for label, probability in zip(classes, probabilities)
}
```

`predict_proba()` estimates a probability for each known class; pairing it with `model.classes_` prevents guessing which array position means which label. Convert NumPy values to normal Python `float` values for JSON. A probability is model confidence under its learned data and assumptions—not a guarantee, causal conclusion, or promise that the event will happen. Check calibration and monitor real-world performance before making high-impact decisions.

## Frontend integration and CORS

### Calling FastAPI from a frontend

```text
HTML FORM
    ↓
JavaScript fetch()
    ↓
POST /predict
    ↓
FastAPI → ML Model
    ↓
JSON
    ↓
JavaScript
    ↓
Display Prediction
```

A small Iris client call could be:

```javascript
const response = await fetch("http://127.0.0.1:8000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    sepal_length: 5.9,
    sepal_width: 3.0,
    petal_length: 5.1,
    petal_width: 1.8
  })
});

if (!response.ok) {
  throw new Error(`API returned ${response.status}`);
}

const result = await response.json();
console.log(result.prediction);
```

The frontend remains responsible for display; FastAPI remains responsible for validation and inference.

### CORS

Browsers enforce cross-origin restrictions. An **origin** combines scheme, host, and port, so `http://localhost:3000` and `http://localhost:8000` are different origins. If a trusted frontend needs the API, configure Cross-Origin Resource Sharing (CORS):

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)
```

During development, list the frontend's exact origin. In production, list only approved HTTPS origins and only required methods/headers. Do not recommend `allow_origins=["*"]` as a convenient production default, especially with credentials. CORS is a browser policy, not authentication or authorization.

## Development, production, and troubleshooting

### Development versus production

```bash
uvicorn main:app --reload
```

is a development command. Reloading watches files and restarts frequently; it is not a production deployment strategy. A production plan should consider:

- a supervised deployment server/process and an appropriate number of workers;
- Docker for reproducible packaging;
- environment variables or a secrets manager for configuration—never committed secrets;
- HTTPS for encrypted traffic;
- structured logging and safe error messages;
- health checks, monitoring, alerts, and model/data-drift monitoring;
- authentication, authorization, and API keys where appropriate;
- rate limiting and request-size limits;
- model/data versioning and a rollback plan;
- cloud deployment suited to the team and model size;
- CI/CD that tests before controlled releases.

Deployment does not make a model trustworthy by itself. Validate performance, privacy, fairness, security, latency, and intended use.

### Common beginner errors

| Error | Likely cause | How to fix it |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'fastapi'` | Wrong environment or dependencies missing. | Activate the intended virtual environment; run `python -m pip install fastapi uvicorn`; confirm `python -m pip --version` points there. |
| `uvicorn is not recognized` / command not found | Environment inactive or Uvicorn missing. | Activate it and install Uvicorn, or run `python -m uvicorn main:app --reload`. |
| `404 Not Found` | Wrong URL/path. | Compare host, port, spelling, and path with `/docs`. |
| `405 Method Not Allowed` | Correct path, wrong HTTP method. | Use POST for a POST-only `/predict`; inspect Swagger. |
| `422 Unprocessable Entity` | JSON does not match the Pydantic schema. | Read `detail`; fix missing fields, names, types, or constraints; send valid JSON with the correct content type. |
| `500 Internal Server Error` | Unexpected server-side failure. | Read the Uvicorn traceback/log, reproduce safely, fix code/model/input conversion, and return no sensitive details. |
| `Address already in use` | Another process already owns port 8000. | Stop that process or use `uvicorn main:app --reload --port 8001`. |
| Model file not found | Wrong working directory/path or notebook has not generated it. | Verify the artifact exists, run from its project folder, or build a robust absolute path from `__file__`. Run training if needed. |
| Feature names mismatch | DataFrame columns differ from training. | Use every actual field with exact case/spelling and explicit mapping; compare with the notebook's `X.columns`. |

Also check that `main:app` matches the actual filename and FastAPI variable. When code changes seem ignored, confirm the correct process and port are running.

## Practice exercises and knowledge check

### Mini practice exercises

1. **Hello:** create `GET /hello` returning `{"message": "Hello LuxDevHQ"}`.
2. **Path:** create `GET /student/{name}` and return the supplied name.
3. **Query:** create `GET /course?name=FastAPI` and return the course name.
4. **Schema:** create a Pydantic `Student` with a non-empty name, positive age, and course.
5. **POST:** create `POST /student` that accepts and returns a validated student.
6. **Validation:** deliberately send a word for age; explain every part of the 422 response.
7. **Load:** from an ML project directory, load its joblib pipeline once and print its type.
8. **Predict:** create `POST /predict` for Iris using its exact four trained columns.
9. **Swagger:** test valid, missing-field, wrong-type, 404, and 405 cases in `/docs`.
10. **Python client:** call `/predict` with `requests.post(..., json=data)`, then check the status before reading the prediction.

Suggested stretch: add `GET /model-info` without retraining and a response model for `/predict`.

### Knowledge check with instructor answers

#### What is an API?

An API is an agreed interface through which software requests data or functionality from other software. It hides internal implementation while documenting allowed inputs and outputs.

#### What is the difference between client and server?

The client initiates a request. The server listens, processes that request, and returns a response. These are situational roles; one machine or application can perform both roles.

#### What is HTTP?

HTTP is the communication protocol—the shared rules and message structure—used by clients and servers on the web.

#### What does GET do?

GET retrieves a representation or information and should not be used to send a structured prediction body or intentionally change server state.

#### What does POST do?

POST submits data for the server to process, commonly to create something or run an operation such as inference.

#### What is an endpoint?

An endpoint is one method/path operation in an API, such as `GET /health` or `POST /predict`.

#### What is JSON?

JSON is a text format for exchanging structured values—objects, arrays, strings, numbers, booleans, and null—between applications.

#### What is the difference between a path parameter and query parameter?

A path parameter appears within the path, such as the `10` in `/students/10`, and commonly identifies a resource. A query parameter follows `?`, such as `name=John` in `/students?name=John`, and commonly filters or modifies a request.

#### What is Pydantic?

Pydantic turns Python type annotations and constraints into data validation and schemas. FastAPI uses those schemas to check request input and build documentation.

#### What does HTTP 422 mean here?

FastAPI understood the request format but its values did not satisfy the expected schema—for example, a required field was absent or an integer field received non-numeric text.

#### What does Uvicorn do?

Uvicorn is the ASGI server: it listens for HTTP traffic and runs the FastAPI application.

#### What does FastAPI do?

FastAPI is the Python web framework that defines routes, invokes endpoint functions, integrates validation, serializes responses, and generates API documentation.

#### Why do we save ML models?

Saving preserves fitted preprocessing and learned model parameters so another process can perform consistent inference without repeating training.

#### What is the difference between training and inference?

Training learns from historical labeled data and produces a fitted artifact. Inference loads that artifact and applies it to a new observation to produce a prediction.

#### Why do we not train every time `/predict` is called?

Retraining per request is slow, expensive, inconsistent, and unnecessary. The API should load a deliberately trained/versioned artifact and reuse it for inference.

#### Is FastAPI the machine learning model?

No. FastAPI is the communication/web layer. The scikit-learn pipeline is the ML object. FastAPI validates input, calls that object, and returns its output.

## FastAPI Quick Reference

Create the application:

```python
from fastapi import FastAPI

app = FastAPI()
```

GET:

```python
@app.get("/")
def home():
    return {"message": "Hello"}
```

Path parameter:

```python
@app.get("/users/{user_id}")
def user(user_id: int):
    return {"user_id": user_id}
```

Query parameter:

```python
@app.get("/search")
def search(name: str):
    return {"name": name}
```

Pydantic:

```python
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int
```

POST:

```python
@app.post("/users")
def create_user(user: User):
    return user
```

Run:

```bash
uvicorn main:app --reload
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

## Final architecture and takeaways

```text
                    USER
                      │
                      ▼
                  FRONTEND
                      │
                HTTP REQUEST
                      │
                      ▼
                   UVICORN
                      │
                      ▼
                   FASTAPI
                      │
                 PYDANTIC
                 VALIDATION
                      │
                      ▼
              INPUT CONVERSION
                      │
                      ▼
             SCIKIT-LEARN PIPELINE
                      │
             ┌────────┴────────┐
             │                 │
       PREPROCESSING        MODEL
             │                 │
             └────────┬────────┘
                      │
                      ▼
                  PREDICTION
                      │
                      ▼
               FASTAPI RESPONSE
                      │
                    JSON
                      │
                      ▼
                   CLIENT
```

Remember:

```text
API       = communication interface
HTTP      = communication protocol
Endpoint  = API method/path location
GET       = retrieve
POST      = send data for processing
JSON      = common structured-data format
Pydantic  = input/output validation and schemas
FastAPI   = Python API framework
Uvicorn   = server that runs the FastAPI app
Swagger   = interactive API documentation
Joblib    = saves and loads trusted trained Python ML objects
/predict  = endpoint exposing model inference
```

The full deployment learning loop is:

```text
TRAIN
  ↓
SAVE
  ↓
LOAD
  ↓
VALIDATE
  ↓
PREDICT
  ↓
RESPOND
```

An API does not improve the model; it makes a validated, versioned model accessible. A responsible deployment also monitors correctness, performance, security, privacy, and how people use its predictions.
