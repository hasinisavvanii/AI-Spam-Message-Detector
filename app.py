
from fastapi import FastAPI
from pydantic import BaseModel
import pickle

app = FastAPI()

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

class MessageInput(BaseModel):
    message: str

@app.get("/")
def home():
    return {"message": "Spam Detector API is running"}

@app.post("/predict")
def predict(data: MessageInput):
    transformed = vectorizer.transform([data.message])
    prediction = model.predict(transformed)[0]

    label = "Spam" if prediction == 1 else "Ham"

    return {"message": data.message, "prediction": label}
