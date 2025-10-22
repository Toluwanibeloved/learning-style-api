# model_api.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import requests

# Load your saved model
model = joblib.load("random_forest_model.pkl")

# Backend API URL
BACKEND_URL = "https://luminplay-app.onrender.com/children/analyzed-data"

# Create a FastAPI app
app = FastAPI(title="Learning Style Prediction API")

# Define input data format
class ChildData(BaseModel):
    age: int
    grade_level: int
    sex: int
    time_on_visuals: float
    audio_replay_count: int
    drag_and_drop_actions: int
    puzzle_attempts: int
    help_button_clicks: int
    time_to_completion: float
    preferred_instruction_type: int
    task_skips: int
    interaction_rate: float

@app.post("/predict")
def predict(data: ChildData):
    try:
        # Convert input to NumPy array
        features = np.array([[data.age, data.grade_level, data.sex, data.time_on_visuals,
                              data.audio_replay_count, data.drag_and_drop_actions,
                              data.puzzle_attempts, data.help_button_clicks,
                              data.time_to_completion, data.preferred_instruction_type,
                              data.task_skips, data.interaction_rate]])

        # Make prediction
        prediction = model.predict(features)[0]

        # Prepare data to send to backend
        payload = {
            "prediction": int(prediction),
            "input_data": data.dict()
        }

        # Send result to your backend API
        response = requests.post(BACKEND_URL, json=payload)

        return {
            "prediction": int(prediction),
            "backend_status": response.status_code,
            "backend_response": response.text
        }

    except Exception as e:
        return {"error": str(e)}
