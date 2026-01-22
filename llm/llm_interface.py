import requests
import json

GEMINI_API_KEY = "AIzaSyB6tpjsbDsdT4HLV5YhfOkOcqJwgFBcxlI"

GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-1.5-flash:generateContent"
)

def call_llm(training_summary):
    prompt = f"""
Suggest better hyperparameters for a BiLSTM model based on the following training results:
{training_summary}
Return ONLY in this JSON format:
{{"units": [64, 128], "dropout": [0.2, 0.3]}}
"""

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.5,
            "maxOutputTokens": 50
        }
    }

    response = requests.post(
        f"{GEMINI_API_URL}?key={GEMINI_API_KEY}",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload)
    )

    if response.status_code == 200:
        result = response.json()
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    else:
        print("Gemini Error:", response.text)
        return {}
