import google.generativeai as genai
from google.generativeai import types
import json # Import the json module

# Configure API key
# WARNING: Do not hardcode API keys in production code. Use environment variables.
genai.configure(api_key="AIzaSyBOZSTpfwi0D9W1D93rCCBRDphX-BouDeo")

# Use the correct model name (gemini-2.5-pro is appropriate for complex structured output)
model = genai.GenerativeModel("gemini-2.5-pro")

# --- 1. Define the Consistent JSON Schema ---
# This schema defines the structure the model MUST follow.
damage_schema = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "car_model_info": types.Schema(
            type=types.Type.OBJECT,
            description="Information about the car's make, model, and year.",
            properties={
                "make_model": types.Schema(
                    type=types.Type.STRING,
                    description="The predicted make and model of the car (e.g., 'Toyota Camry')."
                ),
                "year": types.Schema(
                    type=types.Type.STRING,
                    description="The predicted model year (e.g., '2020')."
                ),
                "confidence_score": types.Schema(
                    type=types.Type.NUMBER,
                    description="The model's confidence in its car model/year prediction (0.0 to 1.0)."
                )
            },
            required=["make_model", "year", "confidence_score"]
        ),
        "damage_report": types.Schema(
            type=types.Type.ARRAY,
            description="A list of all detected damaged or missing parts.",
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "part": types.Schema(
                        type=types.Type.STRING,
                        description="The specific car part (e.g., 'Right Headlight', 'Front Bumper')."
                    ),
                    "damage_type": types.Schema(
                        type=types.Type.STRING,
                        description="The nature of the damage (e.g., 'Dent', 'Scratch', 'Missing', 'Cracked')."
                    ),
                    "description": types.Schema(
                        type=types.Type.STRING,
                        description="A detailed description of the damage, including location and severity."
                    )
                },
                required=["part", "damage_type", "description"]
            )
        )
    },
    required=["car_model_info", "damage_report"]
)

# Load your image (ensure 'image.png' exists in the script directory)
try:
    img_damaged = {
        "mime_type": "image/png",
        "data": open("image.png", "rb").read()
    }
except FileNotFoundError:
    print("Error: 'image.png' not found. Please check the file path.")
    exit()

# --- 2. Create the Prompt with Clear Instructions ---
# The prompt is simplified since the schema handles the structure.
prompt = """
Analyze the provided car image for damage.
1. Identify the car's make, model, and year, and provide a confidence score for this prediction.
2. List all damaged or missing parts. Be specific about the area (e.g., 'right bumper', 'driver-side mirror').
3. Strictly adhere to the provided JSON schema for your entire response.
"""

# --- 3. Generate Content with the Enforced Schema ---
# The response_mime_type and response_schema parameters ensure structured output.
response = model.generate_content(
    [prompt, img_damaged],
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=damage_schema,
    ),
)

# --- 4. Print Gemini’s analysis (formatted JSON) ---
print("\n--- Gemini Analysis (JSON Output) ---")
try:
    # Parse and pretty-print the JSON for readability
    parsed_json = json.loads(response.text)
    print(json.dumps(parsed_json, indent=2))
except json.JSONDecodeError:
    print("Error: Could not decode the response as JSON.")
    print("Raw response text:", response.text)

# 7️⃣ Print token usage details
if hasattr(response, "usage_metadata"):
    usage = response.usage_metadata
    print("\n--- Token Usage ---")
    print(f"Prompt tokens used : {usage.prompt_token_count}")
    print(f"Candidates tokens  : {usage.candidates_token_count}")
    print(f"Total tokens used  : {usage.total_token_count}")
else:
    print("Token usage info not available in response metadata.")