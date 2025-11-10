import google.generativeai as genai
import json
from datetime import datetime

# Configure API key
genai.configure(GEMINI_API_KEY) # Replace with your actual API key take it from environment variable


# Use the correct model name
model = genai.GenerativeModel("gemini-2.5-pro")

# Load your two images
# img_standard = {
#     "mime_type": "image/png",
#     "data": open("standard.png", "rb").read()
# }

img_damaged = {
    "mime_type": "image/png",
    "data": open("image.png", "rb").read()
}

# Create the prompt
prompt = """
You are an expert car damage detection model. Your sole task is to analyze the provided image and output the damage details in a strict JSON array format. Each object in the array MUST contain the following five keys, and only these keys: part, area, damage_type, severity, confidence_score and description."""

# add below line to get model/make/year
#  and the make/model/year of the car
#  A object car_model_info with make_model, year and confidence_score keys.

# Generate comparison
response = model.generate_content(
    [prompt, img_damaged],
)

#added this to save json locally
filename = f"gemini_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

# Gemini responses usually have .to_dict() for serialization, else use __dict__
try:
    response_json = response.to_dict()
except AttributeError:
    # fallback if no to_dict()
    response_json = response.__dict__

# save to file
with open(filename, "w", encoding="utf-8") as f:
    json.dump(response_json, f, indent=4, ensure_ascii=False)

print(f"✅ Saved Gemini response to {filename}")

# # Print Gemini’s analysis
# print(response.text)

# # 7️⃣ Print token usage details
# if hasattr(response, "usage_metadata"):
#     usage = response.usage_metadata
#     image_token_count = usage.total_token_count - usage.prompt_token_count - usage.candidates_token_count

#     print("\n--- Token Usage Summary ---")
    
#     # Print the tokens side-by-side and total using f-string alignment
#     print(f"{'Tokens Type':<25} | {'Count':>10}")
#     print(f"{'-'*25} | {'-'*10}")
#     print(f"{'Input Tokens (Prompt)':<25} | {usage.prompt_token_count:>10}")
#     print(f"{'Input Tokens (Image)':<25} | {image_token_count:>10}")
#     print(f"{'Output Tokens (Response)':<25} | {usage.candidates_token_count:>10}")
#     print(f"{'Total Tokens':<25} | {usage.total_token_count:>10}")
#     print("-" * 37)

# else:
#     print("\nToken usage info not available in response metadata.")
