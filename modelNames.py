import google.generativeai as genai
genai.configure(api_key) # Replace api_key with your actual API key
for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(m.name)
