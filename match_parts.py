import os
import json
import re
import pandas as pd
from rapidfuzz import fuzz, process
from dotenv import load_dotenv
import google.generativeai as genai

# ---------------------- SETUP ---------------------- #

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

CSV_PATH = "toyota_corolla_parts.csv"      # path to your scraped CSV
DAMAGED_JSON_PATH = "damaged_parts.json"   # path to your damaged parts JSON
OUTPUT_PATH = "standardized_parts.json"    # output file

# ---------------------- LOAD DATA ---------------------- #

print("🔹 Loading CSV...")
df = pd.read_csv(CSV_PATH)

# combine relevant name fields into one searchable string
df["search_name"] = (
    df["source_part_name"].fillna('') + " " +
    df["title"].fillna('') + " " +
    df["specific_description"].fillna('')
).str.lower()

part_list = df["search_name"].tolist()

print(f"✅ Loaded {len(part_list)} parts from CSV.")

# ---------------------- HELPER FUNCTIONS ---------------------- #

def get_top_candidates(part_name, choices, limit=10):
    """Return top N fuzzy matches from master list"""
    results = process.extract(part_name.lower(), choices, scorer=fuzz.token_sort_ratio, limit=limit)
    return [r[0] for r in results]  # only names, not scores

def match_with_gemini(input_part, candidates):
    """Use Gemini 2.5 Pro to map input_part to best standard part"""
    prompt = f"""
You are an expert in automobile parts standardization.
Given a car part name extracted from a damaged vehicle report, 
match it to the most semantically similar standard Toyota Corolla part name.

Input part: "{input_part}"

Candidate standard parts:
{json.dumps(candidates, indent=2)}

Return JSON only in the following format:
{{
  "input_part": "{input_part}",
  "matched_standard_part": "<closest_standard_part>",
  "match_confidence": <0.0_to_1.0>
}}
"""
    try:
        model = genai.GenerativeModel("gemini-2.5-pro")
        response = model.generate_content(prompt)
        text = response.text.strip()
        # try to extract JSON safely
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end+1])
        else:
            return {"input_part": input_part, "matched_standard_part": None, "match_confidence": 0.0}
    except Exception as e:
        print(f"⚠️ Error for {input_part}: {e}")
        return {"input_part": input_part, "matched_standard_part": None, "match_confidence": 0.0}

# ---------------------- MAIN PROCESS ---------------------- #
## i replaced this section 
# print("🔹 Loading damaged parts JSON...")
# with open(DAMAGED_JSON_PATH, "r") as f:
#     damaged_parts = json.load(f)

# standardized_results = []

# print(f"🔹 Matching {len(damaged_parts)} damaged parts...\n")

# for item in damaged_parts:
#     part_name = item.get("part", "")
#     if not part_name:
#         continue

#     print(f"🔸 Matching: {part_name}")
#     candidates = get_top_candidates(part_name, part_list, limit=10)
#     matched = match_with_gemini(part_name, candidates)

#     merged = {**item, **matched}  # merge both dicts
#     standardized_results.append(merged)

## here is the replacement section
DAMAGED_JSON_PATH = "damaged_parts.json"  # change this if needed

print("🔹 Loading damaged parts JSON...")

# Step 1: Load and clean the Gemini JSON file
with open(DAMAGED_JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Step 2: Extract the text content from the Gemini response
try:
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
except (KeyError, IndexError) as e:
    print("❌ Error: Could not extract text from Gemini JSON:", e)
    raw_text = ""

# Step 3: Clean markdown fences and parse as JSON
clean_text = re.sub(r'```json|```', '', raw_text).strip()

try:
    damaged_parts = json.loads(clean_text)
    print(f"✅ Parsed {len(damaged_parts)} damaged parts from Gemini output.\n")
except json.JSONDecodeError as e:
    print("❌ Failed to parse damaged parts JSON:", e)
    damaged_parts = []

# Step 4: Start matching process
standardized_results = []

if damaged_parts:
    print(f"🔹 Matching {len(damaged_parts)} damaged parts...\n")

    for item in damaged_parts:
        part_name = item.get("part", "")
        if not part_name:
            continue

        print(f"🔸 Matching: {part_name}")
        candidates = get_top_candidates(part_name, part_list, limit=10)
        matched = match_with_gemini(part_name, candidates)

        merged = {**item, **matched}  # merge both dicts
        standardized_results.append(merged)

    print(f"\n✅ Completed matching {len(standardized_results)} parts.")
else:
    print("⚠️ No damaged parts found to process.")

# Step 5: (Optional) Save standardized results
if standardized_results:
    with open("standardized_results.json", "w", encoding="utf-8") as f:
        json.dump(standardized_results, f, indent=4, ensure_ascii=False)
    print("💾 Saved merged results → standardized_results.json")

# ---------------------- SAVE OUTPUT ---------------------- #

with open(OUTPUT_PATH, "w") as f:
    json.dump(standardized_results, f, indent=2)

print(f"\n✅ Matching complete! Results saved to {OUTPUT_PATH}")
