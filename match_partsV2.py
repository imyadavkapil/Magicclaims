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

CSV_PATH = "toyota_corolla_parts.csv"      # master parts dataset
DAMAGED_JSON_PATH = "damaged_parts.json"   # input damaged parts file
OUTPUT_PATH = "standardized_parts.json"    # final combined output

# ---------------------- LOAD DATA ---------------------- #

print("🔹 Loading CSV...")
df = pd.read_csv(CSV_PATH)

# Combine relevant fields into a searchable string
df["search_name"] = (
    df["source_part_name"].fillna('') + " " +
    df["title"].fillna('') + " " +
    df["specific_description"].fillna('')
).str.lower()

part_list = df["search_name"].tolist()
print(f"✅ Loaded {len(part_list)} parts from CSV.\n")

# ---------------------- HELPER FUNCTIONS ---------------------- #

def get_top_candidates(part_name, choices, limit=10):
    """Return top N fuzzy matches from master list"""
    results = process.extract(part_name.lower(), choices, scorer=fuzz.token_sort_ratio, limit=limit)
    return [r[0] for r in results]  # return only names, not scores

def match_with_gemini(input_part, candidates):
    """Call Gemini for one damaged part to map it to best standard part"""
    prompt = f"""
You are an expert in automobile parts standardization.
Given a car part name extracted from a damaged vehicle report,
match it to the most semantically similar standard Toyota Corolla part name.

Input part: "{input_part}"

Candidate standard parts:
{json.dumps(candidates, indent=2)}

Return JSON only in this exact format:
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

        # Extract JSON safely
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end+1])
        else:
            return {
                "input_part": input_part,
                "matched_standard_part": None,
                "match_confidence": 0.0
            }
    except Exception as e:
        print(f"⚠️ Error matching '{input_part}': {e}")
        return {
            "input_part": input_part,
            "matched_standard_part": None,
            "match_confidence": 0.0
        }

# ---------------------- MAIN PROCESS ---------------------- #

print("🔹 Loading damaged parts JSON...")

# Step 1: Load Gemini-generated damaged parts JSON
with open(DAMAGED_JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Step 2: Extract damaged parts text
try:
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
except (KeyError, IndexError):
    print("❌ Error: Could not extract text from Gemini JSON")
    raw_text = ""

# Step 3: Clean markdown fences and parse JSON
clean_text = re.sub(r'```json|```', '', raw_text).strip()
try:
    damaged_parts = json.loads(clean_text)
    print(f"✅ Parsed {len(damaged_parts)} damaged parts from Gemini output.\n")
except json.JSONDecodeError as e:
    print("❌ Failed to parse damaged parts JSON:", e)
    damaged_parts = []

# Step 4: Sequentially call Gemini for each part
standardized_results = []

if damaged_parts:
    print(f"🔹 Matching {len(damaged_parts)} damaged parts...\n")

    for i, item in enumerate(damaged_parts, start=1):
        part_name = item.get("part", "")
        if not part_name:
            continue

        print(f"[{i}/{len(damaged_parts)}] 🔸 Matching: {part_name}")
        candidates = get_top_candidates(part_name, part_list, limit=10)
        matched = match_with_gemini(part_name, candidates)

        merged = {**item, **matched}
        standardized_results.append(merged)

        # (Optional) save partial progress every 5 parts
        if i % 5 == 0:
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(standardized_results, f, indent=2, ensure_ascii=False)
            print(f"💾 Progress saved ({i}/{len(damaged_parts)} parts processed)")

    print(f"\n✅ Completed matching {len(standardized_results)} parts.\n")

    # Final save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(standardized_results, f, indent=2, ensure_ascii=False)

    print(f"💾 Final results saved → {OUTPUT_PATH}")
else:
    print("⚠️ No damaged parts found to process.")
