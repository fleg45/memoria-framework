"""Filter dataset to knowledge-update instances only."""
import json

with open("data/longmemeval_s_cleaned.json", encoding="utf-8") as f:
    data = json.load(f)
instances = data if isinstance(data, list) else data.get("instances", data.get("data", []))
ku = [inst for inst in instances if inst.get("question_type") == "knowledge-update"]
print(f"Filtered {len(ku)} KU instances out of {len(instances)} total")
with open("data/ku_only.json", "w", encoding="utf-8") as f:
    json.dump(ku, f, ensure_ascii=False)
print("Saved to data/ku_only.json")
