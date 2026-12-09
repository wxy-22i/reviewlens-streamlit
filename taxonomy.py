"""ReviewLens taxonomy and labeling contract.

Aligned with Member 3's Dify workflow (Classify Reviews node and Aggregate Results
node), which follows Member 1's spec section 1.2. Names use the same Title Case
spelling as Dify so the three versions can be compared label by label.
"""

import re

TAXONOMY = {
    "Food Quality": ["Taste", "Freshness", "Temperature", "Portion Size"],
    "Delivery Experience": ["Late Delivery", "Damage During Delivery", "Delivery Instructions"],
    "Order Accuracy": ["Missing Items", "Wrong Items", "Unfulfilled Special Requests"],
    "Packaging": ["Leakage", "Broken Packaging", "Insulation"],
    "Service & Communication": ["Staff Attitude", "Delay Notification", "Complaint Handling"],
    "Price & Value": ["Food Price", "Delivery Fees", "Value for Money"],
    "Safety & Hygiene": ["Food Contamination", "Foreign Objects", "Allergen Concerns"],
    "Other / Unclear": ["Other Issues", "Insufficient Information"],
}

SENTIMENTS = ["Positive", "Negative", "Neutral", "Unclear"]

CATEGORIES = list(TAXONOMY)
SAFETY_CATEGORY = "Safety & Hygiene"
UNCLEAR_CATEGORY = "Other / Unclear"

# Keyword guardrail copied from the Dify Aggregate Results node. Matches are
# screening candidates for human review, not confirmed incidents.
SAFETY_PATTERNS = {
    "Foreign Objects": [r"\bhair\b", r"\bpiece of plastic\b", r"\bpiece of glass\b", r"\bglass shard\b",
                        r"\bmetal fragment\b", r"\bforeign object\b", r"\bcockroach\b", r"\binsect\b",
                        r"\bmaggot\b"],
    "Allergen Concerns": [r"\ballergen[s]?\b", r"\ballerg(?:y|ies|ic)\b", r"\bpeanut[s]?\b",
                          r"\banaphylaxis\b", r"\ballergic reaction\b"],
    "Food Contamination": [r"\bfood poisoning\b", r"\bcontaminat\w*\b", r"\bmou?ld(?:y)?\b",
                           r"\bspoiled food\b", r"\brotten food\b", r"\bvomit\w*\b", r"\bdiarrh\w*\b"],
}


def normalize_label(value, allowed):
    """Case/whitespace-insensitive match to an allowed name (same rule as Dify)."""
    if not isinstance(value, str):
        return value
    cleaned = " ".join(value.split()).casefold()
    for a in allowed:
        if cleaned == a.casefold():
            return a
    return value


def keyword_safety_matches(text):
    return sorted({cat for cat, pats in SAFETY_PATTERNS.items()
                   if any(re.search(p, text or "", flags=re.I) for p in pats)})
