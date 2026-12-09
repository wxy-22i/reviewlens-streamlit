# ReviewLens · Streamlit version

Customer-review intelligence for small takeaway restaurants (1–5 outlets). This is the Python + Streamlit version of ReviewLens; the Dify and AI-harness versions use the same prompt, label format and metrics (see the team's shared labeling spec). All reviews and before/after periods are synthetic classroom data.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

AI labeling uses the HKUST Generative AI API Service (`https://hkust.azure-api.net/hkust-genai/v1`) with `gpt-4.1-mini`, in batches of 10 reviews. After the app starts, paste your API key under **Labeling → AI settings**. The key is used for the current session only and is never written to disk. You can also set the environment variable `HKUST_GENAI_API_KEY` before starting.

## Pages

| Page | What it does | Spec section (Member 1) |
|---|---|---|
| Reviews | Browse raw reviews by outlet, date and keyword | Data input |
| Labeling | Label reviews with the same prompt as Dify; code checks that every label is in the taxonomy and every evidence quote appears word for word in the review; results are saved to `data/app_state.db` | Part 1 |
| Issue dashboard | Negative and positive review rates, top complaints, evidence drill-down, manual-review list, food-safety screening (AI + keywords, same as Dify) | Section 1.3 |
| Before vs after | Complaint rate by issue for the two periods (percentage points), plus weekly / two-weekly / monthly trend | Part 5 |
| Action register | Editable action log (three prepared demo records); decision status and implementation status are kept separate; shows the before/after change for each action's issue | Parts 4–5 |

The sidebar sets the outlets, the trend frequency and the dates of the two comparison periods.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `core.py` | Loads data, stores labels and actions, computes all metrics in code (the model never calculates numbers) |
| `labeler.py` | Prompt (copied from the Dify Classify Reviews node), AI labeling, output validation, and placeholder keyword rules |
| `taxonomy.py` | Issue taxonomy and food-safety keywords (same as Dify) |
| `data/reviewlens.db` | Review database from Member 2 (read only) |
| `data/app_state.db` | Created on first run; stores labels and the action register |

## Notes

- **Placeholder keyword rules** on the Labeling page are only for testing the dashboard without an API key. Numbers produced with them must not be presented; the app shows a warning while they are in use.
- **Before/after classification** ("no clear change" below 3 percentage points; "insufficient data" below 30 reviews per period) is a demo convention, not a statistical test. The threshold can be changed on the page. A before/after difference does not show that an action caused the change.
- Food-safety screening candidates are pending human verification, not confirmed incidents.
