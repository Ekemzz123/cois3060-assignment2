# Replication package: Assignment of GitHub Issues Created by AI Coding Agents

COIS-3060H Software Processes, Assignment 2 (Mini Empirical Study), RQ set 11 (Assignment).
Author: Ekeminiabasi Udodong

- **RQ1:** How often are AI-agent-related GitHub issues assigned, and to whom (human developers vs bots such as Copilot)?
- **RQ2:** Do assigned and unassigned issues differ in time-to-close and comment count?

## Contents

| Path | What it is |
|---|---|
| `scripts/analysis.py` | The only script. It cleans the data, runs both RQs, and saves every table and figure used in the report |
| `requirements.txt` | Python packages needed |
| `results/` | Output tables (CSV) and `summary.md`, which lists every number reported |
| `figures/` | Output figures (PNG) |

The dataset is **not** included. Use the `data.zip` provided with the assignment.

## How to run

1. Install Python 3.10 or newer.
2. Unzip `data.zip` into a folder named `data/` inside this folder, so you have `data/issues.csv`,
   `data/issue_comments.csv`, `data/issue_labels.csv` and `data/issue_assignees.csv`.
3. Install the packages, then run the script:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/analysis.py
```

If the CSV files are somewhere else: `python scripts/analysis.py --data path/to/folder`

The script takes a few seconds and prints a summary. It creates:

| Output | Used in the report for |
|---|---|
| `results/summary.md` | All numbers in Sections 2, 4 and 5 |
| `results/rq1_assignee_count.csv`, `rq1_assignee_kind.csv`, `rq1_top10_assignees.csv` | RQ1 findings 1 and 2 |
| `results/rq1_by_agent_type.csv`, `rq1_by_author_type.csv` | RQ1 finding 3 |
| `results/rq2_tests.csv` | RQ2 Table 3 (Shapiro-Wilk, Mann-Whitney U, Cliff's delta) |
| `results/rq2_by_assignee_kind.csv` | RQ2 finding 3 |
| `figures/rq1_assignees.png`, `figures/rq1_by_agent_type.png` | Figures 1 and 2 |
| `figures/rq2_boxplots.png`, `figures/rq2_distributions.png` | Figures 3 and 4 |

## Data processing done by the script

1. Removes the 18 rows that are pull requests (`is_pull_request` = True).
2. Ignores `time_to_close_hours`, which is 0 in every filled row, and recomputes time-to-close as
   `api_closed_at - api_created_at` (hours), for issues whose live state (`api_state`) is closed.
3. Uses `api_state` rather than `state_final`, which can be outdated.
4. Uses `comments_api` for comment counts, because `issue_comments.csv` holds only part of the comments.
5. Treats an assignee as a bot if the login ends in `[bot]` or is `Copilot` (GitHub's coding agent).
6. Merges agent types with fewer than 10 issues into "Other".

Human assignees are anonymized as "Developer 1", "Developer 2", ... in all outputs.
