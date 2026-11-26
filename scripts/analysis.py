"""COIS-3060H Assignment 2 - Mini empirical study (RQ set 11: Assignment).

RQ1: How often are AI-agent-related issues assigned, and to whom (human developers vs bots such as Copilot)?
RQ2: Do assigned and unassigned issues differ in time-to-close and comment count?

Usage:
    python scripts/analysis.py                 # expects the four CSV files in ./data
    python scripts/analysis.py --data path/to/csvs

Outputs: tables in results/, charts in figures/, and a summary of every number in results/summary.md.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

ALPHA = 0.05
N_TESTS = 2                      # two Mann-Whitney U tests in RQ2
ALPHA_BONF = ALPHA / N_TESTS     # Bonferroni-corrected significance level
MIN_GROUP = 10                   # agent types with fewer issues are merged into "Other"
QUICK_CLOSE_MIN = 1              # issues closed in under 1 minute (likely automatic), for the sensitivity check

BOT_RE = re.compile(r"\[bot\]$|^copilot$", re.IGNORECASE)

summary: list[str] = []


def say(text: str = "") -> None:
    print(text)
    summary.append(text)


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def is_bot(login: str) -> bool:
    """A bot assignee: login ends with [bot], or is GitHub's Copilot coding agent ("Copilot")."""
    return bool(BOT_RE.search(str(login)))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta = P(X > Y) - P(X < Y), computed from the Mann-Whitney U statistic (handles ties)."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def magnitude(d: float) -> str:
    """Thresholds from Romano et al. (2006)."""
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


# --------------------------------------------------------------------------- loading and cleaning
def load_and_clean(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    issues = pd.read_csv(data / "issues.csv")
    assignees = pd.read_csv(data / "issue_assignees.csv")

    say("## Data processing")
    say(f"- Issues loaded: {len(issues)}")
    say(f"- Rows of `time_to_close_hours` that are filled: {issues['time_to_close_hours'].notna().sum()}, "
        f"of which equal to 0: {(issues['time_to_close_hours'] == 0).sum()} "
        "(column unusable; time-to-close recomputed from API timestamps)")
    say(f"- Closed according to `state_final` (archive, may be outdated): {(issues['state_final'] == 'closed').sum()}; "
        f"according to `api_state` (live GitHub): {(issues['api_state'] == 'closed').sum()}")

    n_pr = int(issues["is_pull_request"].sum())
    issues = issues[~issues["is_pull_request"]].copy()
    say(f"- Removed pull requests (`is_pull_request` = True): {n_pr} -> {len(issues)} issues remain")

    dup = issues["issue_id"].duplicated().sum()
    issues = issues.drop_duplicates("issue_id")
    say(f"- Duplicate issue_id rows removed: {dup}")

    for col in ("api_created_at", "api_closed_at"):
        issues[col] = pd.to_datetime(issues[col], utc=True, errors="coerce")
    issues["closed"] = issues["api_state"].eq("closed") & issues["api_closed_at"].notna()
    inconsistent = (issues["api_state"].eq("closed") & issues["api_closed_at"].isna()).sum()
    say(f"- Closed in `api_state` but no `api_closed_at` (treated as not closed): {inconsistent}")

    issues["ttc_hours"] = np.where(issues["closed"],
                                   (issues["api_closed_at"] - issues["api_created_at"]).dt.total_seconds() / 3600,
                                   np.nan)
    bad = (issues["ttc_hours"] < 0).sum()
    issues.loc[issues["ttc_hours"] < 0, "ttc_hours"] = np.nan
    say(f"- Negative time-to-close values removed: {bad}")
    say(f"- Closed issues with a time-to-close: {issues['ttc_hours'].notna().sum()}; "
        f"open issues (excluded from time-to-close only): {(~issues['closed']).sum()}")
    say(f"- Issues closed in under {QUICK_CLOSE_MIN} minute (kept; checked in a sensitivity analysis): "
        f"{(issues['ttc_hours'] < QUICK_CLOSE_MIN / 60).sum()}")
    say(f"- Comment count taken from `comments_api` (GitHub API). `n_comments_actual` sums to "
        f"{issues['n_comments_actual'].sum()} vs {issues['comments_api'].sum()} in `comments_api`, "
        "so the comments file is incomplete")

    small = issues["agent_type"].value_counts()
    small = small[small < MIN_GROUP].index.tolist()
    issues["agent_group"] = issues["agent_type"].where(~issues["agent_type"].isin(small), "Other")
    say(f"- Agent types with fewer than {MIN_GROUP} issues merged into 'Other': {', '.join(small) or 'none'}")

    issues["assigned"] = issues["n_assignees"] > 0
    assignees = assignees[assignees["issue_id"].isin(issues["issue_id"])].copy()
    assignees["is_bot"] = assignees["assignee_login"].map(is_bot)
    mismatch = (issues.set_index("issue_id")["n_assignees"]
                != assignees.groupby("issue_id").size().reindex(issues["issue_id"], fill_value=0)).sum()
    say(f"- Issues where `n_assignees` disagrees with issue_assignees.csv: {mismatch}")
    say(f"- Final dataset: {len(issues)} issues from {issues['repo_name'].nunique()} repositories, "
        f"created {issues['api_created_at'].min():%Y-%m-%d} to {issues['api_created_at'].max():%Y-%m-%d}")
    say()
    return issues, assignees


# --------------------------------------------------------------------------- RQ1
def rq1(issues: pd.DataFrame, assignees: pd.DataFrame) -> None:
    say("## RQ1: How often are issues assigned, and to whom?")
    n = len(issues)
    n_assigned = int(issues["assigned"].sum())
    say(f"- Assigned issues: {n_assigned} of {n} ({pct(n_assigned, n)}); unassigned: {n - n_assigned} "
        f"({pct(n - n_assigned, n)})")

    dist = issues["n_assignees"].value_counts().sort_index().rename("issues").to_frame()
    dist["share"] = (dist["issues"] / n * 100).round(1)
    dist.index.name = "assignees"
    dist.to_csv(RESULTS / "rq1_assignee_count.csv")
    say("- Issues by number of assignees: " + ", ".join(f"{k}: {v} ({s}%)" for k, v, s in
                                                       zip(dist.index, dist["issues"], dist["share"])))

    # assignment slots (issue-assignee pairs) by account type
    slots = len(assignees)
    bot_slots = int(assignees["is_bot"].sum())
    say(f"- Assignment slots (issue-assignee pairs): {slots}; to humans: {slots - bot_slots} "
        f"({pct(slots - bot_slots, slots)}); to bots: {bot_slots} ({pct(bot_slots, slots)})")
    bots = assignees.loc[assignees["is_bot"], "assignee_login"].value_counts()
    say("- Bot assignees: " + ", ".join(f"{k} ({v})" for k, v in bots.items()))
    say(f"- Distinct assignees: {assignees['assignee_login'].nunique()} "
        f"({assignees.loc[~assignees['is_bot'], 'assignee_login'].nunique()} human, {len(bots)} bot)")

    per_issue = assignees.groupby("issue_id")["is_bot"].agg(["any", "all"])
    kinds = pd.Series(np.select([per_issue["all"], ~per_issue["any"]], ["Bot only", "Human only"], "Human and bot"),
                      index=per_issue.index).value_counts()
    kinds = kinds.reindex(["Human only", "Bot only", "Human and bot"], fill_value=0)
    kinds.rename("issues").to_frame().assign(share=lambda d: (d["issues"] / n_assigned * 100).round(1)) \
        .to_csv(RESULTS / "rq1_assignee_kind.csv")
    say("- Assigned issues by assignee kind: " + ", ".join(f"{k}: {v} ({pct(v, n_assigned)})" for k, v in kinds.items()))

    # concentration: share of assignments taken by the top 10 assignees
    counts = assignees["assignee_login"].value_counts()
    top10 = counts.head(10)
    say(f"- Top 10 assignees hold {top10.sum()} of {slots} assignment slots ({pct(top10.sum(), slots)}); "
        f"assignees with only one assignment: {(counts == 1).sum()} of {len(counts)}")
    human_ids = {login: f"Developer {i + 1}" for i, login in
                 enumerate(counts[~counts.index.map(is_bot)].index)}
    top_tbl = pd.DataFrame({"assignee": [lg if is_bot(lg) else human_ids[lg] for lg in top10.index],
                            "type": ["bot" if is_bot(lg) else "human" for lg in top10.index],
                            "assignments": top10.values})
    top_tbl.to_csv(RESULTS / "rq1_top10_assignees.csv", index=False)

    # assignment rate by agent type, and by issue author type
    by_agent = issues.groupby("agent_group").agg(issues=("issue_id", "size"), assigned=("assigned", "sum"))
    by_agent["assigned_pct"] = (by_agent["assigned"] / by_agent["issues"] * 100).round(1)
    by_agent = by_agent.sort_values("assigned_pct", ascending=False)
    by_agent.to_csv(RESULTS / "rq1_by_agent_type.csv")
    say("- Assignment rate by agent type: " + ", ".join(f"{k} {r}% (n={i})" for k, r, i in
                                                       zip(by_agent.index, by_agent["assigned_pct"], by_agent["issues"])))
    by_author = issues.groupby("author_type").agg(issues=("issue_id", "size"), assigned=("assigned", "sum"))
    by_author["assigned_pct"] = (by_author["assigned"] / by_author["issues"] * 100).round(1)
    by_author.to_csv(RESULTS / "rq1_by_author_type.csv")
    say("- Assignment rate by issue author type: " + ", ".join(f"{k} {r}% (n={i})" for k, r, i in
                                                              zip(by_author.index, by_author["assigned_pct"], by_author["issues"])))
    ct = pd.crosstab(issues["agent_group"], issues["assigned"])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
    say(f"- Chi-square test, agent type vs assigned (supporting check): chi2 = {chi2:.1f}, df = {dof}, "
        f"p = {p:.2g}, Cramer's V = {v:.2f}")
    say()

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(dist.index.astype(str), dist["issues"], color="#4C72B0")
    axes[0].set_xlabel("Number of assignees")
    axes[0].set_ylabel("Issues")
    axes[0].set_title("(a) Assignees per issue")
    for x, v in zip(dist.index.astype(str), dist["issues"]):
        axes[0].text(x, v, f"{v}", ha="center", va="bottom", fontsize=9)
    colors = ["#4C72B0" if t == "human" else "#DD8452" for t in top_tbl["type"]]
    axes[1].barh(top_tbl["assignee"][::-1], top_tbl["assignments"][::-1], color=colors[::-1])
    axes[1].set_xlabel("Assignments")
    axes[1].set_title("(b) Top 10 assignees (orange = bot)")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq1_assignees.png", dpi=200)
    plt.close(fig)

    shown = by_agent.drop(index="Other", errors="ignore")  # 'Other' has too few issues to chart
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(shown.index, shown["assigned_pct"], color="#4C72B0")
    for bar, n_i in zip(bars, shown["issues"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"n={n_i}", ha="center", fontsize=8)
    ax.axhline(n_assigned / n * 100, color="grey", ls="--", lw=1, label=f"All issues ({pct(n_assigned, n)})")
    ax.set_ylabel("% of issues assigned")
    ax.set_title("Assignment rate by agent type (groups with at least 10 issues)")
    ax.set_ylim(0, 85)
    ax.legend(frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq1_by_agent_type.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- RQ2
def compare(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    """Assigned (a) vs unassigned (b): normality check, Mann-Whitney U, Cliff's delta."""
    sw_a = stats.shapiro(a if len(a) <= 5000 else np.random.default_rng(0).choice(a, 5000, replace=False))
    sw_b = stats.shapiro(b if len(b) <= 5000 else np.random.default_rng(0).choice(b, 5000, replace=False))
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    d = cliffs_delta(a, b)
    q = lambda x: np.percentile(x, [25, 50, 75])  # noqa: E731
    qa, qb = q(a), q(b)
    return {"metric": name, "n_assigned": len(a), "n_unassigned": len(b),
            "median_assigned": qa[1], "iqr_assigned": f"{qa[0]:.1f}-{qa[2]:.1f}", "mean_assigned": a.mean(),
            "median_unassigned": qb[1], "iqr_unassigned": f"{qb[0]:.1f}-{qb[2]:.1f}", "mean_unassigned": b.mean(),
            "shapiro_p_assigned": sw_a.pvalue, "shapiro_p_unassigned": sw_b.pvalue,
            "skew_assigned": stats.skew(a), "skew_unassigned": stats.skew(b),
            "U": mw.statistic, "p_value": mw.pvalue, "significant_bonferroni": mw.pvalue < ALPHA_BONF,
            "cliffs_delta": d, "effect": magnitude(d)}


def rq2(issues: pd.DataFrame, assignees: pd.DataFrame) -> None:
    say("## RQ2: Assigned vs unassigned issues")
    closed = issues[issues["ttc_hours"].notna()]
    rows = [
        compare("time_to_close_hours",
                closed.loc[closed["assigned"], "ttc_hours"].to_numpy(),
                closed.loc[~closed["assigned"], "ttc_hours"].to_numpy()),
        compare("comment_count",
                issues.loc[issues["assigned"], "comments_api"].to_numpy(float),
                issues.loc[~issues["assigned"], "comments_api"].to_numpy(float)),
    ]
    tbl = pd.DataFrame(rows)
    tbl.round(4).to_csv(RESULTS / "rq2_tests.csv", index=False)
    say(f"- Significance level after Bonferroni correction for {N_TESTS} tests: alpha = {ALPHA_BONF}")
    for r in rows:
        say(f"- {r['metric']}: assigned median {r['median_assigned']:.1f} (IQR {r['iqr_assigned']}, n={r['n_assigned']}), "
            f"unassigned median {r['median_unassigned']:.1f} (IQR {r['iqr_unassigned']}, n={r['n_unassigned']})")
        say(f"  - Normality (Shapiro-Wilk): p = {r['shapiro_p_assigned']:.2g} (assigned), "
            f"{r['shapiro_p_unassigned']:.2g} (unassigned); skewness {r['skew_assigned']:.1f} / {r['skew_unassigned']:.1f} "
            "-> not normal, so a non-parametric test is used")
        say(f"  - Mann-Whitney U = {r['U']:.0f}, p = {r['p_value']:.2g}, "
            f"significant: {r['significant_bonferroni']}; Cliff's delta = {r['cliffs_delta']:.3f} ({r['effect']})")

    # closure rate (context: who ends up in the time-to-close sample)
    ct = pd.crosstab(issues["assigned"], issues["closed"])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    rate = issues.groupby("assigned")["closed"].mean() * 100
    say(f"- Closure rate (context): assigned {rate[True]:.1f}%, unassigned {rate[False]:.1f}% "
        f"(chi-square = {chi2:.1f}, p = {p:.2g})")

    # share of closed issues closed within a day / still taking more than a month
    for label, mask in (("assigned", closed["assigned"]), ("unassigned", ~closed["assigned"])):
        t = closed.loc[mask, "ttc_hours"]
        say(f"- {label}: closed within 24 h {pct((t <= 24).sum(), len(t))}, took over 30 days {pct((t > 720).sum(), len(t))}")

    # assigned to a bot vs to a human only (descriptive breakdown)
    kind = assignees.groupby("issue_id")["is_bot"].any().map({True: "Bot assignee", False: "Human assignee only"})
    issues = issues.assign(kind=issues["issue_id"].map(kind).fillna("Unassigned"))
    br = issues.groupby("kind").agg(issues=("issue_id", "size"), closed_pct=("closed", "mean"),
                                    median_ttc=("ttc_hours", "median"), median_comments=("comments_api", "median"),
                                    mean_comments=("comments_api", "mean"))
    br["closed_pct"] = (br["closed_pct"] * 100).round(1)
    br.round(1).to_csv(RESULTS / "rq2_by_assignee_kind.csv")
    say("- Breakdown by assignee kind: " + "; ".join(
        f"{k}: n={r.issues}, closed {r.closed_pct}%, median TTC {r.median_ttc:.1f} h, median comments {r.median_comments:.0f}"
        for k, r in br.iterrows()))
    bot_i = issues.loc[issues["kind"] == "Bot assignee", "ttc_hours"].dropna().to_numpy()
    hum_i = issues.loc[issues["kind"] == "Human assignee only", "ttc_hours"].dropna().to_numpy()
    if len(bot_i) and len(hum_i):
        mw = stats.mannwhitneyu(bot_i, hum_i, alternative="two-sided")
        d = cliffs_delta(bot_i, hum_i)
        say(f"  - Supporting check, time-to-close bot-assigned vs human-assigned: U = {mw.statistic:.0f}, "
            f"p = {mw.pvalue:.2g}, Cliff's delta = {d:.3f} ({magnitude(d)})")

    # sensitivity: drop issues closed within a minute (likely automatic)
    keep = closed[closed["ttc_hours"] >= QUICK_CLOSE_MIN / 60]
    a, b = keep.loc[keep["assigned"], "ttc_hours"].to_numpy(), keep.loc[~keep["assigned"], "ttc_hours"].to_numpy()
    d = cliffs_delta(a, b)
    say(f"- Sensitivity, excluding issues closed in under {QUICK_CLOSE_MIN} minute ({len(closed) - len(keep)} removed): "
        f"Cliff's delta = {d:.3f} ({magnitude(d)}), p = {stats.mannwhitneyu(a, b).pvalue:.2g}")
    # sensitivity: without CodeRabbit, the largest agent type, which assigns most of its issues
    rest_c = closed[closed["agent_group"] != "CodeRabbit"]
    rest_i = issues[issues["agent_group"] != "CodeRabbit"]
    for name, data, col in (("time-to-close", rest_c, "ttc_hours"), ("comments", rest_i, "comments_api")):
        a = data.loc[data["assigned"], col].to_numpy(float)
        b = data.loc[~data["assigned"], col].to_numpy(float)
        d = cliffs_delta(a, b)
        say(f"- Sensitivity, excluding CodeRabbit issues, {name}: median {np.median(a):.1f} vs {np.median(b):.1f}, "
            f"Cliff's delta = {d:.3f} ({magnitude(d)}), p = {stats.mannwhitneyu(a, b).pvalue:.2g} "
            f"(n = {len(a)} vs {len(b)})")
    # sensitivity: one issue per repository, to limit the effect of busy repositories
    one = closed.sample(frac=1, random_state=0).drop_duplicates("repo_name")
    a, b = one.loc[one["assigned"], "ttc_hours"].to_numpy(), one.loc[~one["assigned"], "ttc_hours"].to_numpy()
    d = cliffs_delta(a, b)
    say(f"- Sensitivity, one random closed issue per repository (n={len(one)}): "
        f"Cliff's delta = {d:.3f} ({magnitude(d)}), p = {stats.mannwhitneyu(a, b).pvalue:.2g}")
    say()

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    groups = [("Assigned", closed[closed["assigned"]]), ("Unassigned", closed[~closed["assigned"]])]
    axes[0].boxplot([np.log10(g["ttc_hours"] + 1) for _, g in groups], tick_labels=[n for n, _ in groups],
                    showfliers=False)
    vals = [0, 1, 10, 100, 1000, 10000]
    axes[0].set_yticks(np.log10(np.array(vals) + 1), ["0", "1", "10", "100", "1,000", "10,000"])
    axes[0].set_ylabel("Time-to-close (hours, log scale)")
    axes[0].set_title(f"(a) Time-to-close, closed issues (n={len(closed)})")
    groups2 = [("Assigned", issues[issues["assigned"]]), ("Unassigned", issues[~issues["assigned"]])]
    axes[1].boxplot([np.log10(g["comments_api"] + 1) for _, g in groups2], tick_labels=[n for n, _ in groups2],
                    showfliers=False)
    ticks = np.log10(np.array([0, 1, 2, 5, 10, 20]) + 1)
    axes[1].set_yticks(ticks, ["0", "1", "2", "5", "10", "20"])
    axes[1].set_ylabel("Comments (log scale)")
    axes[1].set_title(f"(b) Comment count, all issues (n={len(issues)})")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq2_boxplots.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, (col, data, title) in zip(axes, [("ttc_hours", closed, "Time-to-close (hours)"),
                                             ("comments_api", issues, "Comment count")]):
        bins = np.logspace(0, np.log10(data[col].max() + 1), 40)
        for lab, mask, c in (("Assigned", data["assigned"], "#DD8452"), ("Unassigned", ~data["assigned"], "#4C72B0")):
            ax.hist(data.loc[mask, col] + 1, bins=bins, alpha=0.6, label=lab, color=c)
        ax.set_xscale("log")
        ax.set_xlabel(f"{title} + 1 (log scale)")
        ax.set_ylabel("Issues")
        ax.legend(frameon=False)
    axes[0].set_title("(a) Distribution check: time-to-close")
    axes[1].set_title("(b) Distribution check: comments")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq2_distributions.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder with the four CSV files (default: ./data)")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    say("# Results summary (generated by scripts/analysis.py)\n")
    issues, assignees = load_and_clean(Path(args.data))
    rq1(issues, assignees)
    rq2(issues, assignees)
    (RESULTS / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\nTables: {RESULTS}\nFigures: {FIGURES}")


if __name__ == "__main__":
    main()
