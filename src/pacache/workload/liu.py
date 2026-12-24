import pandas as pd

from pacache.workload.common import Template, Workload
from pacache import ROOT

DATA = ROOT / "data" / "liu"

# Column order follows the CSV (the "original" layout in Liu et al.); labels are our added policy.
SPECS = {
    "movies": {
        "roles": ["Analyst", "Marketing", "Public"],
        "columns": ["reviewcontent", "reviewtype", "topcritic", "movietitle", "movieinfo", "genres",
                    "productioncompany"],
        "labels": {"reviewcontent": {"Analyst"}, "reviewtype": {"Analyst", "Marketing"},
                   "topcritic": {"Analyst", "Marketing"}},
        "queries": [
            ("t1_filter", "Is the movie below suitable for children? Answer yes or no.", None),
            ("t2_projection", "Summarize the item below in one sentence.", None),
            ("t4_aggregation", "Rate the overall sentiment of the item below from 1 to 5. Answer with the number.", None),
        ],
    },
    "products": {
        "roles": ["Analyst", "Moderator", "Public"],
        "columns": ["text", "description", "parent_asin", "review_title", "verified_purchase", "rating",
                    "product_title"],
        "labels": {"text": {"Analyst", "Moderator"}, "review_title": {"Analyst", "Moderator"},
                   "rating": {"Analyst", "Moderator"}, "verified_purchase": {"Moderator"}},
        "queries": [
            ("t1_filter", "Is the product below a gift item? Answer yes or no.", None),
            ("t2_projection", "Summarize the item below in one sentence.", None),
            ("t4_aggregation", "Rate the overall sentiment of the item below from 1 to 5. Answer with the number.", None),
        ],
    },
}


def load_rows(name: str, max_rows: int = 3000) -> list[dict]:
    df = pd.read_csv(DATA / f"{name}.csv").head(max_rows)
    cols = SPECS[name]["columns"]
    rows = []
    for i, r in enumerate(df[cols].fillna("").itertuples(index=False)):
        row = {c: (str(v)[:1200]) for c, v in zip(cols, r)}
        row.update({"_id": f"{name}{i:05d}", "_idx": i})
        rows.append(row)
    return rows


def workload(name: str, max_rows: int = 3000) -> Workload:
    spec = SPECS[name]
    roles = spec["roles"]
    everyone = frozenset(roles)
    col = {c: frozenset(spec["labels"].get(c, everyone)) for c in spec["columns"]}
    per_role = {r: [c for c in spec["columns"] if r in col[c]] for r in roles}
    tpls = [Template(qn, instr, per_role, roles) for qn, instr, _ in spec["queries"]]
    return Workload(f"liu_{name}", load_rows(name, max_rows), col, roles, tpls)
