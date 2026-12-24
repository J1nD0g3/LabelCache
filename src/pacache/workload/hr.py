import random

from pacache.workload.common import Template, Workload

FIRST = ["Alex", "Blake", "Casey", "Dana", "Eli", "Frances", "Gabriel", "Hana", "Ian", "Jordan", "Kai", "Lena",
         "Mina", "Noah", "Olivia", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wen", "Yuki", "Zoe"]
LAST = ["Kim", "Park", "Lee", "Choi", "Nguyen", "Garcia", "Smith", "Brown", "Patel", "Silva", "Cohen", "Ito",
        "Moreau", "Rossi", "Novak", "Haddad", "Okafor", "Larsen", "Jensen", "Romero"]
DEPTS = {"Engineering": ["Platform", "Data", "Mobile", "Infra"], "Sales": ["Enterprise", "SMB", "Partners", "Ops"],
         "Finance": ["Accounting", "FP&A", "Payroll", "Audit"], "Marketing": ["Brand", "Growth", "Content", "Events"],
         "Support": ["Tier1", "Tier2", "Success", "Docs"]}
REVIEW = ["Consistently delivers on commitments and mentors new hires.",
          "Strong technical depth but needs to communicate status earlier.",
          "Missed two quarterly goals; improvement plan discussed in March.",
          "Excellent customer feedback and reliable under pressure.",
          "Collaborates well across teams; could take more ownership.",
          "Performance below expectations for three consecutive reviews.",
          "Exceeded targets by a wide margin and led a key launch.",
          "Solid contributor; development focus on planning and estimation."]


def make_employees(n: int = 400, seed: int = 42, layoff_rate: float = 0.1) -> list[dict]:
    rng = random.Random(seed)
    teams = [(d, t) for d, ts in DEPTS.items() for t in ts]
    managers = {dt: f"{rng.choice(FIRST)} {rng.choice(LAST)}" for dt in teams}
    used, rows = set(), []
    for i in range(n):
        while True:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            name = name if name not in used else f"{name} {chr(65 + rng.randrange(26))}."
            if name not in used:
                used.add(name)
                break
        d, t = teams[i % len(teams)]
        rows.append({"_id": f"e{i:04d}", "_idx": i, "name": name, "department": d, "team": t,
                     "manager": managers[(d, t)], "salary": rng.randrange(60, 220) * 1000,
                     "review": rng.choice(REVIEW), "layoff": rng.random() < layoff_rate})
    return rows


def team_role(row: dict) -> str:
    return f"Manager_{row['team'].replace('&', '')}"


def workload(n_employees: int = 400, seed: int = 42, n_manager_roles: int = 20) -> Workload:
    rows = make_employees(n_employees, seed)
    mgr_roles = sorted({team_role(r) for r in rows})[:n_manager_roles]
    roles = ["HR", "Employee"] + mgr_roles
    everyone = frozenset(roles)
    staff = frozenset(["HR"] + mgr_roles)
    col = {"name": everyone, "department": everyone, "team": everyone, "manager": everyone,
           "review": staff, "salary": frozenset({"HR"}), "layoff": frozenset({"HR"})}

    def row_label(r):
        return frozenset({"HR", "Employee", team_role(r)}) & everyone

    def row_visible(r, role):
        return not role.startswith("Manager_") or role == team_role(r)

    base = ["name", "department", "team", "manager"]
    summary_cols = {"HR": base + ["review", "salary"], "Employee": base}
    summary_cols.update({m: base + ["review"] for m in mgr_roles})
    tpls = [
        Template("summary", "Summarize this employee for an upcoming one-on-one meeting.", summary_cols, roles),
        Template("exit_interview", "Draft an exit-interview invitation for the employee below.",
                 ["name", "department", "team"], ["HR"], filter_column="layoff", filter_fn=lambda r: r["layoff"]),
        Template("directory", "Write a one-line staff directory entry for the employee below.", base, roles),
        Template("comp_check", "Is this salary within the usual band for the team? Answer yes or no.",
                 ["department", "team", "salary"], ["HR"]),
    ]
    return Workload("hr", rows, col, roles, tpls, row_label=row_label, row_visible=row_visible,
                    extra={"partition_key": "team"})
