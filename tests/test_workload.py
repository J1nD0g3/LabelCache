from pacache.workload import hr
from pacache.workload.common import Template, Workload, build_spans, generate

ROLES = ["Doctor", "Nurse", "Receptionist"]


def toy():
    rows = [{"_id": f"r{i}", "_idx": i, "name": f"P{i}", "age": 30 + i, "notes": "smoker" if i % 2 else "ok"}
            for i in range(10)]
    col = {"name": frozenset(ROLES), "age": frozenset(ROLES), "notes": frozenset({"Doctor"})}
    tpls = [Template("t", "Summarize.", {"Doctor": ["name", "age", "notes"], "Nurse": ["name", "age"],
                                         "Receptionist": ["name", "age"]}, ROLES),
            Template("f", "Remind.", ["name", "age"], ["Doctor"], filter_column="notes",
                     filter_fn=lambda r: r["notes"] == "smoker")]
    return Workload("toy", rows, col, ROLES, tpls)


def test_column_labels_follow_policy():
    wl = toy()
    spans = build_spans(wl, wl.templates[0], wl.rows[0], "Doctor")
    labels = {s.get("column"): s["label"] for s in spans if s["kind"] == "data"}
    assert labels == {"name": sorted(ROLES), "age": sorted(ROLES), "notes": ["Doctor"]}


def test_filter_column_label_applies_to_whole_row():
    wl = toy()
    spans = build_spans(wl, wl.templates[1], wl.rows[1], "Doctor")
    assert all(s["label"] == ["Doctor"] for s in spans if s["kind"] != "instruction")


def test_role_projection_excludes_unreadable_columns():
    wl = toy()
    spans = build_spans(wl, wl.templates[0], wl.rows[0], "Receptionist")
    assert [s.get("column") for s in spans if s["kind"] == "data"] == ["name", "age"]


def test_same_seed_same_trace():
    wl = toy()
    a = generate(wl, n_users=4, n_roles=3, overlap=0.5, rows_per_query=4, queries_per_user=2, seed=1)
    b = generate(wl, n_users=4, n_roles=3, overlap=0.5, rows_per_query=4, queries_per_user=2, seed=1)
    c = generate(wl, n_users=4, n_roles=3, overlap=0.5, rows_per_query=4, queries_per_user=2, seed=2)
    assert a == b and a != c


def test_hr_row_policy_limits_manager_rows_and_labels():
    wl = hr.workload(n_employees=60)
    mgr = next(r for r in wl.roles if r.startswith("Manager_"))
    t = generate(wl, n_users=3, n_roles=len(wl.roles), overlap=0.0, rows_per_query=5, queries_per_user=2, seed=0)
    for req in t:
        if req["role"] == mgr:
            row = next(r for r in wl.rows if r["_id"] == req["row_id"])
            assert hr.team_role(row) == mgr
        for s in req["spans"]:
            if s.get("column") == "salary":
                assert s["label"] == ["HR"]


def test_label_layout_pads_narrowing_to_block_boundary(tokenizer):
    from pacache.layout.layout import mark_alignment
    from pacache.sim.prefix_cache import Request
    from pacache.workload.common import to_ids
    wl = toy()
    spans = mark_alignment(build_spans(wl, wl.templates[0], wl.rows[1], "Doctor"))
    ids, ends, _ = to_ids(spans)
    narrow = [i for i, s in enumerate(spans) if s.get("align")]
    assert narrow and all(ends[i - 1] % 16 == 0 for i in narrow)
    readers = Request(ids, "u", "Doctor", ends, [frozenset(s["label"]) for s in spans]).prefix_readers()
    assert readers[ends[narrow[0] - 1] - 1] == frozenset(ROLES)


def test_generator_up_roles_equal_c1s_on_every_workload(datasets):
    from pacache.policy.workloads import c1_setup
    from pacache.workload.common import up_roles
    from pacache.workload.make_trace import load_workload
    for name in ("hospital", "hr", "liu_movies", "liu_products"):
        wl = load_workload(name, {})
        db = c1_setup(name, wl)[0]
        assert all(up_roles(wl, r) == db.up_roles(r) for r in wl.roles), name
