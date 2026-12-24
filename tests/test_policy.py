import pandas as pd
import pytest

from pacache.policy.engine import Policy, PolicyDB, PolicyError

ROLES = ["Doctor", "Nurse", "Receptionist"]
ALL = sorted(ROLES)


def db():
    patients = pd.DataFrame({"id": [1, 2, 3, 4], "name": ["Kim", "Lee", "Park", "Choi"], "age": [40, 50, 60, 70],
                             "diagnosis": ["flu", "asthma", "flu", "diabetes"], "ward": ["A", "A", "B", "B"]})
    visits = pd.DataFrame({"pid": [1, 1, 2, 3], "cost": [100.0, 50.0, 80.0, 30.0]})
    pol = [Policy("Doctor", "patients", None, "*"),
           Policy("Nurse", "patients", "ward = 'A'", ["id", "name", "age", "ward"]),
           Policy("Receptionist", "patients", None, ["id", "name", "age"]),
           Policy("Doctor", "visits", None, "*"),
           Policy("Nurse", "visits", None, ["pid"])]
    return PolicyDB({"patients": patients, "visits": visits}, pol, ROLES, templates=None)


def labels(rec):
    return {s["column"]: s["label"] for s in rec["spans"] if s["kind"] == "data"}


def test_rewrite_rejects_disallowed_column():
    with pytest.raises(PolicyError):
        db().rewrite("SELECT name FROM patients WHERE diagnosis = 'flu'", "Receptionist")


def test_rewrite_adds_row_predicate():
    q = db().rewrite("SELECT name FROM patients", "Nurse").sql()
    assert "ward = 'A'" in q


def test_projection_keeps_column_label_and_policy_only_row_label():
    # Row labels come from the policies alone (roles without a row predicate, plus the issuer), so a role whose
    # row predicate reads data is not in other roles' labels even for rows it can see.
    recs = db().llm_requests("SELECT LLM('Greet', name, age) FROM patients", "Doctor", "d1")
    assert len(recs) == 4
    by_name = {r["spans"][1]["text"]: labels(r) for r in recs}
    assert by_name["name: Kim\n"]["name"] == ["Doctor", "Receptionist"]
    assert by_name["name: Park\n"]["name"] == ["Doctor", "Receptionist"]
    nurse = db().llm_requests("SELECT LLM('Greet', name, age) FROM patients", "Nurse", "n1")
    assert {r["spans"][1]["text"] for r in nurse} == {"name: Kim\n", "name: Lee\n"}
    # The nurse's prompts exist because of its row predicate on ward, which the receptionist may not read.
    assert all(labels(r)["name"] == ["Doctor", "Nurse"] for r in nurse)


def test_filter_is_implicit_flow_slide9():
    recs = db().llm_requests("SELECT LLM('Draft a reminder', name) FROM patients WHERE diagnosis = 'flu'", "Doctor", "d1")
    assert len(recs) == 2
    assert all(labels(r)["name"] == ["Doctor"] for r in recs)


def test_join_intersects_both_sides():
    recs = db().llm_requests("SELECT LLM('Summarize', p.name, v.cost) FROM patients p JOIN visits v ON p.id = v.pid",
                             "Doctor", "d1")
    lab = labels(recs[0])
    assert lab["cost"] == ["Doctor"]
    assert set(lab["name"]) <= {"Doctor", "Nurse"}


def test_aggregate_intersects_every_scanned_row():
    # Conservative: an aggregate (and a template) carries the labels of every row the query scanned, so the
    # nurse, who cannot see ward B, is excluded even from ward A's count.
    recs = db().llm_requests("SELECT LLM('Describe the ward', ward, COUNT(*)) FROM patients GROUP BY ward",
                             "Doctor", "d1")
    by_ward = {labels(r)["ward"] and r["spans"][1]["text"]: labels(r) for r in recs}
    assert by_ward["ward: A\n"]["count_value"] == ["Doctor"]
    assert by_ward["ward: B\n"]["count_value"] == ["Doctor"]
    nurse = db().llm_requests("SELECT LLM('Describe the ward', ward, COUNT(*)) FROM patients GROUP BY ward",
                              "Nurse", "n1")
    assert all("Nurse" in labels(r)["count_value"] for r in nurse)


def test_nested_llm_calls_are_rejected():
    with pytest.raises(PolicyError):
        db().llm_requests("SELECT LLM('Rate', LLM('Summarize', name, diagnosis)) FROM patients", "Doctor", "d1")


def test_computed_argument_flows_to_the_whole_prompt():
    # A cast that fails only for some hidden values makes the whole query fail, so whether the
    # template is cached at all would reveal the hidden cell to roles that share the template.
    sql = ("SELECT LLM('Summarize', name, age, CAST(CASE WHEN diagnosis = 'flu' THEN 'x' ELSE '1' END AS INTEGER) "
           "AS d) FROM patients WHERE id = 2")
    rec = db().llm_requests(sql, "Doctor", "d1")[0]
    assert "Receptionist" not in rec["spans"][0]["label"]
    flu = db()
    flu.tables["patients"].loc[1, "diagnosis"] = "flu"
    flu.con.register("patients", flu.tables["patients"])
    with pytest.raises(Exception):
        flu.llm_requests(sql, "Doctor", "d1")
    plain = db().llm_requests("SELECT LLM('Summarize', name, age) FROM patients WHERE id = 2", "Doctor", "d1")[0]
    assert "Receptionist" in plain["spans"][0]["label"]


def test_user_literal_gets_user_role():
    recs = db().llm_requests("SELECT LLM('Compare', name, 'my note') FROM patients", "Receptionist", "r1")
    assert labels(recs[0])["arg1"] == ["Receptionist"]


def staff_db(flag_team_b=False):
    """Counterexamples: a manager whose row policy reads a column it may not read (vip), and
    an aggregate filtered on a column the manager may not read."""
    t = pd.DataFrame({"name": ["Ann", "Bob", "Cy", "Di"], "team": ["A", "A", "B", "B"],
                      "vip": [False, True, False, False], "layoff": [True, False, False, False],
                      "flag": [True, False, flag_team_b, False]})
    pol = [Policy("HR", "t", None, "*"),
           Policy("MA", "t", "team = 'A' AND NOT vip", ["name", "team", "flag"]),
           Policy("Emp", "t", None, ["name", "team"])]
    return PolicyDB({"t": t}, pol, ["HR", "MA", "Emp"], templates=None)


def prefix_labels_of(rec):
    out, lab = [], None
    for s in rec["spans"]:
        lab = set(s["label"]) if lab is None else lab & set(s["label"])
        out.append(lab)
    return out


def test_requester_role_in_every_prefix_label_with_hidden_rls_column():
    d = staff_db()
    for rec in d.llm_requests("SELECT LLM('Draft an invitation.', name) FROM t", "MA", "m1"):
        assert all("MA" in lab for lab in prefix_labels_of(rec))


def test_manager_cannot_share_hr_layoff_blocks():
    d = staff_db()
    hr = d.llm_requests("SELECT LLM('Draft an invitation.', name) FROM t WHERE layoff", "HR", "h1")
    ma = d.llm_requests("SELECT LLM('Draft an invitation.', name) FROM t", "MA", "m1")
    hr_keys = {(s["text"], tuple(s["label"])) for r in hr for s in r["spans"]}
    ma_keys = {(s["text"], tuple(s["label"])) for r in ma for s in r["spans"] if s["kind"] == "data"}
    assert not (hr_keys & ma_keys)


def test_aggregate_label_covers_rows_the_filter_scanned():
    for flag_b in (False, True):
        rec = staff_db(flag_b).llm_requests("SELECT LLM('Count.', COUNT(*)) FROM t WHERE flag", "HR", "h1")[0]
        assert "MA" not in rec["spans"][1]["label"]  # depends on team-B rows MA cannot see


def test_unsupported_sql_is_rejected():
    d = staff_db()
    for sql in ("SELECT LLM('x', name) FROM t ORDER BY layoff LIMIT 1", "SELECT DISTINCT LLM('x', team) FROM t",
                "SELECT LLM('x', name) FROM t WHERE name IN (SELECT name FROM t WHERE layoff)"):
        with pytest.raises(PolicyError):
            d.llm_requests(sql, "HR", "h1")


@pytest.mark.parametrize("sql", [
    "SELECT LLM('Summarize.', name, COLUMNS('diag.*')) FROM patients",
    "SELECT LLM('Summarize.', name) FROM patients WHERE COLUMNS('diagnosis') = 'flu'",
    "SELECT LLM('Summarize.', name) FROM patients JOIN visits USING (id)",
    "SELECT LLM('Summarize.', name) FROM patients NATURAL JOIN visits",
    "SELECT LLM('Summarize.', name, p.*) FROM patients p",
    "SELECT LLM('Summarize.', name, concat_ws('|', name, age)) FROM patients",
    "SELECT LLM(name, age) FROM patients",
])
def test_constructs_that_hide_column_lineage_are_rejected(sql):
    with pytest.raises(PolicyError):
        db().llm_requests(sql, "Receptionist", "u")


def test_fail_closed_key_is_per_user(monkeypatch, tokenizer):
    from pacache.policy.labels import prefix_labels
    monkeypatch.setenv("LABEL_SECRET", "k")
    spans = [{"text": "Instr\n", "label": ["Doctor", "Receptionist"], "kind": "instruction"},
             {"text": "x: 1\n", "label": ["Doctor"], "kind": "data"}]
    a, hit = PolicyDB._fail_closed(spans, "Receptionist", "alice")
    b, _ = PolicyDB._fail_closed(spans, "Receptionist", "bob")
    assert hit and prefix_labels(a)[1][-1] != prefix_labels(b)[1][-1]
    assert prefix_labels(a)[1][0] == prefix_labels(b)[1][0]


def hiv_db(**kw):
    pat = pd.DataFrame({"name": ["ann", "bob", "cat"], "age": [30, 40, 50], "dx": ["flu", "hiv", "flu"]})
    pol = [Policy("Doctor", "patients", None, "*"), Policy("Recept", "patients", None, ["name", "age"])]
    return PolicyDB({"patients": pat}, pol, ["Doctor", "Recept"], **kw)


def test_unregistered_instruction_carries_the_issuers_role():
    sql = "SELECT LLM('Draft an HIV follow-up letter.', name, age) FROM patients WHERE _rid IN (1)"
    assert hiv_db().llm_requests(sql, "Doctor", "d")[0]["spans"][0]["label"] == ["Doctor"]  # fail closed
    open_db = hiv_db(templates=None)
    assert open_db.llm_requests(sql, "Doctor", "d")[0]["spans"][0]["label"] == ["Doctor", "Recept"]
    reg = hiv_db(templates=["Summarize the patient."])
    assert reg.llm_requests(sql, "Doctor", "d")[0]["spans"][0]["label"] == ["Doctor"]
    ok = "SELECT LLM('Summarize the patient.', name, age) FROM patients WHERE _rid IN (1)"
    assert reg.llm_requests(ok, "Doctor", "d")[0]["spans"][0]["label"] == ["Doctor", "Recept"]


def test_strict_selection_labels_hand_picked_rows_with_the_issuers_role():
    sql = "SELECT LLM('Summarize the patient.', name, age) FROM patients WHERE _rid IN (1)"
    rec = hiv_db(strict_selection=True).llm_requests(sql, "Doctor", "d")[0]
    assert all(s["label"] == ["Doctor"] for s in rec["spans"])


def test_filtered_query_template_carries_the_filters_label():
    rec = db().llm_requests("SELECT LLM('Summarize the patient.', name) FROM patients WHERE diagnosis = 'flu'",
                            "Doctor", "d")[0]
    instr = next(s for s in rec["spans"] if s["kind"] == "instruction")
    assert "Receptionist" not in instr["label"] and "Doctor" in instr["label"]


@pytest.mark.parametrize("sql", [
    "SELECT LLM('Summarize.', a.name) FROM patients a JOIN (patients b JOIN visits v ON b.id = v.pid) ON a.id = b.id",
    "SELECT LLM('Summarize.', p.name, p.age) FROM patients AS p(id, name, diagnosis, age, ward)",
    "SELECT LLM('Summarize.', a.name) FROM patients a JOIN (SELECT * FROM visits) v ON a.id = v.pid",
])
def test_nested_joins_and_column_renames_are_rejected(sql):
    with pytest.raises(PolicyError):
        db().llm_requests(sql, "Receptionist", "u")


def test_issuer_written_text_carries_the_issuers_role():
    reg = hiv_db(templates=["Summarize the patient."])
    rec = reg.llm_requests("SELECT LLM('Summarize the patient.', name AS chronic_followup, age) FROM patients "
                           "WHERE _rid IN (1)", "Doctor", "d")[0]
    assert [s["label"] for s in rec["spans"] if s.get("column") == "chronic_followup"] == [["Doctor"]]
    rec = reg.llm_requests("SELECT LLM(' Summarize the patient.', name) FROM patients WHERE _rid IN (1)", "Doctor", "d")[0]
    assert rec["spans"][0]["label"] == ["Doctor"]
    strict = hiv_db(templates=["Summarize the patient."], strict_selection=True)
    rec = strict.llm_requests("SELECT LLM('Summarize the patient.', name) FROM patients WHERE _rid = CAST(TRUE AS INT)",
                              "Doctor", "d")[0]
    assert all(s["label"] == ["Doctor"] for s in rec["spans"])


@pytest.mark.parametrize("sql", [
    "SELECT LLM('Summarize.', name) FROM patients PIVOT (count(*) FOR ward IN ('A', 'B'))",
    "SELECT LLM('Summarize.', name) FROM patients USING SAMPLE 1 ROWS",
    "SELECT LLM('Summarize.', name) FROM patients TABLESAMPLE 50 PERCENT",
    "SELECT LLM('Summarize.', name) FROM patients ORDER BY name",
])
def test_constructs_outside_the_allow_list_are_rejected(sql):
    with pytest.raises(PolicyError):
        db().llm_requests(sql, "Doctor", "u")


def test_group_by_keys_are_implicit_flow():
    recs = db().llm_requests("SELECT LLM('Summarize the group.', COUNT(*)) FROM patients GROUP BY diagnosis",
                             "Doctor", "d")
    assert all("Receptionist" not in r["spans"][0]["label"] for r in recs)


def test_literal_free_constants_carry_the_issuers_role():
    rec = hiv_db(templates=["Summarize the patient."]).llm_requests(
        "SELECT LLM('Summarize the patient.', name, CAST(TRUE AS INT)) FROM patients WHERE _rid IN (1)", "Doctor", "d")[0]
    assert [s["label"] for s in rec["spans"] if s.get("column") == "arg1"] == [["Doctor"]]


@pytest.mark.parametrize("sql", [
    "SELECT LLM('Summarize.', _rid, name) FROM patients",
    "SELECT LLM('Summarize.', name, COUNT(*)) FROM patients GROUP BY ward",
    "SELECT LLM('Summarize.', ward, COUNT(*)) FROM patients GROUP BY 1",
    "SELECT LLM('Summarize.', P.name) FROM patients p",
])
def test_more_rejections(sql):
    with pytest.raises(PolicyError):
        db().llm_requests(sql, "Doctor", "u")


def test_strict_mode_labels_computed_arguments_with_the_issuers_role():
    rec = hiv_db(templates=["Summarize the patient."], strict_selection=True).llm_requests(
        "SELECT LLM('Summarize the patient.', name, CAST(age = age AS INT)) FROM patients", "Doctor", "d")[0]
    assert [s["label"] for s in rec["spans"] if s.get("column") == "arg1"] == [["Doctor"]]


def test_min_max_over_text():
    recs = db().llm_requests("SELECT LLM('Summarize the ward.', ward, MIN(name)) FROM patients GROUP BY ward", "Doctor", "d")
    assert len(recs) == 2


def test_aggregate_values_render_as_numbers():
    rec = db().llm_requests("SELECT LLM('Count.', COUNT(*)) FROM patients", "Doctor", "d")[0]
    assert any(s["text"] == "count_value: 4.0\n" for s in rec["spans"])


def test_strict_mode_shares_only_registered_queries():
    adhoc = "SELECT LLM('Summarize the patient.', name, age) FROM patients WHERE _rid IN (1)"
    sched = "SELECT LLM('Summarize the patient.', name, age) FROM patients WHERE _rid BETWEEN 0 AND 1"
    d = hiv_db(templates=["Summarize the patient."], strict_selection=True,
               registered_queries=[sched.replace("SELECT", "select")])
    assert all(s["label"] == ["Doctor"] for s in d.llm_requests(adhoc, "Doctor", "d")[0]["spans"])
    for rec in d.llm_requests(sched, "Doctor", "d", scheduled=True):
        assert all(s["label"] == ["Doctor", "Recept"] for s in rec["spans"])
    # The same text typed by an issuer is not scheduled: the issuer chose when to run it.
    for rec in d.llm_requests(sched, "Doctor", "d"):
        assert all(s["label"] == ["Doctor"] for s in rec["spans"])


def test_strict_mode_hides_which_registered_template_the_issuer_chose():
    sql = "SELECT LLM('Draft an HIV care plan.', name, age) FROM patients WHERE _rid IN (1)"
    tpl = ["Draft an HIV care plan.", "Write a reminder."]
    assert hiv_db(templates=tpl).llm_requests(sql, "Doctor", "d")[0]["spans"][0]["label"] == ["Doctor", "Recept"]
    rec = hiv_db(templates=tpl, strict_selection=True).llm_requests(sql, "Doctor", "d")[0]
    assert all(s["label"] == ["Doctor"] for s in rec["spans"])


def test_user_predicates_never_run_on_rows_outside_the_issuers_view():
    """A predicate that fails on one value must not see other teams' rows; whether the query
    fails would tell a manager that a name exists in another team."""
    def run(name_b):
        t = pd.DataFrame({"name": ["Ann", name_b], "team": ["A", "B"]})
        d = PolicyDB({"t": t}, [Policy("MA", "t", "team = 'A'", ["name", "team"])], ["MA"], templates=None)
        sql = ("SELECT LLM('Hi.', t1.name) FROM t t1 JOIN t t2 "
               "ON t1._rid = t2._rid AND CAST(CASE WHEN t2.name = 'Bob' THEN 'x' ELSE '1' END AS INTEGER) = 1")
        return len(d.llm_requests(sql, "MA", "m"))
    assert run("Bob") == run("Carl") == 1


def test_fetching_a_value_cannot_fail():
    """A DATE 'infinity' has no pandas form; it is fetched as text, so the query still runs."""
    d = hiv_db(templates=None)
    d.con.execute("CREATE OR REPLACE TABLE patients AS SELECT *, CAST('infinity' AS DATE) AS until FROM patients")
    d.tables["patients"] = d.tables["patients"].assign(until=None)
    d.pol[("Doctor", "patients")] = Policy("Doctor", "patients", None, "*")
    recs = d.llm_requests("SELECT LLM('Summarize the patient.', name, until) FROM patients", "Doctor", "d")
    assert len(recs) == 3 and "infinity" in recs[0]["spans"][-2]["text"]


def test_group_by_flow_covers_a_key_that_fails_for_some_values():
    """The GROUP BY flow is not implied by other rules; without it, whether a computed key fails
    on a hidden diagnosis decides whether the receptionist can reuse the template."""
    from pacache.policy.fuzz import observable
    sql = ("SELECT LLM('Summarize the group.', COUNT(*)) FROM patients "
           "GROUP BY CAST(CASE WHEN dx = 'hiv' THEN 'x' ELSE '1' END AS INTEGER)")

    def seen(dx, mutants):
        pat = pd.DataFrame({"name": ["ann", "bob"], "age": [30, 40], "dx": [dx, "flu"]})
        d = PolicyDB({"patients": pat}, [Policy("Doctor", "patients", None, "*"),
                                         Policy("Recept", "patients", None, ["name", "age"])],
                     ["Doctor", "Recept"], templates=["Summarize the group."])
        d.mutants = frozenset(mutants)
        try:
            recs = d.llm_requests(sql, "Doctor", "d")
        except Exception:
            recs = []
        return observable(recs, "Recept")
    assert seen("flu", []) == seen("hiv", [])
    assert seen("flu", ["group_flow"]) != seen("hiv", ["group_flow"])


def test_up_roles_need_a_superset_view():
    d = db()
    assert d.up_roles("Receptionist") == {"Receptionist", "Doctor"}  # the nurse lacks rows of ward B
    assert d.up_roles("Nurse") == {"Nurse", "Doctor"}
    assert d.up_roles("Doctor") == {"Doctor"}


def test_up_mode_shows_activity_only_to_roles_above_the_issuer():
    tpl = ["Draft an HIV care plan."]
    sql = "SELECT LLM('Draft an HIV care plan.', name, age) FROM patients WHERE _rid IN (1)"
    rec = hiv_db(templates=tpl, activity="up").llm_requests(sql, "Doctor", "d")[0]
    assert all(s["label"] == ["Doctor"] for s in rec["spans"])  # the receptionist never sees the doctor's choice
    rec = hiv_db(templates=tpl, activity="up").llm_requests(sql, "Recept", "r")[0]
    assert all(s["label"] == ["Doctor", "Recept"] for s in rec["spans"])  # the doctor may read all it read


def test_up_mode_keeps_scheduled_queries_open():
    sched = "SELECT LLM('Summarize the patient.', name, age) FROM patients WHERE _rid BETWEEN 0 AND 1"
    d = hiv_db(templates=["Summarize the patient."], activity="up", registered_queries=[sched])
    for rec in d.llm_requests(sched, "Doctor", "d", scheduled=True):
        assert all(s["label"] == ["Doctor", "Recept"] for s in rec["spans"])
    for rec in d.llm_requests(sched, "Doctor", "d"):
        assert all(s["label"] == ["Doctor"] for s in rec["spans"])


def test_up_labels_cover_every_role_a_user_may_assume():
    # A user who is also a doctor may choose, as a receptionist, rows it read as a doctor.
    sql = "SELECT LLM('Draft an HIV care plan.', name, age) FROM patients WHERE _rid IN (1)"
    d = hiv_db(templates=["Draft an HIV care plan."], activity="up", user_roles={"dana": ["Doctor", "Recept"]})
    rec = d.llm_requests(sql, "Recept", "dana")[0]
    assert all("user:dana" in s["label"] for s in rec["spans"])  # keyed to dana alone (fail closed)
    rec = d.llm_requests(sql, "Recept", "rita")[0]
    assert all(s["label"] == ["Doctor", "Recept"] for s in rec["spans"])


@pytest.mark.parametrize("pred", ["name IN (SELECT name FROM visits)", "visits.pid = 1", "random() < 0.5",
                                  "nosuchcol = 1"])
def test_row_predicates_must_be_functions_of_their_row(pred):
    patients = pd.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    with pytest.raises(PolicyError):
        PolicyDB({"patients": patients, "visits": pd.DataFrame({"pid": [1]})},
                 [Policy("Doctor", "patients", pred, "*")], ["Doctor"])
