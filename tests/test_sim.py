from pacache.sim.prefix_cache import PrefixCache, Request, make_cache, simulate

D, N = frozenset({"Doctor"}), frozenset({"Doctor", "Nurse"})


def req(tokens, user="u1", role="Doctor", ends=(), labels=(), instr_end=0):
    return Request(list(tokens), user, role, list(ends), list(labels), instr_end)


def test_full_blocks_only_and_last_token_recomputed():
    c = PrefixCache("no_defense", 100)
    t = list(range(64))
    assert c.access(req(t))["cached_tokens"] == 0
    assert c.access(req(t))["cached_tokens"] == 48
    assert c.access(req(t + [999]))["cached_tokens"] == 64
    assert c.access(req(t[:40]))["cached_tokens"] == 32


def test_isolation_salts_first_block():
    c = PrefixCache("isolation", 100)
    t = list(range(64))
    c.access(req(t, user="a"))
    assert c.access(req(t, user="b"))["cached_tokens"] == 0
    assert c.access(req(t, user="a"))["cached_tokens"] == 48


def test_boundary_salt_shares_instruction_only():
    c = PrefixCache("boundary_salt", 100)
    t = list(range(80))
    c.access(req(t, user="a", instr_end=32))
    assert c.access(req(t, user="b", instr_end=32))["cached_tokens"] == 32


def test_parent_chain():
    c = PrefixCache("no_defense", 100)
    a = list(range(32))
    b = list(range(100, 116)) + list(range(16, 32))
    c.access(req(a + [0]))
    assert c.access(req(b + [0]))["cached_tokens"] == 0


def test_oracle_block_respects_readers():
    t = list(range(64))
    labels = dict(ends=[32, 64], labels=[N, D])
    c = PrefixCache("oracle_block", 100)
    c.access(req(t + [1], role="Doctor", **labels))
    assert c.access(req(t + [1], role="Nurse", **labels))["cached_tokens"] == 32
    assert c.access(req(t + [1], role="Doctor", **labels))["cached_tokens"] == 64


def test_no_defense_counts_violations():
    t = list(range(64))
    labels = dict(ends=[32, 64], labels=[N, D])
    c = PrefixCache("no_defense", 100)
    c.access(req(t + [1], role="Doctor", **labels))
    r = c.access(req(t + [1], role="Nurse", **labels))
    assert r["cached_tokens"] == 64 and r["violating_tokens"] == 32


def test_label_block_takes_narrow_label_mid_block():
    t = list(range(64))
    c = PrefixCache("label_key", 100)
    c.access(req(t + [1], role="Doctor", ends=[40, 65], labels=[N, D]))
    r = c.access(req(t + [1], role="Nurse", ends=[40, 65], labels=[N, N]))
    assert r["cached_tokens"] == 32


def test_oracle_token_granularity():
    t = list(range(40))
    labels = dict(ends=[37, 41], labels=[N, D])
    c = PrefixCache("oracle_token", 100)
    c.access(req(t + [1], role="Doctor", **labels))
    assert c.access(req(t + [1], role="Nurse", **labels))["cached_tokens"] == 37


def test_lru_evicts_tail_blocks_of_oldest_first():
    c = PrefixCache("no_defense", 3)
    a = list(range(48))
    b = list(range(1000, 1032))
    c.access(req(a + [0]))
    c.access(req(b + [0]))
    assert c.access(req(a + [0]))["cached_tokens"] == 16


def test_simulate_totals():
    t = list(range(33))
    s = simulate([req(t), req(t)], "no_defense", 100)
    assert s["prompt_tokens"] == 66 and s["cached_tokens"] == 32


def test_oracle_checks_stored_readers_not_requester_labels():
    t = list(range(48))
    c = PrefixCache("oracle_block", 100)
    c.access(req(t + [1], role="Doctor", ends=[49], labels=[D]))
    r = c.access(req(t + [1], role="Nurse", ends=[49], labels=[N]))
    assert r["cached_tokens"] == 0
    assert c.access(req(t + [1], role="Nurse", ends=[49], labels=[N]))["cached_tokens"] == 48


def test_no_defense_flags_implicit_flow_hit():
    t = list(range(48))
    c = PrefixCache("no_defense", 100)
    c.access(req(t + [1], role="Doctor", ends=[49], labels=[D]))
    r = c.access(req(t + [1], role="Nurse", ends=[49], labels=[N]))
    assert r["cached_tokens"] == 48 and r["violating_tokens"] == 48


def test_role_salt_shares_within_role_only():
    c = PrefixCache("role_salt", 100)
    t = list(range(64))
    c.access(req(t, user="a", role="Doctor"))
    assert c.access(req(t, user="b", role="Doctor"))["cached_tokens"] == 48
    assert c.access(req(t, user="c", role="Nurse"))["cached_tokens"] == 0


def test_readerset_salt_uses_whole_prompt_label():
    c = PrefixCache("readerset_salt", 100)
    t = list(range(64))
    c.access(req(t + [1], role="Doctor", ends=[32, 65], labels=[N, D]))
    # Same tokens but the nurse's prompt is all {Doctor, Nurse}: different whole-prompt label, no shared prefix.
    assert c.access(req(t + [1], role="Nurse", ends=[32, 65], labels=[N, N]))["cached_tokens"] == 0
    assert c.access(req(t + [1], role="Doctor", ends=[32, 65], labels=[N, D]))["cached_tokens"] == 64


def test_solidarity_flags_on_first_cross_user_hit_then_stops():

    c = make_cache("solidarity", 100)
    t = list(range(64))
    c.access(req(t + [1], user="owner"))
    assert c.access(req(t + [1], user="a"))["cached_tokens"] == 64  # first other user: flags and reuses
    # Flagged entries: another user reuses the first flagged block only, then recomputes its own copy.
    assert c.access(req(t + [1], user="b"))["cached_tokens"] == 16
    assert c.access(req(t + [1], user="b"))["cached_tokens"] == 64  # its private copies from block 1 on
    assert c.access(req(t + [1], user="owner"))["cached_tokens"] == 64


def test_safekv_pii_isolates_from_first_pii_span():
    c = PrefixCache("safekv_pii", 100)
    t = list(range(80))
    a = Request(t, "a", "Doctor", [], [], 0, None, 32)
    b = Request(t, "b", "Doctor", [], [], 0, None, 32)
    c.access(a)
    assert c.access(b)["cached_tokens"] == 32


def test_solidarity_private_copies_do_not_bypass_flags():

    c = make_cache("solidarity", 100)
    head, secret, wrong = list(range(48)), list(range(100, 116)), list(range(200, 216))
    c.access(req(head + secret + [1], user="victim"))
    c.access(req(head + wrong + [1], user="att"))           # flags the head on the way
    c.access(req(head + wrong + [2], user="att"))           # stops at the flagged head, private copies after it
    assert c.access(req(head + secret + [1], user="att"))["cached_tokens"] < 64


R3 = frozenset({"Doctor", "Nurse", "Recept"})


def test_reader_alias_lets_a_reader_above_reuse_but_not_below():
    t = list(range(64)) + [1]

    c = make_cache("label_alias", 100)
    c.access(req(t, user="r", role="Recept", ends=[65], labels=[R3]))
    assert c.access(req(t, user="d", role="Doctor", ends=[65], labels=[D]))["cached_tokens"] == 64
    c = make_cache("label_alias", 100)
    c.access(req(t, user="d", role="Doctor", ends=[65], labels=[D]))
    assert c.access(req(t, user="r", role="Recept", ends=[65], labels=[R3]))["cached_tokens"] == 0


def test_reader_alias_stops_where_the_reader_leaves_the_label():

    t = list(range(64)) + [1]
    c = make_cache("label_alias", 100)
    c.access(req(t, user="d", role="Doctor", ends=[32, 65], labels=[N, D]))
    assert c.access(req(t, user="n", role="Nurse", ends=[65], labels=[N]))["cached_tokens"] == 32


def test_reader_alias_evicts_whole_blocks():

    c = make_cache("label_alias", 4)
    c.access(req(list(range(64)) + [1], user="r", role="Recept", ends=[65], labels=[R3]))
    c.access(req(list(range(100, 164)) + [1], user="x", role="Recept", ends=[65], labels=[R3]))
    assert len(c.blocks) == 4 and all(b in c.blocks for v in c.index.values() for b in v)
    assert c.access(req(list(range(64)) + [1], user="d", role="Doctor", ends=[65], labels=[D]))["cached_tokens"] == 0


def test_refresh_only_when_every_key_holder_may_see_the_hit():
    from pacache.sim.refresh import attack_trial
    # With refresh on every hit, a flood reveals whether the doctor touched the target; with the
    # label-scoped refresh the target's survival does not depend on it.
    outcomes = {pol: {attack_trial(pol, s, 120) for s in range(40)}
                for pol in ("label_alias_refreshall", "label_alias", "label_alias_norefresh")}
    assert (True, True) in outcomes["label_alias_refreshall"] and (False, False) in outcomes["label_alias_refreshall"]
    assert all(hit is False for _, hit in outcomes["label_alias"])
    assert outcomes["label_alias_norefresh"] == outcomes["label_alias"]


def test_copy_on_up_hit_hides_the_choice_from_lower_roles():
    # With copy-on-up-hit, a doctor's hit on a receptionist's block is served from a fresh copy, so
    # the receptionist's blocks (what survives, in what order) and the doctor's allocations match a miss.
    from pacache.sim.refresh import attack_trial
    assert all(hit is False for _, hit in {attack_trial("label_alias_copy", s, 120) for s in range(40)})

    t = list(range(64)) + [1]
    other = list(range(32)) + list(range(500, 532)) + [1]  # same template blocks, a patient nobody primed

    def world(doctor_tokens, policy="label_alias_copy"):
        c = make_cache(policy, 6)
        c.access(req(t, user="r", role="Recept", ends=[65], labels=[R3]))
        got = c.access(req(doctor_tokens, user="d", role="Doctor", ends=[65], labels=[frozenset({"Doctor"})]))
        c.access(req(list(range(900, 932)) + [1], user="r", role="Recept", ends=[33], labels=[R3]))  # flood
        order = [bid for bid, v in c.blocks.items() if "Recept" in v[2]]
        probe = c.access(req(t, user="r", role="Recept", ends=[65], labels=[R3]))["cached_tokens"]
        return got["cached_tokens"], order, probe

    hit_x, order_x, probe_x = world(t)
    hit_y, order_y, probe_y = world(other)
    assert hit_x == 64 and hit_y == 32
    assert order_x == order_y and probe_x == probe_y
    # Without the copy, the doctor allocates fewer blocks when it hits the primed patient, and the flood leaves more.
    assert world(t, "label_alias")[2] != world(other, "label_alias")[2]
