"""Settlement detail text shows the payout with 2 decimals (like the rest of the reports).

Covers picks.settle_item (hypothetical / picks report) and publish.build_picks (settled
daily_picks ticket).  Minimal fakes only; no database fixtures.
"""
import json
import sqlite3

import pytest

from hkjc import picks, publish


# ------------------------------------------------------------------ picks.settle_item
class _FakeData:
    """Single race 1 with results; combo_outcome is faked so only the text path matters."""

    def idx(self, rn):
        return {"dummy": True}

    def scr(self, rn):
        return set()

    def mr_rows(self, pool, rn):
        return []

    def fav(self, rn):
        return None


def _single_item(unit):
    leg = {"race_no": 1, "selections": [1]}
    return {"kind": "single", "pool": "WIN", "unit_stake": unit, "legs": [leg], "legs_raw": [leg]}


@pytest.mark.parametrize("factor, unit, n_win, expect", [
    (449.8, 10.0, 1, "中 1 注，派彩 $4,498.00"),
    (18.162, 10.0, 1, "中 1 注，派彩 $181.62"),
    (2.15, 10.0, 1, "中 1 注，派彩 $21.50"),
])
def test_settle_item_hit_detail_two_decimals(monkeypatch, factor, unit, n_win, expect):
    monkeypatch.setattr(picks.st, "leg_combos", lambda leg: [(1,)])
    monkeypatch.setattr(picks.bets, "combo_outcome", lambda pool, c, idx, scr: ("win", factor, None))
    r = picks.settle_item(_single_item(unit), _FakeData())
    assert r["detail"] == expect
    assert r["hit"] is True and r["n_win"] == n_win


def test_settle_item_miss_and_refund_unchanged(monkeypatch):
    monkeypatch.setattr(picks.st, "leg_combos", lambda leg: [(1,)])
    monkeypatch.setattr(picks.bets, "combo_outcome", lambda pool, c, idx, scr: ("lose", 0.0, None))
    assert picks.settle_item(_single_item(10.0), _FakeData())["detail"] == "冇中"
    monkeypatch.setattr(picks.bets, "combo_outcome", lambda pool, c, idx, scr: ("refund", 1.0, None))
    assert picks.settle_item(_single_item(10.0), _FakeData())["detail"] == "退款"


# ------------------------------------------------------------------ publish.build_picks
def _ticket(key, payout, n_win):
    return {"status": "settled", "payout": payout, "profit": payout - 10.0,
            "detail": json.dumps({"n_winning_units": n_win, "notes": {"pick_key": key}})}


def _stored(keys):
    items = [{"key": k, "status": "bought", "kind": "single", "race_no": 1, "races": [1], "stake": 10.0,
              "legs": [{"race_no": 1, "selections": [{"horse_no": 1}]}]} for k in keys]
    return {"items": items}


def test_build_picks_settled_detail_two_decimals(monkeypatch):
    cases = {"a": (4498.0, 1), "b": (181.62, 1), "c": (21.5, 2), "d": (0.0, 0)}
    monkeypatch.setattr(publish, "_stored_picks", lambda conn, d, v: _stored(cases))
    monkeypatch.setattr(publish, "_pick_tickets",
                        lambda conn, d, v: {k: _ticket(k, p, n) for k, (p, n) in cases.items()})
    monkeypatch.setattr(publish, "_picks_run", lambda conn, d, v: None)
    monkeypatch.setattr(picks, "DBData", lambda conn, d, v: None)
    races = [{"race_no": 1, "result": True, "horses": [{"horse_no": 1, "horse_name": "X"}]}]
    out = publish.build_picks(sqlite3.connect(":memory:"), "2099-01-01", "ST", races)
    det = {k: it["result"]["detail"] for k, it in zip(cases, out["items"])}
    assert det["a"] == "中 1 注，派彩 $4,498.00"
    assert det["b"] == "中 1 注，派彩 $181.62"
    assert det["c"] == "中 2 注，派彩 $21.50"
    assert det["d"] == "冇中"
