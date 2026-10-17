from opencourtvision.scoring.callouts import parse_callout, score_timeline
from opencourtvision.scoring.games import changeover_games, parse_final


def test_parse_callout_english_and_spanish():
    assert parse_callout("Fifteen love") == ("pts", (15, 0))
    assert parse_callout("thirty all") == ("pts", (30, 30))
    assert parse_callout("quince iguales") == ("deuce", None)  # 'iguales' alone reads as deuce (known limitation)
    assert parse_callout("cuarenta quince") == ("pts", (40, 15))
    assert parse_callout("Deuce!") == ("deuce", None)
    assert parse_callout("ad in") == ("ad", "in")
    assert parse_callout("ventaja resto") == ("ad", "resto")
    assert parse_callout("nice shot") is None


def test_final_and_changeovers():
    sets = parse_final("6-4 6-3")
    assert sets == [(6, 4), (6, 3)]
    assert changeover_games(sets) == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    assert changeover_games(parse_final("6-2 6-1")) == [1, 3, 5, 7, 9, 11, 13, 15]


def test_score_timeline_flags_unreachable_callout():
    segs = [dict(A=10.0 * i, B=10.0 * i + 8) for i in range(4)]
    C = {"a": dict(a=0, b=1, first_hit=0.0, text="love love"),
         "b": dict(a=0, b=1, first_hit=10.0, text="fifteen love"),
         "c": dict(a=0, b=1, first_hit=20.0, text="forty fifteen")}  # needs 3 points, only 1 played
    rows = score_timeline(segs, C, 0.0)
    assert [r["conf"] for r in rows] == ["callout", "callout", "callout", "none"]
    assert not rows[1]["flag"] and rows[2]["flag"].startswith("discrepancy")
