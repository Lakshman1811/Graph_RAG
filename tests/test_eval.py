import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import eval_judge  # noqa: E402
import evaluate  # noqa: E402


def verdicts(choice):
    return {c: choice for c in eval_judge.CRITERIA}


def test_tally_maps_answer_positions_back_to_methods():
    # Order A shows local as answer A; order B shows global as answer A.
    judgments = {
        "local>global|A|q1": verdicts("A"),    # local wins
        "local>global|B|q1": verdicts("B"),    # answer B is local -> local wins
        "local>global|A|q2": verdicts("tie"),
        "local>global|B|q2": verdicts("A"),    # answer A is global -> global wins
    }
    cell = eval_judge.tally(judgments)["local>global"]["overall"]
    assert (cell["local"], cell["global"], cell["tie"], cell["n"]) == (2, 1, 1, 4)
    assert cell["local_win_rate"] == 0.625


def test_tally_position_bias_cancels_out():
    # A judge that always picks answer A gives each method exactly 50%
    judgments = {f"naive_rag>local|{o}|q{i}": verdicts("A") for i in range(5) for o in ("A", "B")}
    cell = eval_judge.tally(judgments)["naive_rag>local"]["comprehensiveness"]
    assert cell["naive_rag_win_rate"] == 0.5


def test_substantive_filter_rejects_reference_lists():
    prose = "Bees forage on clover and alfalfa fields in early summer. " * 40
    assert evaluate.substantive(prose, n_entities=6)
    assert not evaluate.substantive(prose, n_entities=2)
    assert not evaluate.substantive("12, 34. 56; 78 (1999) pp. 4-9 " * 100, n_entities=10)
