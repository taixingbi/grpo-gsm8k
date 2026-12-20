import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gsm8k_utils import (extract_gold, extract_pred, normalize_number,
                         correctness_reward, format_reward, to_grpo_example)


def test_gold():
    assert extract_gold("blah\n#### 1,234") == "1234"
    assert extract_gold("x #### -3") == "-3"
    assert extract_gold("no answer") is None


def test_normalize():
    assert normalize_number("$18.00") == "18"
    assert normalize_number("0.50") == "0.5"
    assert normalize_number("abc") is None


def test_pred_priority():
    assert extract_pred("2+2=4\n#### 4") == ("4", True)
    assert extract_pred("so \\boxed{12}") == ("12", False)
    assert extract_pred("the answer is 7 apples") == ("7", False)
    assert extract_pred("#### 3 then #### 5") == ("5", True)
    assert extract_pred("") == (None, False)


def test_rewards_conversational():
    comps = [[{"role": "assistant", "content": "work\n#### 72"}],
             [{"role": "assistant", "content": "answer is 72"}],
             [{"role": "assistant", "content": "#### 71"}]]
    assert correctness_reward(comps, gold=["72"] * 3) == [1.0, 1.0, 0.0]
    assert format_reward(comps) == [0.2, 0.0, 0.2]


def test_example():
    ex = to_grpo_example({"question": "Q?", "answer": "r\n#### 10"})
    assert ex["gold"] == "10" and ex["prompt"][-1]["content"] == "Q?"
