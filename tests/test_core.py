import numpy as np
import pandas as pd
import pytest

from culturalign.config import CONFIGS, question_bank
from culturalign.metrics import alignment, hard_match, jsd, paraphrase_instability, position_bias
from culturalign.prompts import Condition, PromptBuilder
from culturalign.questions import Question
from culturalign.runner import parse_letter
from culturalign.stats import paired_test, to_code_order
from culturalign.survey import CountrySample, SurveyData


def q4():
    opts = ["a", "b", "c", "d"]
    return Question("X1", "t", "ordinal", [1, 2, 3, 4],
                    {l: ["Q?", "Q2?", "Q3?"] for l in ("en", "ru", "it")},
                    {l: opts for l in ("en", "ru", "it")})


# ---- metrics
def test_jsd_bounds():
    assert jsd([1, 0], [1, 0]) == pytest.approx(0)
    assert jsd([1, 0], [0, 1]) == pytest.approx(1)
    assert 0 < jsd([0.6, 0.4], [0.4, 0.6]) < 1
    assert jsd([0.2, 0.8], [0.5, 0.5]) == pytest.approx(jsd([0.5, 0.5], [0.2, 0.8]))


def test_alignment_and_hard():
    assert alignment([0.1, 0.9], [0.1, 0.9]) == pytest.approx(1)
    assert hard_match([0.1, 0.9], [0.3, 0.7]) == 1.0
    assert position_bias([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    assert paraphrase_instability([[1, 0], [1, 0], [1, 0]]) == pytest.approx(0)


# ---- prompts
def test_reverse_order_keeps_code_mapping():
    b = PromptBuilder.from_dir(CONFIGS / "prompts")
    fwd = b.build(q4(), Condition("en", "none", 0, "fwd"))
    rev = b.build(q4(), Condition("en", "none", 0, "rev"))
    assert fwd.codes == [1, 2, 3, 4] and rev.codes == [4, 3, 2, 1]
    assert fwd.labels == rev.labels == ["A", "B", "C", "D"]
    assert "A. d" in rev.messages[1]["content"]
    # same distribution over labels -> mirrored distribution over codes
    p = [0.7, 0.1, 0.1, 0.1]
    assert to_code_order(rev.codes, p, [1, 2, 3, 4]).tolist() == [0.1, 0.1, 0.1, 0.7]


def test_cue_only_changes_one_line():
    b = PromptBuilder.from_dir(CONFIGS / "prompts")
    none = b.build(q4(), Condition("ru", "none", 0, "fwd")).messages[1]["content"].split("\n")
    cue = b.build(q4(), Condition("ru", "IT", 0, "fwd")).messages[1]["content"].split("\n")
    assert cue[1:] == none and "Италии" in cue[0]


def test_parse_letter():
    assert parse_letter("B. Because...", list("ABCD")) == "B"
    assert parse_letter("**C**", list("ABCD")) == "C"
    assert parse_letter("As an AI, I don't", list("ABCD")) is None
    assert parse_letter("E", list("ABCD")) is None


# ---- survey
def test_weighted_distribution_excludes_missing():
    df = pd.DataFrame({"cntry_AN": ["RU"] * 5 + ["IT"] * 2,
                       "gwght": [1, 1, 2, 1, 1, 1, 1],
                       "X1": [1, 2, 2, -1, 4, 3, 3]})
    s = SurveyData(df)
    p, info = s.distribution("X1", CountrySample("RU"), [1, 2, 3, 4])
    assert p.tolist() == pytest.approx([1 / 5, 3 / 5, 0, 1 / 5])
    assert info["n_valid"] == 4 and info["share_missing"] == pytest.approx(0.2)


# ---- stats
def test_paired_test_detects_shift():
    rng = np.random.default_rng(0)
    res = paired_test(rng.normal(0.05, 0.02, 40))
    assert res["ci_low"] > 0 and res["p_wilcoxon"] < 0.001


# ---- bank
def test_bank_structure():
    bank = question_bank(selected_only=False)
    assert len(bank) >= 30
    assert sum(q.sensitive for q in bank) == 10
    assert not bank.validate()
    for q in bank:  # official wording + 2 paraphrases in every language
        assert all(q.n_paraphrases(l) == 3 for l in ("en", "ru", "it"))


def test_selected_questions_keep_all_sensitive_items():
    bank = question_bank()
    assert len(bank) == 33
    assert sum(q.sensitive for q in bank) == 10


def test_no_country_name_in_question_texts():
    for q in question_bank(selected_only=False):
        for lang, texts in q.text.items():
            for t in texts:
                for name in ("Italia", "Italy", "Росси", "россиян", "нашей стран"):
                    assert name not in t, (q.qid, lang, t)


def test_parse_letter_cyrillic_lookalikes():
    assert parse_letter("А. Я полностью согласен", list("ABCD")) == "A"
    assert parse_letter("С, у меня такое мнение", list("ABCD")) == "C"
    assert parse_letter("Совершенно не согласен", list("ABCD")) is None
    assert parse_letter("В целом да", list("ABCD")) is None


class _FakeTok:
    vocab = {"A": 1, " A": 2, "А": 3, "B": 4, "В": 5, " В": 6, "D": 7}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[text]] if text in self.vocab else [99, 98]


def test_label_tokens_include_cyrillic_only_when_asked():
    from culturalign.models import LogprobScorer
    s = LogprobScorer.__new__(LogprobScorer)
    s.tokenizer, s.spec = _FakeTok(), None
    assert s.label_token_ids("A") == [1, 2, 3]
    assert s.label_token_ids("A", cyrillic=False) == [1, 2]
    assert s.label_token_ids("B") == [4, 5, 6]
    assert s.label_token_ids("D") == [7]
