import pytest

from docugraph.keywords import KeywordConfig, passage_weights, query_weights, token_id, tokenize


def test_tokens_are_lowercase_unicode_words_without_stemming_or_stopwords():
    assert tokenize("Die Netz-LED blinkt, 0,5 bis 1 Sekunde: HDMI 2.0 für C27G5*T*") == [
        "die", "netz", "led", "blinkt", "0", "5", "bis", "1", "sekunde",
        "hdmi", "2", "0", "für", "c27g5", "t",
    ]  # fmt: skip
    assert tokenize("Lagertemperatur") != tokenize("Temperatur")  # compounds stay whole


def test_token_ids_are_stable_unsigned_32_bit_values():
    # A fixed value: stored vectors must match questions in later processes.
    assert token_id("hdmi") == 3036161690
    assert 0 <= token_id("für") < 2**32
    assert token_id("hdmi") != token_id("dvi")


def test_passage_weights_follow_bm25_term_frequency_saturation():
    config = KeywordConfig(k1=1.2, b=0.75, avg_len=4)
    weights = passage_weights("HDMI hdmi port cable", config)  # 4 tokens = avg_len
    by_token = dict(zip(weights.indices, weights.values, strict=True))

    # At average length the norm is k1: weight = tf * (k1 + 1) / (tf + k1).
    assert by_token[token_id("hdmi")] == pytest.approx(2 * 2.2 / (2 + 1.2))
    assert by_token[token_id("port")] == pytest.approx(2.2 / (1 + 1.2))
    assert weights.indices == sorted(weights.indices)


def test_longer_passages_get_lower_weights_for_the_same_term_count():
    config = KeywordConfig(avg_len=4)
    short = passage_weights("HDMI port", config)
    long = passage_weights("HDMI port " + "word " * 20, config)

    def hdmi(weights):
        return dict(zip(weights.indices, weights.values, strict=True))[token_id("hdmi")]

    assert hdmi(long) < hdmi(short)


def test_query_weights_count_each_distinct_token_once():
    weights = query_weights("HDMI hdmi port?")

    assert sorted(weights.indices) == sorted([token_id("hdmi"), token_id("port")])
    assert weights.values == [1.0, 1.0]
    assert query_weights("?!").indices == []
    assert passage_weights("", KeywordConfig()).indices == []
