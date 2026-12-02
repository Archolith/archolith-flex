import pytest

from archolith_flex.cost import Rates, Usage, cost_usd, reservation_usd, usage_from_response

LUNA = Rates(input=.05, cached_input=.005, output=.25, cache_write_30m=.0625, cache_write_12h=.125)


def responses(**details):
    return {"usage": {"input_tokens": 1000, "output_tokens": 200,
                      "output_tokens_details": {"reasoning_tokens": 50}, "input_tokens_details": details}}


def test_responses_usage_with_cached_and_cache_writes_priced_exactly():
    usage = usage_from_response(responses(cached_tokens=300, cache_write_tokens=100,
                                          cache_write_tokens_details={"ttl_30m_tokens": 40, "ttl_12h_tokens": 60}))
    assert usage == Usage(1000, 300, 40, 60, 200, 50)
    expected = (600 * .05 + 300 * .005 + 40 * .0625 + 60 * .125 + 200 * .25) / 1e6
    assert cost_usd(usage, LUNA) == pytest.approx(expected, rel=1e-12)


def test_cache_write_without_lifetime_uses_the_higher_rate():
    usage = usage_from_response(responses(cache_write_tokens=100))
    assert usage.cache_write_12h == 100
    assert cost_usd(usage, LUNA) == pytest.approx((900 * .05 + 100 * .125 + 200 * .25) / 1e6)


def test_chat_usage():
    resp = {"usage": {"prompt_tokens": 500, "completion_tokens": 100,
                      "prompt_tokens_details": {"cached_tokens": 200},
                      "completion_tokens_details": {"reasoning_tokens": 10}}}
    usage = usage_from_response(resp)
    assert usage == Usage(500, 200, 0, 0, 100, 10)
    assert cost_usd(usage, LUNA) == pytest.approx((300 * .05 + 200 * .005 + 100 * .25) / 1e6)


@pytest.mark.parametrize("resp", [
    {"usage": {"input_tokens": 100, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 101}}},
    {"usage": {"prompt_tokens": 100, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 101}}},
    {"usage": {"input_tokens": -1, "output_tokens": 1}},
    {"usage": {"input_tokens": 10, "output_tokens": 1,
               "input_tokens_details": {"cache_write_tokens": 5,
                                        "cache_write_tokens_details": {"ttl_1d_tokens": 5}}}},
    {"usage": {"input_tokens": 10, "output_tokens": 1,
               "input_tokens_details": {"cache_write_tokens": 5,
                                        "cache_write_tokens_details": {"ttl_30m_tokens": 4}}}},
    {"usage": {"input_tokens": 10, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 6,
                                                                               "cache_write_tokens": 5}}},
    {"usage": {"foo": 1}},
    {},
])
def test_inconsistent_usage_raises_value_error(resp):
    with pytest.raises(ValueError):
        usage_from_response(resp)


def test_cache_write_rate_missing_raises():
    with pytest.raises(ValueError, match="cache_write_30m"):
        cost_usd(Usage(100, 0, 10, 0, 1), Rates(.05, .005, .25))


def test_reservation_is_an_upper_bound_for_a_realistic_request():
    request = {"model": "m", "input": "word " * 4000, "max_output_tokens": 2000, "service_tier": "flex"}
    # ~5 bytes/word is far above the ~1.3 tokens/word real tokenizers give; actual usage is well within bounds.
    usage = Usage(input_tokens=5200, cached_tokens=1000, cache_write_30m=0, cache_write_12h=4000,
                  output_tokens=2000, reasoning_tokens=1500)
    assert reservation_usd(request, LUNA) >= cost_usd(usage, LUNA)


def test_reservation_output_cap_sources():
    import json
    base = {"input": "x"}
    def expected(request, tokens):
        return (len(json.dumps(request).encode()) * .125 + tokens * .25) / 1e6
    for field in ("max_completion_tokens", "max_output_tokens"):
        request = {**base, field: 10}
        assert reservation_usd(request, LUNA) == pytest.approx(expected(request, 10))
    assert reservation_usd(base, LUNA, default_output_tokens=10) == pytest.approx(expected(base, 10))
    with pytest.raises(ValueError):
        reservation_usd(base, LUNA)
