import pytest

from financial_analyst_agent import pricing
from financial_analyst_agent.llm import load_models_config
from financial_analyst_agent.pricing import PricingError, cost_usd, model_prices

PRICES = """
version: 'test'
models:
  paid-model: {input_usd_per_1m: 0.10, output_usd_per_1m: 0.50}
  local-model: {free: true}
  broken-model: {input_usd_per_1m: 0.10}
"""


@pytest.fixture
def prices(tmp_path):
    path = tmp_path / 'pricing.yaml'
    path.write_text(PRICES, encoding='utf-8')
    yield path
    pricing.load_pricing.cache_clear()


def test_cost_is_input_plus_output_per_million(prices):
    # 3000 * 0.10 / 1e6 + 200 * 0.50 / 1e6 = 0.0003 + 0.0001
    assert cost_usd('paid-model', 3000, 200, prices) == pytest.approx(0.0004)


def test_free_model_costs_zero(prices):
    assert cost_usd('local-model', 10_000, 10_000, prices) == 0


def test_unknown_model_is_an_error_not_zero(prices):
    with pytest.raises(PricingError, match='no price'):
        cost_usd('other-model', 1, 1, prices)


def test_incomplete_price_is_an_error(prices):
    with pytest.raises(PricingError, match='output_usd_per_1m'):
        model_prices('broken-model', prices)


def test_every_model_profile_has_a_price():
    for settings in load_models_config()['profiles'].values():
        model_prices(settings['model'])


def test_paid_prices_have_source_and_date():
    for model, entry in pricing.load_pricing()['models'].items():
        if not entry.get('free'):
            assert entry['source_url'].startswith('https://'), model
            assert entry['retrieved'], model
