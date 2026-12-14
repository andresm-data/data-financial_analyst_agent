"""Costo de lista de una llamada o pregunta, con los precios de config/pricing.yaml.

    cost_usd = input_tokens / 1e6 * input_usd_per_1m + output_tokens / 1e6 * output_usd_per_1m

Es el precio de lista (nivel Standard), sin descuento por tokens en caché: una
cota superior del costo real. Los modelos locales llevan `free: true` y cuestan
0 (sin contar electricidad ni hardware). Un modelo que no esté en el archivo
lanza `PricingError`: nunca cuesta 0 en silencio.
"""

from functools import cache
from pathlib import Path

import yaml

PRICING_FILE = Path(__file__).resolve().parent / 'config' / 'pricing.yaml'
PER_TOKENS = 1_000_000


class PricingError(ValueError):
    """Modelo sin precio en pricing.yaml, o precio mal escrito."""


@cache
def load_pricing(path: Path = PRICING_FILE) -> dict:
    with path.open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def pricing_version(path: Path = PRICING_FILE) -> str:
    return str(load_pricing(path)['version'])


def model_prices(model: str, path: Path = PRICING_FILE) -> tuple[float, float]:
    """(USD por millón de tokens de entrada, de salida) del modelo; (0, 0) si es gratis."""
    entry = (load_pricing(path).get('models') or {}).get(model)
    if entry is None:
        raise PricingError(
            f'Model {model!r} has no price in {path.name}; add it (or mark it free: true)'
        )
    if entry.get('free') is True:
        return 0.0, 0.0
    try:
        return float(entry['input_usd_per_1m']), float(entry['output_usd_per_1m'])
    except (KeyError, TypeError, ValueError) as exc:
        raise PricingError(
            f'Model {model!r} in {path.name} needs input_usd_per_1m and '
            f'output_usd_per_1m, or free: true'
        ) from exc


def cost_usd(model: str, input_tokens: int, output_tokens: int, path: Path = PRICING_FILE) -> float:
    """Costo de lista en USD de esos tokens con el precio del modelo."""
    price_in, price_out = model_prices(model, path)
    return input_tokens / PER_TOKENS * price_in + output_tokens / PER_TOKENS * price_out
