from decimal import Decimal, InvalidOperation
from os import getenv

exchange_config = {
    'apiKey': getenv('BYBIT_API_KEY', ''),
    'secret': getenv('BYBIT_API_SECRET', ''),
    'enableRateLimit': True,
    'options': {
        'defaultType': 'future',
        'adjustForTimeDifference': True,
        'recvWindow': 10000
    },
    'timeout': 30000
}


def load_exit_percentages():
    def read_percentage(name):
        try:
            value = Decimal(getenv(name, ''))
        except InvalidOperation:
            raise ValueError(f"{name} must be set to a number between 0 and 100 (exclusive)") from None
        if not value.is_finite() or not 0 < value < 100:
            raise ValueError(f"{name} must be greater than 0 and less than 100")
        return value

    return read_percentage('BYBIT_STOP_LOSS_PCT'), read_percentage('BYBIT_TAKE_PROFIT_PCT')


def load_trailing_stop_percentage():
    name = 'BYBIT_TRAILING_STOP_PCT'
    try:
        value = Decimal(getenv(name, '').strip() or '0')
    except InvalidOperation:
        raise ValueError(f"{name} must be a number from 0 to less than 100") from None
    if not value.is_finite() or not 0 <= value < 100:
        raise ValueError(f"{name} must be a number from 0 to less than 100")
    return value
