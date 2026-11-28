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


def load_exchange_config(*, testnet=False, demo=False, dry_run=False):
    if testnet and demo:
        raise ValueError("Choose either Testnet or Demo Trading")
    config = dict(exchange_config)
    if dry_run:
        config.pop('apiKey', None)
        config.pop('secret', None)
    elif testnet or demo:
        prefix = 'BYBIT_TESTNET' if testnet else 'BYBIT_DEMO'
        key_name = f'{prefix}_API_KEY'
        secret_name = f'{prefix}_API_SECRET'
        config['apiKey'] = getenv(key_name, '').strip()
        config['secret'] = getenv(secret_name, '').strip()
        if not config['apiKey'] or not config['secret']:
            raise ValueError(f"Set {key_name} and {secret_name} for trading in this environment")
    return config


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
