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
