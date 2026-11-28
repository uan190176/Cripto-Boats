"""Public, read-only Bybit data for the two-hour signal study."""
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

SYMBOLS = ('BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT')
BAR_MS = 15 * 60 * 1000
DAY_MS = 96 * BAR_MS
START = pd.Timestamp('2026-07-15', tz='UTC')
TEST_START = pd.Timestamp('2026-09-03', tz='UTC')
VALIDATION_DAYS = 7
END = pd.Timestamp('2026-10-15', tz='UTC')
COLUMNS = ('open', 'high', 'low', 'close', 'volume')


def milliseconds(timestamp):
    return int(timestamp.timestamp() * 1000)


def market_data(endpoint, **params):
    url = f'https://api.bybit.com/v5/market/{endpoint}?{urlencode(params)}'
    with urlopen(url, timeout=20) as response:
        data = json.load(response)
    if data['retCode'] != 0:
        raise RuntimeError(f"Bybit {endpoint}: {data['retMsg']}")
    return data['result']['list']


def fetch_funding(symbol, start, end):
    rows = market_data('funding/history', category='linear', symbol=symbol,
                       startTime=start, endTime=end - 1, limit=200)
    if not rows or len(rows) == 200:
        raise ValueError(f"Missing or truncated funding history for {symbol}")
    return sorted((int(row['fundingRateTimestamp']), float(row['fundingRate'])) for row in rows)


def fetch_symbol(symbol):
    start, end = map(milliseconds, (START, END))
    bars = []
    for low in range(start, end, 1000 * BAR_MS):
        high = min(low + 1000 * BAR_MS, end)
        bars.extend(row[:6] for row in market_data('kline', category='linear', symbol=symbol,
                                                  interval='15', start=low, end=high - 1, limit=1000))
    funding = []
    for low in range(milliseconds(TEST_START), end, 7 * DAY_MS):
        high = min(low + 7 * DAY_MS, end)
        funding.extend(fetch_funding(symbol, low, high))
    return {'bars': sorted(bars, key=lambda row: int(row[0])), 'funding': sorted(funding)}


def load_symbol(symbol, cache):
    path = cache / f'{symbol}.json'
    if not path.is_file():
        raw = fetch_symbol(symbol)
        path.write_text(json.dumps(raw, separators=(',', ':')), encoding='utf-8')
    else:
        raw = json.loads(path.read_text(encoding='utf-8'))
    bars = raw['bars']
    if [int(row[0]) for row in bars] != list(range(milliseconds(START), milliseconds(END), BAR_MS)):
        raise ValueError(f"Missing, duplicated or unordered candles for {symbol}")
    prices = pd.DataFrame([[float(x) for x in row[1:]] for row in bars], columns=COLUMNS,
                          index=pd.to_datetime([int(row[0]) for row in bars], unit='ms', utc=True))
    funding = pd.Series({pd.to_datetime(t, unit='ms', utc=True): rate for t, rate in raw['funding']}, dtype=float)
    if not len(funding) or len(funding) != len(raw['funding']) or not funding.index.isin(prices.index).all():
        raise ValueError(f"Duplicate or missing funding timestamps for {symbol}")
    return prices, funding


def load_first_validation_funding(symbol, cache):
    start = milliseconds(TEST_START - pd.Timedelta(days=VALIDATION_DAYS))
    end = milliseconds(TEST_START)
    path = cache / f'{symbol}-validation-funding.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else fetch_funding(symbol, start, end)
    timestamps = [row[0] for row in rows]
    if not rows or timestamps != sorted(set(timestamps)) or any(
            ts < start or ts >= end or ts % BAR_MS for ts in timestamps):
        raise ValueError(f"Invalid validation funding history for {symbol}")
    if not path.exists():
        path.write_text(json.dumps(rows), encoding='utf-8')
    return pd.Series([row[1] for row in rows], index=pd.to_datetime(timestamps, unit='ms', utc=True))


if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    import sys
    cache = Path(sys.argv[1]); cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as pool:
        for symbol, (prices, funding) in zip(SYMBOLS, pool.map(lambda s: load_symbol(s, cache), SYMBOLS)):
            print(f'{symbol}: {len(prices)} candles, {len(funding)} funding entries', flush=True)
