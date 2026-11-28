import asyncio
from collections import defaultdict
from decimal import Decimal
import json
import logging
from pathlib import Path

from ccxt import OrderNotFound

from trade_manager import log_trade


HISTORY_WINDOW_MS = 7 * 24 * 60 * 60 * 1000 - 1
EXIT_REASONS = {
    'StopLoss': 'stop_loss',
    'PartialStopLoss': 'stop_loss',
    'TakeProfit': 'take_profit',
    'PartialTakeProfit': 'take_profit',
    'TrailingStop': 'trailing_stop',
    'TrailingProfit': 'trailing_stop',
}


def read_journal(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as journal:
        return [json.loads(line) for line in journal if line.strip()]


async def bybit_history(method, market_id, start, end):
    for window_start in range(start, end + 1, HISTORY_WINDOW_MS + 1):
        params = {'category': 'linear', 'symbol': market_id, 'startTime': window_start,
                  'endTime': min(end, window_start + HISTORY_WINDOW_MS), 'limit': 100}
        cursors = set()
        while True:
            result = (await method(params))['result']
            for row in result['list']:
                yield row
            cursor = result.get('nextPageCursor')
            if not cursor:
                break
            if cursor in cursors:
                raise RuntimeError('Bybit repeated a history cursor')
            cursors.add(cursor)
            params['cursor'] = cursor


def find_closing_fills(executions, entry):
    """Trace only the position opened by this journal entry."""
    fills = sorted((row for row in executions if row['execType'] == 'Trade'),
                   key=lambda row: (int(row['execTime']), int(row.get('seq') or 0)))
    side = 'Buy' if entry['action'] == 'buy' else 'Sell'
    entry_fills = [i for i, row in enumerate(fills) if row['orderId'] == entry['order_id']
                   and row['side'] == side and Decimal(row.get('closedSize') or '0') == 0]
    remaining = Decimal(str(entry['amount']))
    if not entry_fills or sum(Decimal(fills[i]['execQty']) for i in entry_fills) != remaining:
        return {}

    exits = defaultdict(list)
    for row in fills[entry_fills[-1] + 1:]:
        size = Decimal(row.get('closedSize') or '0')
        if row['side'] == side or not 0 < size <= remaining:
            # A separate entry or an oversized exit makes attribution ambiguous.
            break
        exits[row['orderId']].append(row)
        remaining -= size
        if not remaining or size != Decimal(row['execQty']):
            break
    return exits


def exit_reason(fill):
    create_type = fill.get('createType', '')
    return (EXIT_REASONS.get(fill.get('stopOrderType'))
            or EXIT_REASONS.get(create_type.removeprefix('CreateBy'))
            or ('manual' if create_type == 'CreateByUser' else 'unknown'))


async def closing_order_finished(exchange, symbol, market_id, order_id):
    try:
        order = await exchange.fetch_order(order_id, symbol, {'acknowledged': True})
    except OrderNotFound:
        response = await exchange.privateGetV5OrderHistory({
            'category': 'linear', 'symbol': market_id, 'orderId': order_id,
        })
        return any(row['orderId'] == order_id and row['orderStatus'] in (
            'Filled', 'Cancelled', 'PartiallyFilledCanceled', 'Rejected', 'Deactivated'
        ) for row in response['result']['list'])
    return order.get('id') == order_id and order.get('status') in ('closed', 'canceled', 'expired', 'rejected')


async def reconcile_entry(exchange, runtime_dir, entry, already_logged):
    symbol = entry['symbol']
    market = exchange.market(symbol)
    if not market.get('linear') or market.get('settle') != 'USDT':
        return
    market_id = market['id']
    start = max(0, int(entry['timestamp'] * 1000) - 60_000)
    end = exchange.milliseconds()
    executions = {row['execId']: row async for row in bybit_history(
        exchange.privateGetV5ExecutionList, market_id, start, end)}
    exits = find_closing_fills(executions.values(), entry)
    if not exits.keys() - already_logged.keys():
        return
    pnl_by_order = {row['orderId']: row async for row in bybit_history(
        exchange.privateGetV5PositionClosedPnl, market_id, start, end)}

    remaining = Decimal(str(entry['amount']))
    for order_id, fills in exits.items():
        size = sum(Decimal(row['closedSize']) for row in fills)
        if order_id in already_logged:
            if already_logged[order_id] != entry['order_id']:
                break
            remaining -= size
            continue
        pnl = pnl_by_order.get(order_id)
        if not pnl or Decimal(pnl['closedSize']) != size:
            break  # The exchange's PnL report may arrive after the fills.
        if not await closing_order_finished(exchange, symbol, market_id, order_id):
            break
        reasons = {exit_reason(row) for row in fills}
        remaining -= size
        recorded = await log_trade({
            'event': 'exit',
            'symbol': symbol,
            'action': 'close',
            'entry_order_id': entry['order_id'],
            'order_id': order_id,
            'reason': reasons.pop() if len(reasons) == 1 else 'unknown',
            'price': float(Decimal(pnl['avgExitPrice'])),
            'amount': float(size),
            'pnl': float(Decimal(pnl['closedPnl'])),
            'pnl_currency': market['settle'],
            'position_closed': remaining == 0,
            'timestamp': max(int(row['execTime']) for row in fills) / 1000,
        }, runtime_dir)
        if not recorded:
            break
        already_logged[order_id] = entry['order_id']


async def reconcile_closed_positions(exchange, runtime_dir=Path('.')):
    try:
        rows = await asyncio.to_thread(read_journal, runtime_dir / 'trades_log.json')
    except (OSError, ValueError) as e:
        logging.warning("Could not read trade journal for exit reconciliation: %s", e)
        return

    logged = {row['order_id']: row['entry_order_id'] for row in rows if row.get('event') == 'exit'}
    completed = {row['entry_order_id'] for row in rows
                 if row.get('event') == 'exit' and row.get('position_closed')}
    entries = {row['order_id']: row for row in rows if row.get('action') in ('buy', 'sell')
               and row.get('order_id') and row['order_id'] not in completed}
    for entry in entries.values():
        try:
            await reconcile_entry(exchange, runtime_dir, entry, logged)
        except Exception as e:
            logging.warning("Could not reconcile exit for %s (entry %s): %s",
                            entry['symbol'], entry['order_id'], e)
