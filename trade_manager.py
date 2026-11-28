import asyncio
import json
import logging
import math
import time
from decimal import Decimal
from pathlib import Path
import aiofiles
from ccxt import NetworkError, OrderNotFound
from fetcher import get_data_async
from predictor import Signal

last_trade_time = {}
lock = asyncio.Lock()

async def get_real_balance(exchange):
    try:
        balance = await exchange.fetch_balance()
        usdt_balance = balance.get('USDT', {}).get('free', 0)
        if usdt_balance == 0:
            logging.warning("USDT balance is zero or not found.")
        return usdt_balance
    except Exception as e:
        logging.error(f"Error fetching real balance: {e}")
        return None

async def calculate_position_size(exchange,
                                  symbol,
                                  usdt_balance,
                                  risk_percentage=0.3,
                                  min_amount=0):
    try:
        if usdt_balance <= 0:
            return None
        ticker = await exchange.fetch_ticker(symbol)
        current_price = ticker.get('last', None)
        if not isinstance(current_price, (int, float)) or current_price <= 0:
            logging.error(f"Current price for {symbol} is missing")
            return None
        order_budget = usdt_balance * (risk_percentage / 100)
        position_size = order_budget / current_price
        position_size = float(exchange.amount_to_precision(symbol, position_size))
        if position_size <= 0 or position_size < min_amount:
            logging.info("Skipping %s: size %s does not satisfy the minimum %s",
                         symbol, position_size, min_amount)
            return None
        logging.info(
            "Calculated position size for %s: %s (order budget: %s USDT)",
            symbol, position_size, order_budget
        )
        return position_size
    except Exception as e:
        logging.error(f"Error calculating position size for {symbol}: {e}")
        return None

async def log_trade(trade, runtime_dir=Path('.')):
    try:
        async with aiofiles.open(runtime_dir / 'trades_log.json', 'a') as f:
            await f.write(json.dumps(trade) + '\n')
        return True
    except Exception as e:
        logging.error(f"Error logging trade: {e}")
        return False

async def has_open_position(exchange, symbol):
    positions = await exchange.fetch_positions([symbol])
    if not isinstance(positions, list):
        raise ValueError("Expected a list of positions")
    for position in positions:
        position_symbol = position.get('symbol')
        if not position_symbol:
            raise ValueError("Position has no symbol")
        if position_symbol != symbol:
            continue
        contracts = float(position['contracts'])
        if not math.isfinite(contracts):
            raise ValueError("Position size is not finite")
        if contracts != 0:
            return True
    return False

def attached_exit_params(exchange, symbol, signal, price, stop_loss_pct, take_profit_pct):
    reference = Decimal(str(price))
    direction = 1 if signal == Signal.BUY else -1
    stop = reference * (1 - direction * stop_loss_pct / 100)
    target = reference * (1 + direction * take_profit_pct / 100)
    stop_price = exchange.price_to_precision(symbol, str(stop))
    target_price = exchange.price_to_precision(symbol, str(target))
    lower, upper = sorted((Decimal(stop_price), Decimal(target_price)))
    if not 0 < lower < reference < upper:
        raise ValueError("TP/SL prices do not bracket the reference price after market rounding")
    return {
        'stopLoss': {'triggerPrice': stop_price},
        'takeProfit': {'triggerPrice': target_price},
        'tpslMode': 'Full',
        'slOrderType': 'Market',
        'tpOrderType': 'Market',
        'slTriggerBy': 'LastPrice',
        'tpTriggerBy': 'LastPrice',
    }


async def wait_for_entry_fill(exchange, symbol, order):
    order_id = order.get('id')
    for attempt in range(6):
        status = order.get('status')
        filled = order.get('filled')
        average = order.get('average')
        if status in ('closed', 'canceled', 'expired', 'rejected'):
            if status != 'closed' and filled == 0:
                return None
            if (filled is not None and math.isfinite(filled) and filled > 0
                    and average is not None and math.isfinite(average) and average > 0):
                return order
        if not order_id or attempt == 5:
            break
        if attempt:
            await asyncio.sleep(1)
        try:
            order = await exchange.fetch_order(order_id, symbol, {'acknowledged': True})
        except (OrderNotFound, NetworkError):
            continue
        if order.get('id') != order_id:
            raise ValueError("Bybit returned a different entry order")
    raise RuntimeError("Bybit did not confirm the entry fill")


async def set_trailing_stop(exchange, symbol, signal, order, percentage):
    idx = int(order['info']['positionIdx'])
    side = 'long' if signal == Signal.BUY else 'short'
    if idx not in (0, 1 if signal == Signal.BUY else 2):
        raise ValueError("Entry position index does not match the order side")
    fill_price = Decimal(str(order['average']))
    if not fill_price.is_finite() or fill_price <= 0:
        raise ValueError("Invalid entry fill price")
    distance = exchange.price_to_precision(symbol, format(fill_price * percentage / 100, 'f'))
    if Decimal(distance) <= 0:
        raise ValueError("Trailing stop distance rounds to zero")
    market = exchange.market(symbol)
    if not (market.get('linear') or market.get('inverse')):
        raise ValueError("Trailing stop requires a linear or inverse market")
    for attempt in range(5):
        if attempt:
            await asyncio.sleep(1)
        try:
            positions = await exchange.fetch_positions([symbol])
        except NetworkError:
            continue
        if any(position.get('symbol') == symbol and position.get('side') == side
               and (position.get('info') or {}).get('positionIdx') in (idx, str(idx))
               and (position.get('contracts') or 0) > 0 for position in positions):
            await exchange.privatePostV5PositionTradingStop({
                'category': 'linear' if market.get('linear') else 'inverse',
                'symbol': market['id'],
                'positionIdx': idx,
                'tpslMode': 'Full',
                'trailingStop': distance,
            })
            logging.info("Bybit accepted trailing stop for %s at a distance of %s", symbol, distance)
            return
    raise RuntimeError("Bybit did not confirm the newly opened position")


async def manage_position(exchange, symbol, signal, usdt_balance, min_amounts,
                          *, stop_loss_pct, take_profit_pct, trailing_stop_pct=0,
                          runtime_dir=Path('.')):
    if signal not in (Signal.BUY, Signal.SELL):
        return
    TRADE_COOLDOWN = 60
    current_time = time.time()
    async with lock:
        last_time = last_trade_time.get(symbol, 0)
        if current_time - last_time < TRADE_COOLDOWN:
            return
    try:
        min_amount = min_amounts.get(symbol)
        position_size = await calculate_position_size(exchange,
                                                       symbol,
                                                       usdt_balance,
                                                       min_amount=0.1 if min_amount is None else min_amount)
        if position_size is None:
            return
        df = await get_data_async(exchange, symbol, timeframe='15m', limit=100)
        if df is None:
            return
        ticker = await exchange.fetch_ticker(symbol)
        price = ticker.get('last', None)
        if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            logging.error("Invalid reference price for %s", symbol)
            return
        if usdt_balance < (position_size * price):
            logging.warning(
                f"Insufficient USDT balance for {symbol}. Required: {position_size * price}, Available: {usdt_balance}"
            )
            return
        params = attached_exit_params(exchange, symbol, signal, price, stop_loss_pct, take_profit_pct)
        try:
            if await has_open_position(exchange, symbol):
                logging.info("Skipping %s: an open position already exists", symbol)
                return
        except Exception as e:
            logging.warning("Skipping %s: could not verify open positions: %s", symbol, e)
            return
        action = 'buy' if signal == Signal.BUY else 'sell'
        submit_order = (exchange.create_market_buy_order if signal == Signal.BUY
                        else exchange.create_market_sell_order)
        try:
            order = await submit_order(symbol, position_size, params)
        finally:
            async with lock:
                last_trade_time[symbol] = current_time
        try:
            filled_order = await wait_for_entry_fill(exchange, symbol, order)
        except Exception as e:
            logging.warning("Could not verify entry for %s (order %s): %s", symbol, order.get('id'), e)
            return
        if filled_order is None:
            logging.info("Entry order for %s had no fill (order %s)", symbol, order.get('id'))
            return
        await log_trade({
            'symbol': symbol,
            'action': action,
            'order_id': filled_order.get('id'),
            'amount': filled_order['filled'],
            'price': filled_order['average'],
            'timestamp': current_time,
        }, runtime_dir)
        logging.info("Entry filled for %s: %s at %s", symbol, action, filled_order['average'])
        if trailing_stop_pct:
            try:
                await set_trailing_stop(exchange, symbol, signal, filled_order, trailing_stop_pct)
            except Exception as e:
                logging.warning("Could not confirm trailing stop for %s (entry %s): %s",
                                symbol, filled_order.get('id'), e)
    except Exception as e:
        logging.error(f"Error managing position for {symbol}: {e}")
