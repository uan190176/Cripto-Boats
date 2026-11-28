import asyncio
import json
import logging
import math
import time
from decimal import Decimal
import aiofiles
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

async def log_trade(trade):
    try:
        async with aiofiles.open('trades_log.json', 'a') as f:
            await f.write(json.dumps(trade) + '\n')
    except Exception as e:
        logging.error(f"Error logging trade: {e}")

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


async def manage_position(exchange, symbol, signal, usdt_balance, min_amounts,
                          *, stop_loss_pct, take_profit_pct):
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
        signal_pred = signal
        if signal_pred == Signal.BUY:
            try:
                order = await exchange.create_market_buy_order(symbol, position_size, params)
                if order.get('status') != 'closed' or order.get('average') is None:
                    logging.error(
                        f"Order not closed for {symbol}. Order details: {order}")
                    return
                entry_price = order.get('average', None)
                if entry_price is None:
                    entry_price = await fetch_average_price(exchange, symbol)
                if entry_price is not None:
                    trade = {
                        'symbol': symbol,
                        'action': 'buy',
                        'amount': position_size,
                        'price': entry_price,
                        'timestamp': current_time
                    }
                    await log_trade(trade)
                    logging.info(
                        f"Opened long position for {symbol} at price {entry_price}")
            except Exception as e:
                logging.error(f"Error opening long position for {symbol}: {e}")
        elif signal_pred == Signal.SELL:
            try:
                order = await exchange.create_market_sell_order(symbol, position_size, params)
                if order.get('status') != 'closed' or order.get('average') is None:
                    logging.error(
                        f"Order not closed for {symbol}. Order details: {order}")
                    return
                entry_price = order.get('average', None)
                if entry_price is None:
                    entry_price = await fetch_average_price(exchange, symbol)
                if entry_price is not None:
                    trade = {
                        'symbol': symbol,
                        'action': 'sell',
                        'amount': position_size,
                        'price': entry_price,
                        'timestamp': current_time
                    }
                    await log_trade(trade)
                    logging.info(
                        f"Opened short position for {symbol} at price {entry_price}")
            except Exception as e:
                logging.error(f"Error opening short position for {symbol}: {e}")
        async with lock:
            last_trade_time[symbol] = current_time
    except Exception as e:
        logging.error(f"Error managing position for {symbol}: {e}")

async def fetch_average_price(exchange, symbol):
    try:
        ticker = await exchange.fetch_ticker(symbol)
        average_price = ticker.get('average', None)
        if average_price is not None and isinstance(average_price, (int, float)):
            return average_price
        last_price = ticker.get('last', None)
        return last_price if isinstance(last_price, (int, float)) else None
    except Exception as e:
        logging.error(f"Error fetching average price for {symbol}: {e}")
        return None
