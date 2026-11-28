import argparse
import sys
import asyncio
import ccxt.async_support as ccxt_async
import logging
from config import exchange_config, load_exit_percentages, load_trailing_stop_percentage
from logging_config import *
from fetcher import fetch_markets, get_top_symbols, fetch_min_amounts, get_data_async
from model_loader import load_lstm_model_func, load_random_forest_model_func
from trainer import train_lstm_model, train_random_forest_model_wrapper
from predictor import Signal, predict_signal_ensemble
from trade_manager import get_real_balance, manage_position

if sys.platform.startswith('win'):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

async def main(dry_run=False, symbol=None):
    config = dict(exchange_config)
    if dry_run:
        config.pop('apiKey', None)
        config.pop('secret', None)
    else:
        try:
            stop_loss_pct, take_profit_pct = load_exit_percentages()
            trailing_stop_pct = load_trailing_stop_percentage()
        except ValueError as e:
            logging.error("Cannot start trading: %s", e)
            return 1
    async_exchange = ccxt_async.bybit(config)
    try:
        markets = await fetch_markets(async_exchange)
        excluded_symbols = ['UNFIUSDT', 'TIAUSDT']
        all_symbols = [
            market['symbol'] for market in markets.values()
            if market.get('quote') == 'USDT' and market.get('active') and market.get('type') == 'swap' and market['symbol'] not in excluded_symbols
        ]
        if symbol is not None:
            if symbol not in all_symbols:
                raise ValueError(f"Not an active USDT swap: {symbol}")
            top_symbols = [symbol]
        else:
            top_symbols = await get_top_symbols(async_exchange, all_symbols)
        if not top_symbols:
            raise RuntimeError("No eligible Bybit markets found")
        if not dry_run:
            min_amounts = await fetch_min_amounts(async_exchange, top_symbols, markets)
        lstm_model, lstm_scaler = await asyncio.to_thread(load_lstm_model_func)
        rf_model, rf_scaler = await asyncio.to_thread(load_random_forest_model_func)
        if lstm_model is None or lstm_scaler is None:
            lstm_model, lstm_scaler = await train_lstm_model(async_exchange, top_symbols)
            if lstm_model is None or lstm_scaler is None:
                raise RuntimeError("Failed to load or train LSTM")
            # A new LSTM scaler changes the features consumed by Random Forest.
            rf_model = None
        if rf_model is None or rf_scaler is None:
            rf_model, rf_scaler = await train_random_forest_model_wrapper(
                top_symbols, async_exchange, lstm_scaler
            )
            if rf_model is None or rf_scaler is None:
                raise RuntimeError("Failed to load or train Random Forest")

        async def trade_signals():
            while True:
                if not dry_run:
                    usdt_balance = await get_real_balance(async_exchange)
                    if usdt_balance is None:
                        logging.warning("Failed to get USDT balance. Retrying in 5 seconds.")
                        await asyncio.sleep(5)
                        continue
                analyzed = 0
                for symbol in top_symbols:
                    try:
                        df = await get_data_async(async_exchange, symbol, timeframe='15m')
                        if df is not None:
                            signal = predict_signal_ensemble(df, lstm_model, lstm_scaler,
                                                             rf_model, rf_scaler)
                            if signal is not None:
                                analyzed += 1
                                if dry_run:
                                    logging.info("Dry run: %s signal=%s", symbol, signal.name.lower())
                                elif signal in (Signal.BUY, Signal.SELL):
                                    await manage_position(async_exchange, symbol, signal,
                                                          usdt_balance, min_amounts,
                                                          stop_loss_pct=stop_loss_pct,
                                                          take_profit_pct=take_profit_pct,
                                                          trailing_stop_pct=trailing_stop_pct)
                                else:
                                    logging.info("Skipping %s: models disagree", symbol)
                    except Exception as e:
                        logging.error(f"Error processing signal for {symbol}: {e}")
                if dry_run:
                    logging.info("Dry run: analyzed %d/%d markets", analyzed, len(top_symbols))
                    return int(analyzed != len(top_symbols))
                await asyncio.sleep(60)

        return await trade_signals()
    except KeyboardInterrupt:
        logging.info("Interrupt signal received. Shutting down...")
    except Exception as e:
        logging.error(f"Error in main loop: {e}")
        return 1
    finally:
        await async_exchange.close()
        logging.info("Program terminated")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Run one scan using public data only')
    parser.add_argument('--symbol', help='Scan only this CCXT symbol in dry-run mode')
    args = parser.parse_args()
    if args.symbol and not args.dry_run:
        parser.error('--symbol requires --dry-run')
    sys.exit(asyncio.run(main(dry_run=args.dry_run, symbol=args.symbol)))
