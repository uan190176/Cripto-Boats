import argparse
import sys
import asyncio
import ccxt.async_support as ccxt_async
import logging
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlsplit
from config import load_exchange_config, load_exit_percentages, load_trailing_stop_percentage
from logging_config import configure_logging
from exit_journal import reconcile_closed_positions
from fetcher import fetch_markets, get_top_symbols, fetch_min_amounts, get_data_async
from model_loader import load_lstm_model_func, load_random_forest_model_func
from trainer import train_lstm_model, train_random_forest_model_wrapper
from predictor import Signal, predict_signal_ensemble
from trade_manager import get_real_balance, manage_position
from trade_report import print_trade_report

if sys.platform.startswith('win'):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def runtime_directory(*, testnet=False, demo=False):
    name = '.bybit-testnet' if testnet else '.bybit-demo' if demo else '.'
    return Path.cwd() / name


def prepare_runtime(runtime_dir):
    runtime_dir.mkdir(exist_ok=True)
    models = ('lstm_trading_model.h5', 'lstm_scaler.pkl')
    source_dir = Path(__file__).resolve().parent
    if all((source_dir / name).is_file() for name in models) and not any(
            (runtime_dir / name).exists() for name in models):
        for name in models:
            copyfile(source_dir / name, runtime_dir / name)


async def main(dry_run=False, symbol=None, *, testnet=False, demo=False):
    try:
        config = load_exchange_config(testnet=testnet, demo=demo, dry_run=dry_run)
        if not dry_run:
            stop_loss_pct, take_profit_pct = load_exit_percentages()
            trailing_stop_pct = load_trailing_stop_percentage()
        runtime_dir = runtime_directory(testnet=testnet, demo=demo)
        if testnet or demo:
            prepare_runtime(runtime_dir)
        configure_logging(runtime_dir)
    except (ValueError, OSError) as e:
        logging.error("Cannot start bot: %s", e)
        return 1
    async_exchange = ccxt_async.bybit(config)
    try:
        if testnet:
            async_exchange.set_sandbox_mode(True)
        elif demo:
            async_exchange.enable_demo_trading(True)
        mode = 'Testnet' if testnet else 'Demo Trading' if demo else 'Mainnet'
        if testnet or demo:
            expected_host = 'api-testnet.bybit.com' if testnet else 'api-demo.bybit.com'
            api_urls = async_exchange.urls['api']
            endpoints = (urlsplit(async_exchange.implode_hostname(url)) for url in api_urls.values())
            if not {'public', 'private'} <= api_urls.keys() or any(
                    (endpoint.scheme, endpoint.hostname) != ('https', expected_host)
                    for endpoint in endpoints):
                raise RuntimeError(f"CCXT did not switch all Bybit API endpoints to {mode}")
        logging.info("Bybit %s mode (%s)", mode,
                     'public data only' if dry_run else 'trading')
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
        lstm_model, lstm_scaler = await asyncio.to_thread(load_lstm_model_func, runtime_dir)
        rf_model, rf_scaler = await asyncio.to_thread(load_random_forest_model_func, runtime_dir)
        if lstm_model is None or lstm_scaler is None:
            lstm_model, lstm_scaler = await train_lstm_model(async_exchange, top_symbols, runtime_dir)
            if lstm_model is None or lstm_scaler is None:
                raise RuntimeError("Failed to load or train LSTM")
            # A new LSTM scaler changes the features consumed by Random Forest.
            rf_model = None
        if rf_model is None or rf_scaler is None:
            rf_model, rf_scaler = await train_random_forest_model_wrapper(
                top_symbols, async_exchange, lstm_scaler, runtime_dir
            )
            if rf_model is None or rf_scaler is None:
                raise RuntimeError("Failed to load or train Random Forest")

        async def trade_signals():
            while True:
                if not dry_run:
                    await reconcile_closed_positions(async_exchange, runtime_dir)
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
                                                          trailing_stop_pct=trailing_stop_pct,
                                                          runtime_dir=runtime_dir)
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Run one scan using public data only')
    modes.add_argument('--report', action='store_true', help='Report closed trades from the local journal')
    environments = parser.add_mutually_exclusive_group()
    environments.add_argument('--testnet', action='store_true', help='Use Bybit Testnet instead of Mainnet')
    environments.add_argument('--demo', action='store_true', help='Use Bybit Demo Trading instead of Mainnet')
    parser.add_argument('--symbol', help='Scan only this CCXT symbol in dry-run, Testnet, or Demo Trading mode')
    args = parser.parse_args()
    if args.report:
        if args.symbol:
            parser.error('--symbol cannot be used with --report')
        journal = runtime_directory(testnet=args.testnet, demo=args.demo) / 'trades_log.json'
        sys.exit(print_trade_report(journal))
    if args.symbol and not (args.dry_run or args.testnet or args.demo):
        parser.error('--symbol requires --dry-run, --testnet, or --demo')
    sys.exit(asyncio.run(main(dry_run=args.dry_run, symbol=args.symbol, testnet=args.testnet, demo=args.demo)))
