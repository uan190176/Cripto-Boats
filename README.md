![Logo](https://s3.timeweb.cloud/68597a50-pictrace/photo_2024-11-12_03-23-43.jpg)

-----------------

<div align="center">
  <h3>
    <a href="https://github.com/Solrikk/CryptoBoat/blob/main/README.md">⭐English⭐</a> |
    <a href="https://github.com/Solrikk/CryptoBoat/blob/main/docs/readme/README_RU.md">Russian</a> |
    <a href="https://github.com/Solrikk/CryptoBoat/blob/main/docs/readme/README_GE.md">German</a> |
    <a href="https://github.com/Solrikk/CryptoBoat/blob/main/docs/readme//README_JP.md">Japanese</a> |
    <a href="https://github.com/Solrikk/CryptoBoat/blob/main/docs/readme/README_KR.md">Korean</a> |
    <a href="https://github.com/Solrikk/CryptoBoat/blob/main/docs/readme/README_CN.md">Chinese</a>
  </h3>
</div>

## ⚠️ IMPORTANT DISCLAIMER ⚠️
### This trading bot is currently in EXPERIMENTAL/BETA testing phase. By using this software:
1. **Cryptocurrency Trading Risks:** You acknowledge that trading cryptocurrencies involves substantial risks, including the potential loss of your invested capital.
2. **Technological Limitations:** The bot utilizes Artificial Intelligence and Machine Learning (AI/ML) models that are still undergoing testing and improvements. This may lead to unforeseen errors or inaccurate signals.
3. **Liability for Losses:** You accept full responsibility for any financial losses that may occur as a result of using this bot.
4. **No Guarantee of Performance:** Past performance does not guarantee future results. The cryptocurrency market is highly volatile and can change rapidly.
5. **Capital Management:** Trade only with funds you can afford to lose. Do not invest money that is necessary for your living expenses or other essential purposes.
6. **No Financial Advice:** This software is NOT financial advice. Use it at your own risk and consult with professional financial advisors before making investment decisions.

# Small-Boats 🚀

----

## Overview 📊

**CryptoBoat** is a **semi-automated cryptocurrency trading system** that emphasizes manual control over key trading decisions while managing multiple positions simultaneously. Unlike fully automated bots, this strategy allows you to:

[![Visitors](https://api.visitorbadge.io/api/visitors?path=https%3A%2F%2Fgithub.com%2FSolrikk%2FSmall-Boats&label=Views&countColor=%232ccce4)](https://visitorbadge.io/status?path=https%3A%2F%2Fgithub.com%2FSolrikk%2FSmall-Boats)
[![GitHub stars](https://img.shields.io/github/stars/Solrikk/Small-Boats?style=flat&logo=github&color=yellow)](https://github.com/Solrikk/Small-Boats/stargazers)
[![Profile Views](https://komarev.com/ghpvc/?username=Solrikk&color=brightgreen&style=flat&label=Profile+Views)](https://github.com/Solrikk)
[![GitHub license](https://img.shields.io/github/license/Solrikk/Small-Boats?color=blue&style=flat)](https://github.com/Solrikk/Small-Boats/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.7%2B-blue?style=flat&logo=python)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-modern-green?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)


- Manually control Take-Profit and Stop-Loss levels
- Open multiple strategic positions across different assets
- Benefit from risk diversification through position spreading
- Offset potential losses with gains from other positions

## Technical Details 🔧

### AI Models Used
1. **LSTM (Long Short-Term Memory)**
   - Specialized neural network for time series prediction
   - Capable of learning long-term dependencies
   - Optimized for cryptocurrency price movement patterns
   - Uses multiple technical indicators for enhanced accuracy

![LSTM](https://github.com/Solrikk/Small-Boats/blob/main/assets/photo/41598_2019_55861_Fig1_HTML.png)

2. **Random Forest**
   - Ensemble learning algorithm
   - Combines multiple decision trees
   - Reduces overfitting through aggregation
   - Provides robust market trend predictions

![LSTM](https://github.com/Solrikk/Small-Boats/blob/main/assets/photo/057fdd00-3964-11ea-9859-07aa53d55407.png)

### Technical Indicators
- RSI (Relative Strength Index)
- EMA (Exponential Moving Average)
- MACD (Moving Average Convergence Divergence)
- Bollinger Bands
- Ichimoku Cloud
- VWAP (Volume Weighted Average Price)
- ATR (Average True Range)

## Performance Features 🎯

- Real-time market data processing
- Multi-timeframe analysis
- Advanced risk management system
- Position size optimization
- Automated entry/exit signals
- Portfolio rebalancing
- Custom indicator combinations

## Technical Architecture 🔧

### System Components
1. **Neural Networks**
   - LSTM Network: 2-layer bidirectional architecture
   - Input shape: (60, 18) - 60 timeframes, 18 features
   - Hidden layers: 100 units each with dropout (0.3)
   - Output: Binary classification (buy/sell signal)

2. **Random Forest Classifier**
   - Ensemble of 100 decision trees
   - Feature flattening: 1080 dimensions (60 timeframes × 18 features)
   - Class balancing with SMOTE
   - Parallel prediction processing

3. **Technical Indicators**
   - Price-based: EMA, Bollinger Bands, Ichimoku
   - Momentum: RSI, MACD, Stochastic
   - Volume: VWAP
   - Volatility: ATR

## Installation & Setup 🛠️

### Check startup without placing orders

From the repository root, use Python 3.12 and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --dry-run --symbol BTC/USDT:USDT
```

`--dry-run` reads public Bybit market data, prints `buy`, `sell` or `hold` and exits after one scan. It uses no API credentials and does not request balances or send orders. Without `--symbol`, the scan uses the usual market selection. Both models must agree on `buy` or `sell` for a trade. When they disagree, `hold` skips the order.

The first run trains both models and saves a compatible set under `.models-v2/` in the current environment's runtime directory. The old model files shipped in this repository cannot be used with the new preprocessing and labels. Training uses the selected markets, so run a single-market smoke test from a separate working directory if you plan to use different markets afterward.

Training uses closed 15-minute candles. The input is 60 consecutive candles and the label is whether the next candle closes above the last input candle. Roughly 60% of the time range is used for fitting, 20% for LSTM tuning and 20% for the final evaluation. Input windows cannot cross these time boundaries. Both scalers and SMOTE use the training period only. The final report logs accuracy and balanced accuracy on the later test period for each model.

Running `python main.py` without `--dry-run` selects the trading mode.

### Configure stop loss and take profit

Set both `BYBIT_STOP_LOSS_PCT` and `BYBIT_TAKE_PROFIT_PCT` in the bot process environment for trading mode. Each accepts a decimal percentage strictly between 0 and 100, with a decimal point and no `%` sign. For example, `1.5` means 1.5%. Trading mode exits if either value is missing or invalid. The dry run needs neither setting.

The bot attaches both exits to each new market entry in the same [Bybit order request](https://bybit-exchange.github.io/docs/v5/order/create-order). For a long, the stop is below the reference price and the target is above it. For a short, the levels are reversed. Both use `LastPrice` as the trigger and close the full position with a market order. The percentages are applied to the last price retrieved before entry. Market execution and price rounding can change the distance from the average fill price. If the rounded levels fail to bracket the reference price, the bot skips the entry. Existing positions are left alone.

### Configure the trailing stop

Set `BYBIT_TRAILING_STOP_PCT` to a percentage greater than 0 and less than 100, such as `1.5`. Use `0` or leave it unset to disable trailing for new entries. This setting does not cancel a trailing stop already on Bybit.

Once Bybit confirms that the entry filled and the position is open, the bot converts the percentage of the average fill price to a fixed price distance and sends it to [Bybit's Set Trading Stop endpoint](https://bybit-exchange.github.io/docs/v5/position/trading-stop). The trailing stop starts without a separate activation threshold. The request only sets the trailing stop. The fixed TP and SL are attached to the original entry, so they are submitted even if the trailing stop cannot be confirmed. Check the bot log for confirmation or an error.

### Verify orders on Bybit Testnet

First check Testnet market data and signals without credentials or orders:

```bash
python main.py --testnet --dry-run --symbol BTC/USDT:USDT
```

For an order test, create trading API credentials on [Bybit Testnet](https://testnet.bybit.com/) and fund that account with test USDT. Set `BYBIT_TESTNET_API_KEY` and `BYBIT_TESTNET_API_SECRET` in the bot process environment. Credentials from Mainnet and Bybit Demo Trading belong to other environments. Set both exit percentages and a positive trailing percentage to exercise all three protections. Example test settings:

```bash
BYBIT_STOP_LOSS_PCT=1.5 BYBIT_TAKE_PROFIT_PCT=3 BYBIT_TRAILING_STOP_PCT=1.5 \
  python main.py --testnet --symbol BTC/USDT:USDT
```

This command loops on one market. Wait for an agreed model signal and an entry fill, then check the position on the Testnet site for the two fixed exits and the trailing stop. The test balance must allow the bot's usual 0.3% order budget to meet the contract minimum. To observe each exit trigger, use a separate test position for each exit, since an exit can close the full position. Stop the bot if you want to prevent further entries while checking a position. Stopping the process leaves exchange orders and positions in place.

Testnet uses `api-testnet.bybit.com` and keeps models, logs and trade records under `.bybit-testnet/` in the working directory. The first run may train both models. With neither `--testnet` nor `--demo`, the client uses Mainnet. [Bybit API environments](https://bybit-exchange.github.io/docs/v5/guide#authentication)

### Verify orders in Bybit Demo Trading

Sign in to your regular Bybit account, switch to **Demo Trading**, then open **API** from the profile menu and create a Demo key with permission to read positions and place derivatives orders. Set `BYBIT_DEMO_API_KEY` and `BYBIT_DEMO_API_SECRET` in the bot process environment. Check that the Demo trading balance has enough simulated USDT for the usual 0.3% order budget to meet the contract minimum. [Bybit Demo Trading API guide](https://bybit-exchange.github.io/docs/v5/demo)

Check public market data without credentials or orders:

```bash
python main.py --demo --dry-run --symbol BTC/USDT:USDT
```

Then use your Demo credentials and set the exit percentages. Example settings for a test on one market:

```bash
BYBIT_STOP_LOSS_PCT=1.5 BYBIT_TAKE_PROFIT_PCT=3 BYBIT_TRAILING_STOP_PCT=1.5 \
  python main.py --demo --symbol BTC/USDT:USDT
```

Confirm the startup log shows `Bybit Demo Trading mode (trading)`. The bot waits for both models to agree. After an entry fills, check the position under **Positions** in Demo Trading for SL, TP and the trailing stop. Test each exit on a separate position to observe it trigger. `Ctrl+C` stops new signals from being processed and leaves existing orders and positions on Bybit.

Demo REST requests are restricted to `api-demo.bybit.com`. Models, logs and trade records are stored under `.bybit-demo/`. `--demo` and `--testnet` are mutually exclusive.

### Prerequisites
- Python 3.8+
- GPU recommended for faster model training
- Minimum 4GB RAM
- Bybit account with API access

### Step-by-Step Installation

1. **Initialize Project:**
```bash
git clone https://github.com/Solrikk/CryptoBoat.git
cd CryptoBoat
```

2. **Install Required Packages:**
```bash
pip install numpy pandas tensorflow scikit-learn ta ccxt matplotlib
```

3. **Configure the exchange for trading mode.** Set `BYBIT_API_KEY` and `BYBIT_API_SECRET` in the environment of the bot process. The bot does not read `.env` files directly. The dry run needs neither variable.

4. **Configure order sizing in `trade_manager.py`.**
```python
risk_percentage = 0.3  # Order budget as a percentage of free USDT
TRADE_COOLDOWN = 60   # Seconds between trades
```

### Running the Bot

1. **Initial Launch:**
```bash
python main.py
```

2. **Monitor Operations:**
- Check `trading_bot_derivatives.log` for real-time status
- Review `trades_log.json` for trade history

### System Architecture

```
Input Data → Feature Engineering → Model Prediction → Trading Logic
    ↓              ↓                    ↓               ↓
OHLCV Data → Technical Indicators → LSTM + RF → Position Management
```

### Performance Monitoring
- Log files track all operations
- Real-time balance updates
- Trade execution confirmations
- Error handling and reporting

### Risk Management
- Position sizing based on account balance
- The default order budget is 0.3% of free USDT. If the size falls below the market minimum, the bot skips the order.
- Before submitting an order, the bot checks Bybit for an open position in the same market. It skips the signal if a long or short is open or if the position check fails.
- Trade cooldown period: 60 seconds
- Automatic error recovery
- Multiple validation layers

### Error Handling
- Network disconnect protection
- API error recovery
- Invalid data detection
- Balance verification
- Order validation

## Usage Guide 📚

1. Start the Bot:
```bash
python main.py
```

2. Monitor the Logs:
- Check `trading_bot_derivatives.log` for detailed operation logs
- Review trade history in `trades_log.json`

During trading, the bot checks Bybit history for exits from positions whose entry order IDs are in the journal. An exit record includes the reason (`stop_loss`, `take_profit`, `trailing_stop`, `manual` or `unknown`), the execution price and closed amount, and Bybit's reported closed PnL in USDT. Partial closes are recorded per completed exit order. Use `position_closed` to tell whether the entire tracked position has closed. Older entry records without an order ID are skipped. Demo and Testnet use their own journals.

### Closed trade report

Run `python main.py --demo --report` for Demo Trading, `python main.py --testnet --report` for Testnet, or `python main.py --report` for Mainnet. Run from the directory that holds the corresponding journal. The command reads local data without API keys or network requests.

Each fully closed position counts as one trade. The report sums the USDT PnL of all its partial exits, counts wins and losses by that total, and groups trades by the reason of the final exit. Breakeven trades count in the win-rate denominator. Positions still open and closures missing from the local journal are excluded.

3. Configure Risk Parameters:
- Adjust position sizes in `calculate_position_size()`
- Modify the order budget percentage (default: 0.3%)
- Set custom stop-loss levels

⚠️ **Remember**: Past performance does not guarantee future results. Always trade responsibly and within your risk tolerance.

## Community & Support 🤝

- Join our community discussions
- Share your trading strategies
- Report issues and suggest improvements
- Help others get started

