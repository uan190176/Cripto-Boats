from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import sys

from exit_journal import read_journal


REASON_LABELS = {
    'stop_loss': 'Stop-loss',
    'take_profit': 'Take-profit',
    'trailing_stop': 'Trailing stop',
    'manual': 'Manual',
    'unknown': 'Unknown',
}


@dataclass
class Totals:
    pnl: Decimal = Decimal(0)
    wins: int = 0
    losses: int = 0
    breakeven: int = 0

    def add(self, pnl):
        self.pnl += pnl
        if pnl > 0:
            self.wins += 1
        elif pnl < 0:
            self.losses += 1
        else:
            self.breakeven += 1

    @property
    def count(self):
        return self.wins + self.losses + self.breakeven

    @property
    def win_rate(self):
        return Decimal(self.wins) * 100 / self.count if self.count else Decimal(0)


def summarize_closed_trades(rows):
    pnl_by_entry = defaultdict(Decimal)
    final_reason = {}
    seen_exits = set()
    for row in rows:
        if row.get('event') != 'exit' or row['order_id'] in seen_exits:
            continue
        seen_exits.add(row['order_id'])
        if row['pnl_currency'] != 'USDT':
            raise ValueError("The report requires all exit PnL values to be in USDT")
        pnl = Decimal(str(row['pnl']))
        if not pnl.is_finite():
            raise ValueError("The journal contains a non-finite exit PnL")
        entry_id = row['entry_order_id']
        pnl_by_entry[entry_id] += pnl
        if row.get('position_closed') is True:
            reason = row.get('reason')
            final_reason[entry_id] = reason if reason in REASON_LABELS else 'unknown'

    total = Totals()
    by_reason = defaultdict(Totals)
    for entry_id, reason in final_reason.items():
        pnl = pnl_by_entry[entry_id]
        total.add(pnl)
        by_reason[reason].add(pnl)
    return total, by_reason


def print_trade_report(journal_path):
    try:
        total, by_reason = summarize_closed_trades(read_journal(journal_path))
    except (OSError, InvalidOperation, ValueError, KeyError, TypeError) as e:
        print(f"Could not read trade report: {e}", file=sys.stderr)
        return 1
    print(f"Journal: {journal_path}")
    print(f"Closed trades: {total.count}")
    print(f"Total PnL: {total.pnl:f} USDT")
    print(f"Wins: {total.wins} | Losses: {total.losses} | Breakeven: {total.breakeven}")
    print(f"Win rate: {total.win_rate:.2f}%")
    if by_reason:
        print("By final exit reason:")
        for reason, label in REASON_LABELS.items():
            if reason in by_reason:
                stats = by_reason[reason]
                print(f"  {label}: {stats.count} | Wins: {stats.wins} | Losses: {stats.losses}"
                      f" | Breakeven: {stats.breakeven} | PnL: {stats.pnl:f} USDT")
    return 0
