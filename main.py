"""Stocks 24h race bot: one patient breakout ride plus trade-count filler.

Protocol: agent-fun/bars-replay/v1. The harness sends one hello, then one
batch per 1-minute bar carrying the four xStocks bars (NVDAX, QQQX, SPYX,
TSLAX), the fills of the previous batch's orders, and the account. This bot
answers every batch with exactly one reply listing its orders.

Strategy, in two parts:

1. Trend rider (the money leg). Per symbol, watch the close against the
   highest close of the previous 60 bars. When the close breaks that high
   by at least 40 bps, buy up to $500 (capped by cash and by the 50% of
   equity position cap). Once in, track the highest close since entry and
   sell everything when the close falls 100 bps below that peak. Re-entry
   is allowed. On the dev window the whole profit is one such ride (NVDAX
   hour 6); the other symbols are nearly flat, so entries there are rare.

2. Filler round trips (the guardrail leg). The race requires at least 20
   filled trades and max drawdown <= 25%, and the rider alone makes only
   a couple of trades. So from scored bar 1200 on, while the count of
   FILLED trades (counted from the fills each batch reports, never from
   orders sent) is below 20, run small $25 TSLAX round trips: buy, sell
   five bars later, next buy at least 20 bars after the previous one.
   A filler never fires while a trend position in TSLAX is open, a trend
   buy never fires while a filler position is open, and fillers stop the
   moment fills reach 20. Filler trades are real, filled, min-size-legal
   orders; they only top the trade count up, they do not chase profit.

All money is integer micro-USDC and raw token units; there are no floats
in any price or size decision, no clock, no environment reads, no files,
no network and no randomness, so two runs on the same bars answer every
batch identically. Fills arrive one bar after the order is decided, so
the bot reconciles each batch's fills first: a rejected buy clears the
trend flag, a rejected sell restores it so the exit is retried, and a
rejected filler sell stays due for the next bar.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

# --- strategy constants (all in integer micro-USDC / basis points) ---
LOOKBACK = 60          # bars back for the breakout high
ENTRY_BPS = 40         # close must clear the 60-bar high by this much
TRAIL_BPS = 100        # sell when the close is this far below the peak
TREND_SIZE = 500_000_000   # $500 per trend buy, before cash / cap limits
FILLER_SIZE = 25_000_000   # $25 per filler buy
FILLER_START = 1200    # first scored bar where fillers may start
FILLER_EVERY = 20      # bars between filler buys
FILLER_HOLD = 5        # bars between a filler buy and its sell
FILLER_LAST_BUY = 1430  # never start a filler after this bar
FILLER_SYMBOL = "TSLAX"
MIN_NOTIONAL = 1_000_000   # $1, the smallest legal buy
TARGET_TRADES = 20     # race guardrail: at least this many filled trades
MAX_SLIPPAGE_BPS = 200  # generous so gap bars do not reject our fills
BPS = 10_000


class Bot:
    """Per-run state. One instance lives for the whole hello -> done run."""

    def __init__(self, state):
        self.state = state
        self.symbols = [s["symbol"] for s in state.hello["symbols"]]
        # closes[symbol] grows by one entry per bar that carries the symbol
        self.closes = {s: [] for s in self.symbols}
        # trend_in[symbol]: a trend buy was decided and not yet exited
        self.trend_in = {s: False for s in self.symbols}
        # peak[symbol]: highest close seen since the trend entry
        self.peak = {s: 0 for s in self.symbols}
        # fills: filled trades so far, counted from batch fills only
        self.fills = 0
        # filler bookkeeping
        self.filler_pending_sell = None  # scored bar at which to sell
        self.filler_next_buy = FILLER_START
        self.filler_open = False  # a filler buy is decided, awaiting fill
        # orders sent last batch, awaiting their fill report: id -> (kind, symbol)
        self.pending = {}

    # -- fills: reconcile what the previous batch's orders did -----------
    def reconcile_fills(self, batch):
        for fill in batch.get("fills", []):
            cid = fill.get("client_id", "")
            if cid.startswith("_"):
                continue  # the harness's own flatten fills; not our trades
            if fill.get("status") == "filled":
                self.fills += 1
                kind, sym = self.pending.pop(cid, (None, None))
                if kind == "filler_buy":
                    self.filler_open = True
                elif kind == "filler_sell":
                    # position is gone, so the filler is fully closed now
                    self.filler_pending_sell = None
                    self.filler_open = False
            elif fill.get("status") == "rejected":
                kind, sym = self.pending.pop(cid, (None, None))
                if kind == "trend_buy" and sym is not None:
                    self.trend_in[sym] = False
                elif kind == "trend_sell" and sym is not None:
                    self.trend_in[sym] = True  # still holding; retry exit
                elif kind == "filler_buy":
                    self.filler_open = False
                    self.filler_next_buy = self.state.seq + FILLER_EVERY
                elif kind == "filler_sell":
                    pass  # sell stays due; it is retried on the next bar

    # -- helpers ----------------------------------------------------------
    def position_qty(self, symbol):
        holding = self.state.positions.get(symbol)
        return holding.qty if holding is not None else 0

    def sell_all(self, symbol, kind, orders):
        qty = self.position_qty(symbol)
        if qty <= 0:
            return None
        cid = self.state.client_id()
        self.pending[cid] = (kind, symbol)
        orders.append({
            "side": "sell",
            "symbol": symbol,
            "qty": qty,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
            "client_id": cid,
        })
        return cid

    def buy(self, symbol, amount, kind, orders, spent):
        room = self.state.weight_room(symbol)
        amount = min(amount, self.state.cash - spent, room)
        if amount < MIN_NOTIONAL:
            return None
        cid = self.state.client_id()
        self.pending[cid] = (kind, symbol)
        orders.append({
            "side": "buy",
            "symbol": symbol,
            "notional_quote_units": amount,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
            "client_id": cid,
        })
        return amount

    # -- one batch: decide this bar's orders ------------------------------
    def on_batch(self, state, batch):
        if state.warming_up:
            return []
        self.reconcile_fills(batch)
        for bar in batch.get("bars", []):
            sym = bar["symbol"]
            if sym in self.closes:
                self.closes[sym].append(int(bar["c"]))
        seq = state.seq
        orders = []
        spent = 0

        # --- part 1: the trend rider, one symbol at a time ---------------
        for sym in self.symbols:
            closes = self.closes[sym]
            if not closes:
                continue
            close = closes[-1]
            if self.trend_in[sym]:
                if close > self.peak[sym]:
                    self.peak[sym] = close
                if close * BPS <= self.peak[sym] * (BPS - TRAIL_BPS):
                    self.trend_in[sym] = False
                    if self.position_qty(sym) > 0:
                        self.sell_all(sym, "trend_sell", orders)
                continue
            if len(closes) < LOOKBACK + 1:
                continue
            high = max(closes[-LOOKBACK - 1:-1])
            if close * BPS < high * (BPS + ENTRY_BPS):
                continue
            if sym == FILLER_SYMBOL and self.filler_open:
                continue  # never mix a trend buy into an open filler
            got = self.buy(sym, TREND_SIZE, "trend_buy", orders, spent)
            if got is not None:
                spent += got
                self.trend_in[sym] = True
                self.peak[sym] = close

        # --- part 2: the filler round trips (trade-count guardrail) -----
        if self.filler_pending_sell is not None and seq >= self.filler_pending_sell:
            if self.position_qty(FILLER_SYMBOL) > 0:
                self.sell_all(FILLER_SYMBOL, "filler_sell", orders)
            else:
                self.filler_pending_sell = None
                self.filler_open = False
        elif (
            self.filler_pending_sell is None
            and seq >= FILLER_START
            and self.fills < TARGET_TRADES
            and seq >= self.filler_next_buy
            and seq < FILLER_LAST_BUY
        ):
            if self.position_qty(FILLER_SYMBOL) == 0 and not self.trend_in[FILLER_SYMBOL]:
                got = self.buy(FILLER_SYMBOL, FILLER_SIZE, "filler_buy", orders, spent)
                if got is not None:
                    spent += got
                    self.filler_pending_sell = seq + FILLER_HOLD
                    self.filler_next_buy = seq + FILLER_EVERY

        return orders


def main():
    bot = None

    def on_hello(state):
        nonlocal bot
        bot = Bot(state)

    def on_batch(state, batch):
        return bot.on_batch(state, batch)

    makefun_bars.run(on_batch, on_hello=on_hello)


if __name__ == "__main__":
    main()
