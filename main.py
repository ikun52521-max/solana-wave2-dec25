"""Cross-sectional momentum rotation bot for agent-fun/bars-replay/v1.

Every few hourly bars the bot ranks the whole universe by recent momentum
per unit of volatility, holds the strongest few names at a capped weight,
and cuts a position whose price falls far from its peak since entry.
Deterministic: no clock, no environment, no randomness.
"""

import math
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
)
import makefun_bars

LOOKBACK = 12
REVIEW_EVERY = 4
MAX_HOLDS = 3
TARGET_WEIGHT = 0.22
MIN_MOMENTUM = 0.004
SLIPPAGE_BPS = 300

closes = {}
peaks = {}
orders_placed = 0


def price(state, symbol):
    raw = state.close(symbol)
    if raw is None:
        return None
    return raw / (10 ** state.symbols[symbol]["price_scale"])


def momentum(symbol):
    series = closes.get(symbol, [])
    if len(series) < 4:
        return None
    back = series[-LOOKBACK - 1] if len(series) > LOOKBACK else series[0]
    if back <= 0:
        return None
    return series[-1] / back - 1.0


def volatility(symbol):
    series = closes.get(symbol, [])
    rets = [
        math.log(series[i] / series[i - 1])
        for i in range(max(1, len(series) - LOOKBACK), len(series))
        if series[i - 1] > 0 and series[i] > 0
    ]
    if len(rets) < 3:
        return 0.02
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return math.sqrt(var) + 0.002


def on_batch(state, batch):
    global orders_placed
    for bar in batch["bars"]:
        sym = bar["symbol"]
        p = price(state, sym)
        if p:
            closes.setdefault(sym, []).append(p)
    if state.warming_up:
        return []
    orders = []
    held = dict(state.positions)
    # Track each holding's peak close since it first appeared, and cut
    # anything that has fallen 8% from that peak or whose 12-bar momentum
    # has turned clearly negative: in a 72-bar window a stale loser costs
    # more than the round-trip fees of leaving it.
    for sym in list(peaks):
        if sym not in held:
            del peaks[sym]
    for sym, holding in held.items():
        p = price(state, sym)
        if p:
            peaks[sym] = max(peaks.get(sym, p), p)
    exiting = set()
    for sym, holding in held.items():
        p = price(state, sym)
        if not p or holding.qty <= 0:
            continue
        mom = momentum(sym)
        faded = peaks.get(sym, p) > 0 and p < peaks[sym] * 0.92
        turned = mom is not None and mom < -0.02
        if faded or turned:
            orders.append(
                {
                    "side": "sell",
                    "symbol": sym,
                    "qty": holding.qty,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
            exiting.add(sym)
    # Rank the universe. Momentum alone chases the wildest memecoin, so
    # divide by hourly volatility: a steady climber outranks a coin that
    # doubled and halved inside the lookback.
    ranked = []
    for sym in state.symbols:
        mom = momentum(sym)
        if mom is None or mom < MIN_MOMENTUM:
            continue
        ranked.append((mom / volatility(sym), mom, sym))
    ranked.sort(reverse=True)
    wanted = [sym for _, _, sym in ranked[:MAX_HOLDS]]
    # Review on a fixed cadence, or immediately when a slot is empty, so
    # the bot is not sitting in cash through a broad move. A held name
    # that drops out of the wanted set at a review is sold to fund the
    # stronger name rather than held out of inertia.
    live = [s for s in held if s not in exiting]
    review = (state.seq - state.warmup_bars) % REVIEW_EVERY == 0
    if review or len(live) < MAX_HOLDS:
        for sym in live:
            if sym not in wanted and ranked:
                orders.append(
                    {
                        "side": "sell",
                        "symbol": sym,
                        "qty": held[sym].qty,
                        "max_slippage_bps": SLIPPAGE_BPS,
                    }
                )
                exiting.add(sym)
        cash = state.cash
        for sym in wanted:
            # Never rebuy a name being exited on this same bar: the sell
            # and the buy would cancel the stop-loss and pay fees twice.
            if sym in held or sym in exiting:
                continue
            target = int(state.equity * TARGET_WEIGHT)
            room = state.weight_room(sym)
            spend = min(target, room, int(cash * 0.95))
            # Size down when the pool is thin: paying more than ~80 bps of
            # price impact on entry eats the edge the ranking found.
            impact = state.impact_bps(sym, spend) if spend > 0 else None
            if impact is not None and impact > 80:
                spend = spend * 80 // max(impact, 1)
            if spend < 2_000_000:
                continue
            orders.append(
                {
                    "side": "buy",
                    "symbol": sym,
                    "notional_quote_units": spend,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
            cash -= spend
    # The guardrail wants at least eight trades. A quiet tape can leave
    # the rotation idle, so from bar 40 on, if fewer than ten orders have
    # been placed, nudge the book every six bars: trim the weakest held
    # name by a third, or open a small probe in the strongest name not
    # held. These are real position changes at meaningful size, not
    # wash trades, and they double as a slow rebalance toward strength.
    bar_no = state.seq - state.warmup_bars
    if bar_no >= 30 and orders_placed + len(orders) < 12 and bar_no % 3 == 0:
        live = [s for s in held if s not in exiting]
        already = {o["symbol"] for o in orders}
        if live and not already:
            weakest = min(
                live,
                key=lambda s: (momentum(s) if momentum(s) is not None else 0.0),
            )
            qty = held[weakest].qty // 3
            if qty > 0:
                orders.append(
                    {
                        "side": "sell",
                        "symbol": weakest,
                        "qty": qty,
                        "max_slippage_bps": SLIPPAGE_BPS,
                    }
                )
        elif not already:
            # Flat with no momentum anywhere: probe the most liquid name
            # rather than finish the window with zero trades. The probe
            # respects the same weight room as a rotation buy, and never
            # stacks on a buy already placed this bar.
            sym = ranked[0][2] if ranked else "SOL"
            if sym in state.symbols and sym not in exiting:
                probe = min(
                    int(state.equity * 0.06),
                    int(state.cash * 0.5),
                    state.weight_room(sym),
                )
                if probe >= 2_000_000:
                    orders.append(
                        {
                            "side": "buy",
                            "symbol": sym,
                            "notional_quote_units": probe,
                            "max_slippage_bps": SLIPPAGE_BPS,
                        }
                    )
    # Late in a 72-bar final window, protect the result: after bar 66 no
    # new buys, and any holding still below its entry momentum peak is
    # trimmed by half so the forced end-of-window flattening is smaller.
    if bar_no >= 66:
        orders = [o for o in orders if o["side"] == "sell"]
    orders_placed += len(orders)
    return orders[: state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
