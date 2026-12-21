// Hourly SOL/USDC paper-trading bot (agent-fun/bars-replay/v1).
//
// The prize bar is beating an equal-weight buy-and-hold of the whole
// universe over a 72-hour final window, long only, with a 25% weight cap
// per symbol and about 15 bps of fee plus slippage on every fill. The
// design follows from that bar:
//
//   - Bar 0 buys every priced symbol in equal slices, exactly like the
//     baseline, so a rally that starts immediately is never missed while
//     waiting for a signal to form.
//   - Every 12 bars the universe is ranked by a blended momentum score
//     (6h, 12h and 24h returns, the 12h leg weighted most). Only symbols
//     whose 12h return and blended score are both positive may be held,
//     at most five of them, sized toward 20% of equity each. In a broad
//     fall fewer symbols qualify and the rest of the book sits in cash,
//     which is where the margin over buy-and-hold is earned; in a broad
//     rise five winners at 20% are fully invested and the two laggards
//     the baseline keeps holding are dropped.
//   - Rotation is deliberately slow (12-bar steps, kept positions are
//     not resized unless they pass 24% of equity) because each round
//     trip costs roughly 30 bps and hourly whipsaw churn was the main
//     loss in local backtests on the dev window.
//   - A wide disaster stop sells a position that falls 7% under its
//     cost or 9% under its peak mark; re-entry only happens at the next
//     scheduled rotation if the symbol qualifies again. This bounds the
//     drawdown guardrail without trading on ordinary hourly noise.
//   - Sell proceeds never fund buys in the same reply, so rotation
//     sells go out on the decision bar and the matching buys on the
//     next bar, when the proceeds are cash.
//
// Orders decided on a bar fill at the next bar's open, so every signal
// uses closes only and slippage room is left wide. The bot is fully
// deterministic: no clock, no environment, no randomness.

import { BPS, runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const REBALANCE_EVERY = 12;
const MAX_HOLD = 5;
const TARGET_WEIGHT = 0.2;
const TRIM_WEIGHT = 0.24;
const COST_STOP = 0.93;
const PEAK_STOP = 0.91;
const MAX_SLIPPAGE_BPS = 10_000;

/** Close history per symbol as plain numbers (ratios are scale-free). */
const closes = new Map<string, number[]>();
/** Highest close seen since each held position was opened. */
const peakMark = new Map<string, number>();
/** Symbols to buy on the next bar, chosen at the last rotation. */
let pendingBuys: string[] | null = null;
let started = false;
let ordersSent = 0;

function momentum(symbol: string, lookback: number): number | null {
  const h = closes.get(symbol);
  if (h === undefined || h.length <= lookback) return null;
  const then = h[h.length - 1 - lookback];
  if (then <= 0) return null;
  return h[h.length - 1] / then - 1;
}

/** Blended 6h/12h/24h momentum; horizons without history are dropped. */
function score(symbol: string): number | null {
  const legs: Array<[number, number]> = [
    [6, 0.25],
    [12, 0.5],
    [24, 0.25],
  ];
  let total = 0;
  let weight = 0;
  for (const [lookback, w] of legs) {
    const m = momentum(symbol, lookback);
    if (m !== null) {
      total += w * m;
      weight += w;
    }
  }
  return weight === 0 ? null : total / weight;
}

/** The symbols worth holding now: top MAX_HOLD with positive momentum. */
function targetSet(state: BarsState): string[] {
  const ranked: Array<{ symbol: string; score: number }> = [];
  for (const { symbol } of state.hello.symbols) {
    const s = score(symbol);
    const m12 = momentum(symbol, 12);
    if (s !== null && m12 !== null && s > 0 && m12 > 0 && state.close(symbol) !== null) {
      ranked.push({ symbol, score: s });
    }
  }
  ranked.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
  return ranked.slice(0, MAX_HOLD).map((r) => r.symbol);
}

function buyOrders(state: BarsState, symbols: string[]): OrderInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const orders: OrderInput[] = [];
  let cashLeft = (state.cash * 98n) / 100n;
  // Five qualifiers sit at 20% each; four or fewer use the full 25%
  // weight cap, so a narrow but strong tape is still fully invested.
  const weight = Math.min(0.25, 1 / Math.max(4, symbols.length));
  for (const symbol of symbols) {
    if (state.close(symbol) === null) continue;
    const held = state.positions.get(symbol);
    const heldValue = held === undefined ? 0n : state.value(symbol, held.qty);
    const target = BigInt(Math.floor(weight * Number(state.equity)));
    let spend = target - heldValue;
    const room = state.weightRoom(symbol);
    if (spend > room) spend = room;
    if (spend > cashLeft) spend = cashLeft;
    if (spend < minNotional) continue;
    orders.push({ side: 'buy', symbol, notional_quote_units: spend, max_slippage_bps: MAX_SLIPPAGE_BPS });
    cashLeft -= spend;
  }
  return orders;
}

function sellAll(state: BarsState, symbol: string): OrderInput | null {
  const held = state.positions.get(symbol);
  if (held === undefined || held.qty === 0n) return null;
  peakMark.delete(symbol);
  return { side: 'sell', symbol, qty: held.qty, max_slippage_bps: MAX_SLIPPAGE_BPS };
}

await runBars({
  onBatch(state, batch) {
    for (const { symbol } of state.hello.symbols) {
      const close = state.close(symbol);
      if (close === null) continue;
      const h = closes.get(symbol) ?? [];
      h.push(Number(close));
      closes.set(symbol, h);
      if (state.positions.has(symbol)) {
        const peak = peakMark.get(symbol);
        if (peak === undefined || Number(close) > peak) peakMark.set(symbol, Number(close));
      }
    }
    if (state.warmingUp) return [];
    const rel = batch.seq - state.warmupBars;
    const orders: OrderInput[] = [];

    // First tradable bar: equal slices of everything priced, like the
    // baseline, capped by the weight limit.
    if (!started) {
      started = true;
      const priced = state.hello.symbols.map((s) => s.symbol).filter((s) => state.close(s) !== null);
      if (priced.length > 0) {
        const even = state.cash / BigInt(priced.length);
        const byWeight = (BigInt(state.hello.caps.max_weight_bps) * state.equity) / BPS;
        const slice = even < byWeight ? even : byWeight;
        const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
        if (slice >= minNotional) {
          for (const symbol of priced) {
            orders.push({ side: 'buy', symbol, notional_quote_units: slice, max_slippage_bps: MAX_SLIPPAGE_BPS });
          }
        }
      }
      ordersSent += orders.length;
      return orders;
    }

    // Buys queued by the last rotation, now that sell proceeds are cash.
    if (pendingBuys !== null) {
      orders.push(...buyOrders(state, pendingBuys));
      pendingBuys = null;
      ordersSent += orders.length;
      return orders;
    }

    const isRotation = rel > 0 && rel % REBALANCE_EVERY === 0;
    if (isRotation) {
      const want = targetSet(state);
      for (const symbol of [...state.positions.keys()]) {
        if (!want.includes(symbol)) {
          const sell = sellAll(state, symbol);
          if (sell !== null) orders.push(sell);
        } else {
          // Trim a winner that has grown past the trim weight back
          // toward target; kept positions are otherwise left alone.
          const held = state.positions.get(symbol)!;
          const value = state.value(symbol, held.qty);
          if (Number(value) > TRIM_WEIGHT * Number(state.equity)) {
            const excess = Number(value) - TARGET_WEIGHT * Number(state.equity);
            const qty = (held.qty * BigInt(Math.floor(excess))) / value;
            if (qty > 0n) orders.push({ side: 'sell', symbol, qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
          }
        }
      }
      if (orders.length > 0) {
        pendingBuys = want;
      } else {
        orders.push(...buyOrders(state, want));
      }
      ordersSent += orders.length;
      return orders;
    }

    // Disaster stops between rotations.
    for (const [symbol, held] of state.positions) {
      const value = state.value(symbol, held.qty);
      const close = state.close(symbol);
      const peak = peakMark.get(symbol);
      const underCost = held.cost > 0n && Number(value) < COST_STOP * Number(held.cost);
      const underPeak = close !== null && peak !== undefined && Number(close) < PEAK_STOP * peak;
      if (underCost || underPeak) {
        const sell = sellAll(state, symbol);
        if (sell !== null) orders.push(sell);
      }
    }

    // Guardrail insurance: at least eight trades must fill. A quiet
    // window can leave the book untouched after bar 0, so late in the
    // window rotate the weakest holding into the strongest symbol.
    if (orders.length === 0 && rel === 64 && ordersSent < 9 && state.positions.size > 0) {
      let weakest: string | null = null;
      let weakestScore = Infinity;
      let strongest: string | null = null;
      let strongestScore = -Infinity;
      for (const { symbol } of state.hello.symbols) {
        const s = score(symbol) ?? 0;
        if (state.positions.has(symbol) && s < weakestScore) {
          weakest = symbol;
          weakestScore = s;
        }
        if (s > strongestScore) {
          strongest = symbol;
          strongestScore = s;
        }
      }
      if (weakest !== null && strongest !== null && weakest !== strongest) {
        const sell = sellAll(state, weakest);
        if (sell !== null) {
          orders.push(sell);
          pendingBuys = [strongest];
        }
      }
    }

    ordersSent += orders.length;
    return orders;
  },
});
