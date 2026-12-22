// Risk-scaled momentum rotation for agent-fun/bars-replay/v1 (1h Solana bars).
//
// Idea: over a 72-hour scored window the only durable edge available without
// external data is cross-sectional persistence plus not riding losers down.
// Once a day we rank the universe by a blend of 12h/24h/48h momentum,
// penalised by realised hourly volatility, keep the best handful whose trend
// is actually positive, and size them inversely to volatility under a
// portfolio volatility target. When nothing trends up we sit in cash instead
// of donating fees to a falling tape. A drawdown brake progressively cuts
// gross exposure as equity falls from its peak, and a per-position stop
// exits a holding that has broken down between rebalances. All decisions
// are pure functions of the bars seen so far: deterministic, no network,
// no clock, no randomness.

import { BPS, runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const SLIPPAGE_BPS = 300; // generous: memecoin opens gap; a rejected fill is worse than 3% tolerance
const REBALANCE_EVERY = 24; // bars between rotations: hourly churn bleeds fees and pool impact
const HOLDINGS = 3; // target number of positions (cap is 25% each, so at most ~75% invested)
const VOL_TARGET = 0.006; // target hourly portfolio volatility (0.6%/bar)
const MIN_EXPOSURE = 0.35;
const STOP_LOSS = 0.90; // exit a position worth < 90% of its cost
const DRIFT_BAND = 0.10; // only trim a holding more than 10% of equity overweight
const MAX_IMPACT_BPS = 60n; // never pay more than ~0.6% pool price impact on an entry
const DEFENSIVE = ['SOL', 'JITOSOL', 'WETH', 'RAY'];

const history = new Map<string, number[]>();
let peakEquity = 0n;
let nextRebalance = -1;
let pendingTargets: Map<string, number> | null = null; // symbol -> target weight (fraction of equity)
let started = false;

function pushHistory(state: BarsState): void {
  for (const { symbol, price_scale } of state.hello.symbols) {
    const closes = history.get(symbol) ?? [];
    const c = state.close(symbol);
    if (c !== null && c > 0n) closes.push(Number(c) / 10 ** price_scale);
    else if (closes.length > 0) closes.push(closes[closes.length - 1]!);
    if (closes.length > 200) closes.splice(0, closes.length - 200);
    history.set(symbol, closes);
  }
}

function ret(closes: number[], bars: number): number | null {
  if (closes.length < 3) return null;
  const h = Math.min(bars, closes.length - 1);
  const then = closes[closes.length - 1 - h]!;
  if (!(then > 0)) return null;
  return closes[closes.length - 1]! / then - 1;
}

function hourlyVol(closes: number[], bars = 24): number {
  const n = Math.min(bars, closes.length - 1);
  if (n < 3) return 0.02;
  const rs: number[] = [];
  for (let i = closes.length - n; i < closes.length; i++) {
    const a = closes[i - 1]!;
    const b = closes[i]!;
    if (a > 0 && b > 0) rs.push(Math.log(b / a));
  }
  if (rs.length < 3) return 0.02;
  const mean = rs.reduce((s, x) => s + x, 0) / rs.length;
  const variance = rs.reduce((s, x) => s + (x - mean) ** 2, 0) / rs.length;
  return Math.max(Math.sqrt(variance), 0.0015);
}

function ema(closes: number[], span: number): number {
  const k = 2 / (span + 1);
  let e = closes[0]!;
  for (let i = 1; i < closes.length; i++) e += k * (closes[i]! - e);
  return e;
}

interface Scored {
  symbol: string;
  score: number;
  momentum: number;
  vol: number;
}

function rank(state: BarsState): Scored[] {
  const out: Scored[] = [];
  for (const { symbol } of state.hello.symbols) {
    const closes = history.get(symbol) ?? [];
    if (closes.length < 7 || state.close(symbol) === null) continue;
    const r12 = ret(closes, 12) ?? 0;
    const r24 = ret(closes, 24) ?? r12;
    const r48 = ret(closes, 48) ?? r24;
    const momentum = 0.35 * r12 + 0.45 * r24 + 0.2 * r48;
    const vol = hourlyVol(closes);
    // Trend confirmation: price above its 12h EMA adds, below subtracts.
    const trend = closes[closes.length - 1]! / ema(closes.slice(-36), 12) - 1;
    // Risk-adjusted score; the vol floor stops a dead-stable coin (JITOSOL
    // barely moves vs SOL) from winning purely on a tiny denominator.
    const score = (momentum + 0.35 * trend) / Math.max(vol, 0.004);
    out.push({ symbol, score, momentum, vol });
  }
  out.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
  return out;
}

function drawdownBrake(state: BarsState): number {
  if (state.equity > peakEquity) peakEquity = state.equity;
  if (peakEquity === 0n) return 1;
  const dd = 1 - Number(state.equity) / Number(peakEquity);
  if (dd >= 0.12) return 0.2;
  if (dd >= 0.08) return 0.45;
  if (dd >= 0.05) return 0.7;
  return 1;
}

/** Target weights (fraction of equity) for the next holding period. Empty = all cash. */
function targetWeights(state: BarsState): Map<string, number> {
  const ranked = rank(state);
  // Cash fallback: only hold coins with genuinely positive blended momentum.
  const picked = ranked.filter((r) => r.momentum > 0).slice(0, HOLDINGS);
  const weights = new Map<string, number>();
  if (picked.length === 0) return weights;

  // Inverse-volatility sizing tilted by score strength.
  const raw = picked.map((r) => Math.max(r.score, 0.05) / Math.max(r.vol, 0.004));
  const rawSum = raw.reduce((s, x) => s + x, 0);
  // Portfolio vol estimate if fully invested (ignoring correlation, then
  // haircut for the fact these coins are in fact highly correlated).
  const estVol = Math.sqrt(picked.reduce((s, r, i) => s + ((raw[i]! / rawSum) * r.vol) ** 2, 0)) * 1.6;
  let exposure = Math.min(1, Math.max(MIN_EXPOSURE, VOL_TARGET / Math.max(estVol, 1e-6)));
  exposure *= drawdownBrake(state);
  // If only one or two names qualify, do not force full investment into them.
  exposure = Math.min(exposure, 0.28 + 0.24 * picked.length);

  const cap = state.hello.caps.max_weight_bps / 10_000 - 0.005; // stay inside the weight cap
  let remaining = exposure;
  const open = new Set(picked.map((r) => r.symbol));
  // Water-filling: allocate proportionally, pin anything at the cap, repeat.
  for (let round = 0; round < picked.length + 1 && open.size > 0 && remaining > 0.001; round++) {
    const denom = picked.filter((r) => open.has(r.symbol)).reduce((s, r) => s + raw[picked.indexOf(r)]!, 0);
    let pinned = false;
    for (const r of picked) {
      if (!open.has(r.symbol)) continue;
      const share = (remaining * raw[picked.indexOf(r)]!) / denom;
      if (share >= cap) {
        weights.set(r.symbol, cap);
        remaining -= cap;
        open.delete(r.symbol);
        pinned = true;
      }
    }
    if (!pinned) {
      for (const r of picked) {
        if (!open.has(r.symbol)) continue;
        weights.set(r.symbol, (remaining * raw[picked.indexOf(r)]!) / denom);
      }
      remaining = 0;
    }
  }
  return weights;
}

function positionWeight(state: BarsState, symbol: string): number {
  const p = state.positions.get(symbol);
  if (!p || state.equity === 0n) return 0;
  return Number(state.value(symbol, p.qty)) / Number(state.equity);
}

/** Sells needed to move toward targets: full exits plus trims of overweight names. */
function sellOrders(state: BarsState, targets: Map<string, number>): OrderInput[] {
  const orders: OrderInput[] = [];
  for (const [symbol, p] of state.positions) {
    const target = targets.get(symbol);
    if (target === undefined) {
      orders.push({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: SLIPPAGE_BPS });
      continue;
    }
    const excess = positionWeight(state, symbol) - target;
    if (excess > DRIFT_BAND && p.qty > 0n) {
      const frac = Math.min(0.95, excess / Math.max(positionWeight(state, symbol), 1e-9));
      const qty = (p.qty * BigInt(Math.floor(frac * 10_000))) / BPS;
      if (qty > 0n) orders.push({ side: 'sell', symbol, qty, max_slippage_bps: SLIPPAGE_BPS });
    }
  }
  return orders;
}

/** Buys that bring holdings up to target weights, bounded by cash and the weight cap. */
function buyOrders(state: BarsState, targets: Map<string, number>): OrderInput[] {
  const orders: OrderInput[] = [];
  let cash = state.cash;
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const entries = [...targets.entries()].sort((a, b) => b[1] - a[1]);
  for (const [symbol, target] of entries) {
    if (state.close(symbol) === null) continue;
    const want = BigInt(Math.floor(target * 10_000)) * state.equity / BPS;
    const have = state.positions.has(symbol)
      ? state.value(symbol, state.positions.get(symbol)!.qty)
      : 0n;
    let spend = want - have;
    // Never top up an existing holding: resizing churns fees and pool
    // impact for no signal. Only fresh entries are bought, at target size.
    if (have > 0n) continue;
    const room = state.weightRoom(symbol);
    if (spend > room) spend = room;
    if (spend > cash) spend = cash;
    // Liquidity cap: memecoin pools are shallow, and a full-size entry can
    // pay several percent of price impact. Impact scales linearly with
    // size, so shrink the order to the impact budget and leave the rest
    // in cash rather than donating it to the pool.
    const impact = spend > 0n ? state.impactBps(symbol, spend) : null;
    if (impact !== null && impact > MAX_IMPACT_BPS) {
      spend = (spend * MAX_IMPACT_BPS) / impact;
    }
    if (spend < minNotional || spend <= 0n) continue;
    orders.push({ side: 'buy', symbol, notional_quote_units: spend, max_slippage_bps: SLIPPAGE_BPS });
    cash -= spend;
  }
  return orders;
}

/** First tradable batch with no warm-up history: park in the liquid majors, rotate once we have data. */
function openingBasket(state: BarsState): OrderInput[] {
  const available = state.hello.symbols.map((s) => s.symbol).filter((s) => state.close(s) !== null);
  const picks = DEFENSIVE.filter((s) => available.includes(s));
  const chosen = (picks.length >= 3 ? picks : available).slice(0, HOLDINGS);
  if (chosen.length === 0) return [];
  const cap = (BigInt(state.hello.caps.max_weight_bps - 50) * state.equity) / BPS;
  let slice = (state.cash * 88n) / 100n / BigInt(chosen.length);
  if (slice > cap) slice = cap;
  if (slice < BigInt(state.hello.fees.min_notional_quote_units)) return [];
  return chosen.map((symbol) => ({
    side: 'buy' as const,
    symbol,
    notional_quote_units: slice,
    max_slippage_bps: SLIPPAGE_BPS,
  }));
}

await runBars({
  onBatch(state, batch) {
    pushHistory(state);
    if (state.warmingUp) return [];
    if (state.equity > peakEquity) peakEquity = state.equity;

    // Second leg of a rotation: yesterday's sells have filled, spend the cash.
    if (pendingTargets !== null) {
      const targets = pendingTargets;
      pendingTargets = null;
      return buyOrders(state, targets);
    }

    if (!started) {
      started = true;
      const haveHistory = [...history.values()].some((c) => c.length >= 13);
      nextRebalance = batch.seq + (haveHistory ? REBALANCE_EVERY : 6);
      if (haveHistory) {
        const targets = targetWeights(state);
        const sells = sellOrders(state, targets);
        if (sells.length > 0) {
          pendingTargets = targets;
          return sells;
        }
        return buyOrders(state, targets);
      }
      return openingBasket(state);
    }

    // Between rebalances, only the stop-loss may act.
    if (batch.seq < nextRebalance) {
      const stops: OrderInput[] = [];
      for (const [symbol, p] of state.positions) {
        const value = state.value(symbol, p.qty);
        if (p.cost > 0n && Number(value) < STOP_LOSS * Number(p.cost)) {
          stops.push({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: SLIPPAGE_BPS });
        }
      }
      return stops;
    }

    nextRebalance = batch.seq + REBALANCE_EVERY;
    const targets = targetWeights(state);
    const sells = sellOrders(state, targets);
    if (sells.length > 0) {
      pendingTargets = targets;
      return sells;
    }
    return buyOrders(state, targets);
  },
});
