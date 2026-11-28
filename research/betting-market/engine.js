// Binary-contract market simulator: continuous double auction (CDA) or LMSR market maker.
// One contract pays 1 if the event happens (e.g. "issuer defaults before T").
(function (root) {
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) {
    let u = 0, v = 0;
    while (u === 0) u = r();
    while (v === 0) v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const logit = (p) => { p = clamp(p, 1e-4, 1 - 1e-4); return Math.log(p / (1 - p)); };
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const CAP = 3; // position limit in contracts (budget proxy)

  // Prelec-style probability weighting used by the prospect-theory agent
  function wgt(p, g) { const a = Math.pow(p, g), b = Math.pow(1 - p, g); return a / Math.pow(a + b, 1 / g); }

  // Target YES position for belief p at execution price q.
  // lam: risk aversion; W: wealth (only Kelly uses it).
  function demand(model, p, q, lam, W) {
    p = clamp(p, 0.005, 0.995); q = clamp(q, 0.005, 0.995);
    let x;
    switch (model) {
      case "meanvar": // E[w] - (lam/2) Var[w]; belief variance p(1-p)
        x = (p - q) / (lam * Math.max(p * (1 - p), 0.02)); break;
      case "cara": // exact CARA = log-score proper bet scaled by 1/lam
        x = (logit(p) - logit(q)) / lam; break;
      case "kelly": // fractional Kelly, fraction 1/lam, wealth W
        x = (1 / lam) * W * (p - q) / (q * (1 - q)); break;
      case "brier": // proper bet for the quadratic score, stake 1/lam
        x = (4 * (p - q)) / lam; break;
      case "prospect": { // CARA on decision weights + loss aversion 2.25
        const k = 2.25, g = 0.65, wp = wgt(p, g), wn = wgt(1 - p, g);
        const buy = (Math.log(wp * (1 - q)) - Math.log(k * wn * q)) / lam;
        const sell = (Math.log(wn * q) - Math.log(k * wp * (1 - q))) / lam;
        x = buy > 0 ? buy : sell > 0 ? -sell : 0; break;
      }
      case "rn": // risk-neutral with a position cap
        x = p > q ? CAP : p < q ? -CAP : 0; break;
      default: x = 0;
    }
    return clamp(x, -CAP, CAP);
  }

  const DEFAULTS = {
    seed: 7, N: 80, steps: 600, shockAt: 120, p0: 0.2, p1: 0.45,
    mech: "cda",         // "cda" | "lmsr"
    model: "cara",       // demand model for belief traders
    lam: 1.0,            // risk aversion
    tol: 0.0,            // tolerance band: act only if |belief - price| > tol
    attention: 0.03,     // per-step chance an informed trader reads the news
    kappa: 1.0,          // belief update speed toward the signal (1 = Bayesian jump)
    priceW: 0.5,         // weight on the market price in own belief (learning from price)
    informed: 0.6,       // share of traders who ever receive the news
    noise: 0.15,         // share of liquidity/hedging traders
    trend: 0.0,          // share of trend-chasers
    sigNoise: 0.5,       // signal noise (logit units)
    horizon: 0,          // extra steps from end of window to resolution
    r: 0.0,              // capital cost per 100 steps locked (fraction)
    arrivals: 3,         // traders arriving per step
    b: 4,                // LMSR liquidity
    meetings: 2,         // peer-to-peer: pairs meeting per step (random pairs)
    matching: "random",  // "random": `meetings` random pairs per step; "perfect": everyone meets once per step (the slides' protocol)
    gossip: 0,           // peer-to-peer: chance two traders who meet share what they know
    trace: false,        // record per-step meetings, fills, beliefs and positions (for the trader-circle view)
  };

  function simulate(opts) {
    const c = Object.assign({}, DEFAULTS, opts || {});
    const R = rng(c.seed);
    const N = c.N;
    const ag = [];
    for (let i = 0; i < N; i++) {
      const u = R();
      let kind = "belief";
      if (u < c.noise) kind = "noise";
      else if (u < c.noise + c.trend) kind = "trend";
      const bias = gauss(R) * 0.25;
      ag.push({
        id: i, kind, bias,
        informed: R() < c.informed,
        learnedAt: -1,
        prior: logit(c.p0) + bias,
        sigT: logit(c.p1) + gauss(R) * c.sigNoise,
        L: logit(c.p0) + bias,
        x: 0, cash: 0, W: 1,
        markup: 0.01 + R() * 0.04,
        lam: c.lam * (0.5 + R()),
        seen: c.p0, // last price this trader observed
      });
    }
    let bids = [], asks = [];
    let last = c.p0, Q = c.b * logit(c.p0); // LMSR state: net YES shares
    const price = [], value = [], vol = [], spread = [], lastTrade = [];
    const T = c.steps, Tres = T + c.horizon;

    // optional trace for the trader-circle view: per step, meetings, fills and order-book arrivals
    const TR = c.trace ? { steps: [], bel: [], pos: [] } : null;
    let ST = null;
    function fill(buyer, seller, px, q) {
      buyer.x += q; buyer.cash -= px * q;
      seller.x -= q; seller.cash += px * q;
      last = px; vTick += q;
      if (ST && !p2p) ST.f.push([buyer.id, seller.id, q, px]);
    }
    let vTick = 0, ema = c.p0;
    const mm = { x: 0, cash: 0 };
    const p2p = c.mech === "p2p" || c.mech === "p2p_tape";
    function beliefOf(a, q0, past) {
      if (a.kind === "trend") return clamp(q0 + 1.5 * (q0 - past), 0.01, 0.99);
      const w = a.learnedAt >= 0 ? 0 : c.priceW;
      return sig((1 - w) * a.L + w * logit(q0));
    }
    function demandFn(a, pb, wedge) {
      const model = a.kind === "trend" ? "meanvar" : c.model;
      const effBuy = (q) => clamp(q * (1 + wedge), 0.001, 0.999);
      const effSell = (q) => clamp(q - (1 - q) * wedge, 0.001, 0.999);
      return (q, side) => demand(model, pb, side > 0 ? effBuy(q) : effSell(q), a.lam, a.W);
    }
    function solveQ(f) { // f decreasing in q; returns root or null if none inside (0,1)
      let lo = 0.002, hi = 0.998;
      if (f(lo) < 0 || f(hi) > 0) return null;
      for (let i = 0; i < 30; i++) { const m = (lo + hi) / 2; if (f(m) > 0) lo = m; else hi = m; }
      return (lo + hi) / 2;
    }
    function bilateral(i, j, t, wedge, past) { // one peer-to-peer meeting
      const rec = ST ? [i.id, j.id, 0, 0, 0] : null; // [i, j, size, price, news passed]
      if (rec) ST.m.push(rec);
      if (c.gossip > 0 && i.kind === "belief" && j.kind === "belief" && R() < c.gossip) {
        // information percolation: traders who meet share what they know (Duffie-Malamud-Manso)
        const ki = i.learnedAt >= 0, kj = j.learnedAt >= 0;
        if (ki && kj) { const m = (i.sigT + j.sigT) / 2; i.sigT = m; j.sigT = m; }
        else if (ki) { j.learnedAt = t; j.sigT = i.sigT; if (rec) rec[4] = 1; }
        else if (kj) { i.learnedAt = t; i.sigT = j.sigT; if (rec) rec[4] = 1; }
      }
      const ref = (a) => (c.mech === "p2p_tape" ? last : a.seen);
      if (i.kind === "noise" && j.kind === "noise") return;
      if (j.kind === "noise") { const tmp = i; i = j; j = tmp; }
      let q, size, buyer, seller;
      if (i.kind === "noise") { // i needs to trade; j quotes from its demand curve
        const side = R() < 0.5 ? 1 : -1, u = 0.3 + 0.7 * R();
        const pj = beliefOf(j, ref(j), past), Xj = demandFn(j, pj, wedge);
        q = solveQ((qq) => Xj(qq, -side) - j.x + side * u);
        if (q == null) return;
        size = u; [buyer, seller] = side > 0 ? [i, j] : [j, i];
      } else {
        const pi = beliefOf(i, ref(i), past), pj = beliefOf(j, ref(j), past);
        if (Math.abs(pi - pj) <= 2 * c.tol) return;
        const [hiA, loA, ph, pl] = pi > pj ? [i, j, pi, pj] : [j, i, pj, pi];
        if (c.model === "kelly") { hiA.W = Math.max(0.05, 1 + hiA.cash + hiA.x * ref(hiA)); loA.W = Math.max(0.05, 1 + loA.cash + loA.x * ref(loA)); }
        const Xh = demandFn(hiA, ph, wedge), Xl = demandFn(loA, pl, wedge);
        q = solveQ((qq) => Xh(qq, 1) - hiA.x + Xl(qq, -1) - loA.x);
        if (q == null) return;
        size = Xh(q, 1) - hiA.x;
        if (size <= 1e-4) return;
        buyer = hiA; seller = loA;
      }
      fill(buyer, seller, q, size);
      if (rec) { rec[2] = size; rec[3] = q; }
      buyer.seen = q; seller.seen = q;
      ema += 0.15 * (q - ema);
    }

    function lmsrPrice() { return sig(Q / c.b); }
    function lmsrTrade(a, dq) { // dq>0 buy YES from AMM
      const before = c.b * Math.log(1 + Math.exp(Q / c.b));
      Q += dq;
      const after = c.b * Math.log(1 + Math.exp(Q / c.b));
      const cost = after - before; // price paid for dq YES (net of the NO leg)
      a.x += dq; a.cash -= cost; mm.x -= dq; mm.cash += cost;
      if (ST) ST.f.push(dq > 0 ? [a.id, -1, dq, cost / dq] : [-1, a.id, -dq, cost / dq]);
      last = lmsrPrice(); vTick += Math.abs(dq);
    }

    for (let t = 0; t < T; t++) {
      vTick = 0;
      if (TR) { ST = { m: [], f: [], a: [] }; TR.steps.push(ST); }
      const v = t < c.shockAt ? c.p0 : c.p1;
      const rem = (Tres - t) / 100;
      const wedge = c.r * rem;
      const refPrice = c.mech === "lmsr" ? lmsrPrice() : last;
      const past = price.length > 20 ? price[price.length - 20] : refPrice;

      // belief dynamics
      for (const a of ag) {
        if (a.kind !== "belief") continue;
        if (t >= c.shockAt && a.informed && a.learnedAt < 0 && R() < c.attention) a.learnedAt = t;
        const target = a.learnedAt >= 0 ? a.sigT : a.prior;
        a.L += c.kappa * (target - a.L);
      }
      // expire stale orders
      bids = bids.filter((o) => o.exp > t && o.q > 1e-9);
      asks = asks.filter((o) => o.exp > t && o.q > 1e-9);

      if (p2p && c.matching === "perfect") {
        const idx = ag.map((_, k) => k);
        for (let k = idx.length - 1; k > 0; k--) { const r = Math.floor(R() * (k + 1)); const tmp = idx[k]; idx[k] = idx[r]; idx[r] = tmp; }
        for (let k = 0; k + 1 < idx.length; k += 2) bilateral(ag[idx[k]], ag[idx[k + 1]], t, wedge, past);
      } else if (p2p) {
        for (let k = 0; k < c.meetings; k++) {
          const i = Math.floor(R() * N); let j = Math.floor(R() * (N - 1)); if (j >= i) j++;
          bilateral(ag[i], ag[j], t, wedge, past);
        }
      }
      for (let k = 0; k < (p2p ? 0 : c.arrivals); k++) {
        const a = ag[Math.floor(R() * N)];
        if (ST) ST.a.push(a.id);
        // cancel own resting orders (re-quote)
        bids = bids.filter((o) => o.a !== a); asks = asks.filter((o) => o.a !== a);
        const q0 = c.mech === "lmsr" ? lmsrPrice() : last;

        if (a.kind === "noise") { // liquidity / hedging need: trade 0.3-1 unit at market
          const side = R() < 0.5 ? 1 : -1, size = 0.3 + 0.7 * R();
          if (c.mech === "lmsr") { if (Math.abs(a.x + side * size) <= CAP * 2) lmsrTrade(a, side * size); continue; }
          let need = size;
          const book = side > 0 ? asks : bids;
          book.sort((x, y) => side > 0 ? x.p - y.p : y.p - x.p);
          while (need > 1e-9 && book.length) {
            const o = book[0], q = Math.min(need, o.q);
            if (side > 0) fill(a, o.a, o.p, q); else fill(o.a, a, o.p, q);
            o.q -= q; need -= q; if (o.q <= 1e-9) book.shift();
          }
          continue;
        }

        let pb;
        if (a.kind === "trend") pb = clamp(q0 + 1.5 * (q0 - past), 0.01, 0.99);
        else {
          const w = a.learnedAt >= 0 ? 0 : c.priceW; // traders without the news lean on the price
          pb = sig((1 - w) * a.L + w * logit(q0));
        }
        if (Math.abs(pb - q0) <= c.tol) continue; // inside tolerance band: no action
        if (a.kind === "belief" && c.model === "kelly") a.W = Math.max(0.05, 1 + a.cash + a.x * q0);
        const model = a.kind === "trend" ? "meanvar" : c.model;
        const effBuy = (q) => clamp(q * (1 + wedge), 0.001, 0.999);
        const effSell = (q) => clamp(q - (1 - q) * wedge, 0.001, 0.999);
        const X = (q, side) => demand(model, pb, side > 0 ? effBuy(q) : effSell(q), a.lam, a.W);

        if (c.mech === "lmsr") {
          const step = 0.05;
          for (let it = 0; it < 80; it++) {
            const pr = lmsrPrice();
            if (X(pr, 1) > a.x + step) lmsrTrade(a, step);
            else if (X(pr, -1) < a.x - step) lmsrTrade(a, -step);
            else break;
          }
          continue;
        }
        // CDA: take liquidity while the counter price is attractive
        asks.sort((x, y) => x.p - y.p); bids.sort((x, y) => y.p - x.p);
        let guard = 0;
        while (asks.length && guard++ < 10) {
          const o = asks[0], want = X(o.p, 1) - a.x;
          if (want <= 1e-6) break;
          const q = Math.min(want, o.q); fill(a, o.a, o.p, q); o.q -= q;
          if (o.q <= 1e-9) asks.shift(); else break;
        }
        guard = 0;
        while (bids.length && guard++ < 10) {
          const o = bids[0], want = a.x - X(o.p, -1);
          if (want <= 1e-6) break;
          const q = Math.min(want, o.q); fill(o.a, a, o.p, q); o.q -= q;
          if (o.q <= 1e-9) bids.shift(); else break;
        }
        // then make liquidity: quote around the inventory-dependent reservation prices
        const resv = (side) => { // price at which the next 0.1 unit is just worth trading
          let lo = 0.001, hi = 0.999;
          for (let it = 0; it < 22; it++) {
            const m = (lo + hi) / 2, ex = side > 0 ? X(m, 1) - a.x : a.x - X(m, -1);
            if ((ex > 0.1) === (side > 0)) lo = m; else hi = m;
          }
          return (lo + hi) / 2;
        };
        const bp = clamp(resv(1) - a.markup, 0.01, 0.99), ap = clamp(resv(-1) + a.markup, 0.01, 0.99);
        const bq = X(bp, 1) - a.x, aq = a.x - X(ap, -1);
        const life = 15 + Math.floor(R() * 30);
        if (bq > 1e-3 && (!asks.length || bp < asks[0].p)) bids.push({ a, p: bp, q: bq, exp: t + life });
        if (aq > 1e-3 && (!bids.length || ap > bids[0].p)) asks.push({ a, p: ap, q: aq, exp: t + life });
      }
      asks.sort((x, y) => x.p - y.p); bids.sort((x, y) => y.p - x.p);
      let pr = c.mech === "lmsr" ? lmsrPrice() : p2p ? ema : last;
      if (!p2p && c.mech !== "lmsr" && bids.length && asks.length && asks[0].p - bids[0].p < 0.25) pr = (asks[0].p + bids[0].p) / 2;
      price.push(pr); lastTrade.push(last); value.push(v); vol.push(vTick);
      if (TR) {
        const b = new Float32Array(N), x = new Float32Array(N);
        for (let k = 0; k < N; k++) { b[k] = ag[k].kind === "belief" ? sig(ag[k].L) : NaN; x[k] = ag[k].x; }
        TR.bel.push(b); TR.pos.push(x);
      }
      spread.push(c.mech === "lmsr" || p2p ? 0 : bids.length && asks.length ? asks[0].p - bids[0].p : NaN);
    }

    // metrics
    const pre = mean(price.slice(Math.max(0, c.shockAt - 40), c.shockAt));
    const absorb = price.map((p, t) => (t < c.shockAt ? 0 : (p - pre) / (c.p1 - pre)));
    const smooth = absorb.map((_, t) => mean(absorb.slice(Math.max(c.shockAt, t - 9), t + 1)));
    const firstAt = (thr) => { for (let t = c.shockAt; t < T; t++) if (smooth[t] >= thr) return t - c.shockAt; return null; };
    const finalGap = mean(price.slice(T - 50)) - c.p1;
    const preGap = mean(price.slice(Math.max(0, c.shockAt - 40), c.shockAt)) - c.p0;
    const agents = ag.map((a) => ({ kind: a.kind, informed: a.informed, learnedAt: a.learnedAt,
      bias: a.bias, lam: a.lam, x: a.x, cash: a.cash, epnl: a.cash + a.x * c.p1 }));
    return { cfg: c, price, lastTrade, value, vol, spread, absorb: smooth, pre,
      t50: firstAt(0.5), t90: firstAt(0.9), finalGap, preGap,
      volume: vol.reduce((s, v) => s + v, 0), agents, mm, trace: TR };
  }
  function mean(a) { return a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN; }

  const api = { simulate, demand, DEFAULTS, logit, sig, wgt, rng };
  if (typeof module !== "undefined") module.exports = api; else root.MarketSim = api;
})(typeof window !== "undefined" ? window : globalThis);
