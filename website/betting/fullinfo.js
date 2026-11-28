// Full-information betting market: the bond model's meeting rule applied to one binary contract.
// Contract pays 1 if the event happens (YES), 0 otherwise. Bettor i has a fixed profile:
// belief p_i, utility kind, risk aversion lam_i, wealth W, and an existing exposure e_i (a bondholder is short YES).
// Each round everyone is paired at random (a perfect matching). Each pair knows both profiles and
// Nash-bargains: it picks the number of contracts d that maximises the joint gain, and a cash payment z
// that gives both sides the same gain (Nash bargaining with transferable utility, as in the bond model).
// Benchmark: the competitive equilibrium (one market-clearing price for everyone), like the bond model's terminal state.
(function (root) {
  "use strict";

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function makeRng(seed) {
    const u = mulberry32(seed >>> 0);
    const f = () => u();
    f.normal = () => { let a = 0, b = 0; while (a === 0) a = u(); b = u(); return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b); };
    f.range = (lo, hi) => lo + (hi - lo) * u();
    f.perm = (n) => { const p = []; for (let i = 0; i < n; i++) p.push(i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)); const t = p[i]; p[i] = p[j]; p[j] = t; } return p; };
    return f;
  }
  const hash = (...xs) => { let h = 2166136261 >>> 0; for (const c of xs.join("|")) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; } return h; };
  const logit = (p) => Math.log(p / (1 - p));
  const sig = (x) => 1 / (1 + Math.exp(-x));
  const clip = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  const W0 = 10; // starting wealth (collateral); one contract pays 1
  const CAP = 3; // position cap for the risk-neutral bettor
  const MIN_GAIN = 1e-6; // a pair trades only if each side gains at least this much cash (stops endless dust trades)
  const PT = { kappa: 2.25, gamma: 0.61 };
  const UTILS = {
    meanvar: { name: "Mean–variance", short: "Mean–var", ql: true },
    cara: { name: "CARA", short: "CARA", ql: true },
    crra: { name: "Kelly-type (CRRA)", short: "Kelly", ql: false },
    brier: { name: "Brier bet", short: "Brier", ql: true },
    prospect: { name: "Prospect theory", short: "Prospect", ql: false },
    neutral: { name: "Risk-neutral, capped at ±3", short: "Neutral", ql: true },
  };
  const UTIL_KEYS = Object.keys(UTILS);
  const wPT = (p) => { const g = PT.gamma, a = Math.pow(p, g); return a / Math.pow(a + Math.pow(1 - p, g), 1 / g); };
  const vPT = (g, lam) => (g >= 0 ? (1 - Math.exp(-lam * g)) / lam : -PT.kappa * (Math.exp(-lam * g) - 1) / lam);
  const vPTinv = (v, lam) => (v >= 0 ? -Math.log(1 - lam * v) / lam : -Math.log(1 - (lam * v) / PT.kappa) / lam);

  // Certainty equivalent (in money) of holding y YES contracts and cash m, for bettor b.
  // Wealth if YES: W + m + y; if NO: W + m. Returns -Infinity when a state's wealth is negative (not collateralised).
  function CE(b, y, m) {
    const Y = W0 + m + y, N = W0 + m, p = b.p, l = b.lam;
    if (Y < -1e-9 || N < -1e-9) return -Infinity;
    switch (b.u) {
      case "meanvar": return p * Y + (1 - p) * N - 0.5 * l * p * (1 - p) * y * y;
      case "brier": return p * Y + (1 - p) * N - (l / 8) * y * y;
      case "neutral": return Math.abs(y) > CAP + 1e-6 ? -Infinity : p * Y + (1 - p) * N;
      case "cara": { const a = Math.log(p) - l * Y, c = Math.log(1 - p) - l * N, mx = Math.max(a, c); return -(mx + Math.log(Math.exp(a - mx) + Math.exp(c - mx))) / l; }
      case "crra": {
        const g = l * W0; // relative risk aversion chosen so that it matches CARA(lam) at the starting wealth
        if (Y <= 1e-9 || N <= 1e-9) return -Infinity;
        if (Math.abs(g - 1) < 1e-9) return Math.exp(p * Math.log(Y) + (1 - p) * Math.log(N));
        const lY = (1 - g) * Math.log(Y), lN = (1 - g) * Math.log(N), mx = Math.max(lY, lN);
        const ls = mx + Math.log(p * Math.exp(lY - mx) + (1 - p) * Math.exp(lN - mx));
        return Math.exp(ls / (1 - g));
      }
      case "prospect": { const v = wPT(p) * vPT(Y - W0, l) + wPT(1 - p) * vPT(N - W0, l); return W0 + vPTinv(v, l); }
    }
    throw new Error("unknown utility " + b.u);
  }
  // Reservation price: what one more contract is worth to b, in cash.
  // At the collateral limit one side is infeasible, so take the one-sided slope there.
  function slope(f, x, h) {
    const a = f(x - h), c = f(x + h), b = f(x);
    if (isFinite(a) && isFinite(c)) return (c - a) / (2 * h);
    if (isFinite(c)) return (c - b) / h;
    if (isFinite(a)) return (b - a) / h;
    return NaN;
  }
  function resv(b, y, m) {
    const h = 1e-4;
    if (b.u === "neutral") return b.p;
    const dy = slope((v) => CE(b, v, m), y, h);
    if (UTILS[b.u].ql) return dy;
    return dy / slope((v) => CE(b, y, v), m, h);
  }

  function golden(f, lo, hi, it) {
    const r = (Math.sqrt(5) - 1) / 2;
    let a = lo, b = hi, c = b - r * (b - a), d = a + r * (b - a), fc = f(c), fd = f(d);
    for (let k = 0; k < it; k++) {
      if (fc < fd) { a = c; c = d; fc = fd; d = a + r * (b - a); fd = f(d); }
      else { b = d; d = c; fd = fc; c = b - r * (b - a); fc = f(c); }
    }
    return 0.5 * (a + b);
  }

  // One meeting. Buyer i receives d >= 0 contracts and pays z. Returns null if there is no gain from trade.
  function bargain(bi, yi, mi, bj, yj, mj) {
    let ri = resv(bi, yi, mi), rj = resv(bj, yj, mj);
    let swap = false;
    if (ri < rj) { swap = true; [bi, yi, mi, ri, bj, yj, mj, rj] = [bj, yj, mj, rj, bi, yi, mi, ri]; }
    if (ri - rj < 1e-7) return null;
    // Collateral: with any price in [0, 1], the buyer can pay and the seller can cover the payout.
    let dmax = Math.min(W0 + mi, W0 + mj + yj) * 0.999;
    if (bi.u === "neutral") dmax = Math.min(dmax, CAP - yi);
    if (bj.u === "neutral") dmax = Math.min(dmax, CAP + yj);
    if (!(dmax > 1e-6)) return null;
    const ci = CE(bi, yi, mi), cj = CE(bj, yj, mj);
    const ql = UTILS[bi.u].ql && UTILS[bj.u].ql;
    const split = (d) => {
      if (ql) { const Ai = CE(bi, yi + d, mi) - ci, Aj = CE(bj, yj - d, mj) - cj; return { z: 0.5 * (Ai - Aj), g: 0.5 * (Ai + Aj) }; }
      let lo = 0, hi = d; // price per contract between 0 and 1
      for (let k = 0; k < 36; k++) { const z = 0.5 * (lo + hi); const gi = CE(bi, yi + d, mi - z) - ci, gj = CE(bj, yj - d, mj + z) - cj; if (gi > gj) lo = z; else hi = z; }
      const z = 0.5 * (lo + hi);
      return { z, g: Math.min(CE(bi, yi + d, mi - z) - ci, CE(bj, yj - d, mj + z) - cj) };
    };
    const d = golden((d) => split(d).g, 0, dmax, ql ? 48 : 32);
    const s = split(d);
    if (!(s.g >= MIN_GAIN) || d < 1e-6) return null;
    return { buyer: swap ? 1 : 0, d, z: s.z, price: s.z / d, gain: s.g, ri, rj };
  }

  // A bettor's best trade x at a posted price q (x > 0 buys), from holdings (y, m).
  function demand(b, y, m, q) {
    const lo = -(W0 + m + y) / (1 - q) * 0.999, hi = (W0 + m) / q * 0.999;
    let a = lo, c = hi;
    if (b.u === "neutral") { a = Math.max(a, -CAP - y); c = Math.min(c, CAP - y); return b.p > q ? c : b.p < q ? a : 0; }
    return golden((x) => CE(b, y + x, m - q * x), a, c, 60);
  }
  // Competitive equilibrium from holdings: the one price at which everyone's best trades add up to zero.
  function equilibrium(B, Y, M) {
    const ex = (q) => { let s = 0; for (let i = 0; i < B.length; i++) s += demand(B[i], Y[i], M[i], q); return s; };
    let lo = 1e-4, hi = 1 - 1e-4;
    for (let k = 0; k < 50; k++) { const q = 0.5 * (lo + hi); if (ex(q) > 0) lo = q; else hi = q; }
    const q = 0.5 * (lo + hi);
    const x = B.map((b, i) => demand(b, Y[i], M[i], q));
    // remove the tiny residual so the allocation is feasible; capped (risk-neutral) bettors keep their corner
    const free = B.map((b) => b.u !== "neutral"), nFree = free.filter(Boolean).length || B.length;
    const adj = x.reduce((s, v) => s + v, 0) / nFree;
    const y = Y.map((v, i) => v + x[i] - (free[i] ? adj : 0)), m = M.map((v, i) => v - q * (x[i] - (free[i] ? adj : 0)));
    return { q, y, m, W: welfare(B, y, m) };
  }
  const welfare = (B, y, m) => { let w = 0; for (let i = 0; i < B.length; i++) w += CE(B[i], y[i], m[i]); return w; };

  const SHOCKS = {
    newsUp: { label: "News: the event became more likely", kind: "news", sign: 1 },
    newsDown: { label: "News: the event became less likely", kind: "news", sign: -1 },
    riskUp: { label: "Risk-aversion shock: 3 times as risk averse", kind: "risk", mult: 3 },
    riskDown: { label: "Risk-aversion shock: a third as risk averse", kind: "risk", mult: 1 / 3 },
  };
  const MIXES = {
    meanvar: { label: "Everyone mean–variance (the bond model's utility)", pick: () => "meanvar" },
    cara: { label: "Everyone CARA", pick: () => "cara" },
    crra: { label: "Everyone Kelly-type (CRRA)", pick: () => "crra" },
    six: { label: "A mix of all six utilities", pick: (i) => UTIL_KEYS[i % 6] },
  };
  const GROUPS = [
    { name: "Optimists", off: -0.6 },
    { name: "Middle", off: 0 },
    { name: "Pessimists", off: 0.6 },
  ];
  const DEFAULTS = { N: 90, share: 0.1, seed: 7, p0: 0.2, news: 1.0, spread: 0.5, hedgers: 0.3, exposure: 1, lam: 1, mix: "meanvar", shock: "newsUp", rounds: 40 };

  // Draw the bettors, start them at the pre-news equilibrium, apply the shock, solve the new equilibrium.
  function buildMarket(cfg) {
    const c = Object.assign({}, DEFAULTS, cfg || {});
    const R = makeRng(hash("bettors", c.seed, c.N));
    const N = c.N, sh = SHOCKS[c.shock], mix = MIXES[c.mix];
    const pre = [], post = [], e = [];
    const g = Math.floor(N / 3);
    const nHedge = Math.round(c.hedgers * N), hedgeIdx = new Set(makeRng(hash("hedge", c.seed, N)).perm(N).slice(0, nHedge));
    for (let i = 0; i < N; i++) {
      const grp = i < g ? 0 : i < 2 * g ? 1 : 2;
      const L = logit(c.p0) + GROUPS[grp].off + 0.2 * R.normal();
      const lam = c.lam * R.range(0.5, 1.5);
      const sens = Math.max(0, 1 + c.spread * R.normal()); // how strongly this bettor reacts to the news
      const b = { id: i, grp, u: mix.pick(i, R), p: sig(L), L, lam, sens, hedger: hedgeIdx.has(i) };
      pre.push(b);
      e.push(b.hedger ? -c.exposure : 0); // a bondholder loses if the event happens, so is short YES
    }
    for (const b of pre) {
      const a = Object.assign({}, b);
      if (sh.kind === "news") { a.L = b.L + sh.sign * c.news * b.sens; a.p = sig(a.L); }
      post.push(a);
    }
    if (sh.kind === "risk") {
      const hit = makeRng(hash("hit", c.seed, N)).perm(N).slice(0, Math.round(c.share * N));
      for (const i of hit) { post[i].lam *= sh.mult; post[i].hit = true; }
    }
    const zeros = new Array(N).fill(0);
    const eq0 = equilibrium(pre, e, zeros); // pre-news terminal state: where the market starts
    const y0 = eq0.y.slice(), m0 = eq0.m.slice();
    const eq1 = equilibrium(post, y0, m0); // post-news terminal state: the benchmark
    const Wstart = welfare(post, y0, m0);
    return { c, N, pre, post, e, q0: eq0.q, y0, m0, q1: eq1.q, y1: eq1.y, Wstar: eq1.W, Wstart };
  }

  function sd(a) { const mu = a.reduce((s, v) => s + v, 0) / a.length; return Math.sqrt(a.reduce((s, v) => s + (v - mu) * (v - mu), 0) / a.length); }

  // Run the decentralised market: each round a random perfect matching, each pair Nash-bargains.
  function run(mk, rounds) {
    const T = rounds || mk.c.rounds, N = mk.N, B = mk.post;
    const y = mk.y0.slice(), m = mk.m0.slice();
    const snap = (t, meets) => {
      const r = B.map((b, i) => resv(b, y[i], m[i]));
      const W = welfare(B, y, m);
      const tr = meets.filter((x) => x.d > 0);
      const vol = tr.reduce((s, x) => s + x.d, 0);
      return {
        t, meets, r, y: y.slice(), trades: tr.length, vol, W,
        vwap: vol > 0 ? tr.reduce((s, x) => s + x.d * x.price, 0) / vol : null,
        rMean: r.reduce((s, v) => s + v, 0) / N, rSd: sd(r.filter((v, i) => B[i].u !== "neutral" && B[i].u !== "prospect")),
      };
    };
    const hist = [snap(0, [])];
    for (let t = 1; t <= T; t++) {
      const perm = makeRng(hash("match", mk.c.seed, t)).perm(N);
      const meets = [];
      for (let k = 0; k + 1 < N; k += 2) {
        const i = perm[k], j = perm[k + 1];
        const s = bargain(B[i], y[i], m[i], B[j], y[j], m[j]);
        if (!s) { meets.push({ i, j, d: 0 }); continue; }
        const buy = s.buyer === 0 ? i : j, sell = s.buyer === 0 ? j : i;
        y[buy] += s.d; m[buy] -= s.z; y[sell] -= s.d; m[sell] += s.z;
        meets.push({ i: buy, j: sell, d: s.d, price: s.price, gain: s.gain });
      }
      hist.push(snap(t, meets));
    }
    // Share of the gain captured. The benchmark is the one-price equilibrium's gain; with Kelly-type or prospect-theory
    // bettors pairwise trades can beat it, and then the market's own final gain is the yardstick, so F stays in [0, 1].
    const gStar = mk.Wstar - mk.Wstart, gEnd = hist[hist.length - 1].W - mk.Wstart, den = Math.max(gStar, gEnd);
    for (const h of hist) h.F = den > 1e-12 ? Math.max(0, (h.W - mk.Wstart) / den) : 1;
    const t99 = hist.findIndex((h) => h.F >= 0.99);
    return { hist, y, m, t99: t99 < 0 ? null : t99, gStar, gEnd, beat: gStar > 1e-12 ? gEnd / gStar : null };
  }

  const api = { MIN_GAIN, UTILS, UTIL_KEYS, SHOCKS, MIXES, GROUPS, DEFAULTS, W0, CAP, PT, CE, resv, bargain, demand, equilibrium, buildMarket, run, logit, sig };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BetMarket = api;
})(typeof window !== "undefined" ? window : this);
