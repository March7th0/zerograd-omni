(function (root, factory) {
  if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.OmniEngine = factory(); }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var VOCAB_SIZE = 272;
  var BOS = 256, EOS = 257, IMG_START = 258, IMG_END = 259;
  var TOOL_CALL = 260, TOOL_CALL_END = 261, TOOL_RES = 262, TOOL_RES_END = 263;
  var ANS_START = 264, ANS_END = 265, SIL0 = 266;
  var MAX_SEQ_LEN = 512;

  var KV_STORE = {
    alpha: '42', beta: '99', gamma: '137', delta: '256', omega: '777',
    host: 'db01', port: '5432', mode: 'strict'
  };

  /* ------------------------------------------------------------------ */
  /* sparse block decoding                                              */
  /* ------------------------------------------------------------------ */
  function decodeBlock(b) {
    var R = b.shape[0], C = b.shape[1];
    var nnz = b.n.length;
    var mr = new Int32Array(nnz), ci = new Int32Array(nnz), vv = new Float64Array(nnz);
    var rows = b.r ? b.r : null;
    for (var k = 0; k < nnz; k++) {
      var p = b.n[k];
      var r = Math.floor(p / C);
      mr[k] = rows ? rows[r] : r;
      ci[k] = p - r * C;
      vv[k] = b.v[k];
    }
    return {
      R: R, C: C, nnz: nnz, mr: mr, ci: ci, vv: vv,
      rows: rows ? Int32Array.from(rows) : null,
      cols: b.c ? Int32Array.from(b.c) : null
    };
  }

  function decodeVec(v) {
    var n = v.shape[0];
    var out = new Float64Array(n);
    for (var k = 0; k < v.n.length; k++) { out[v.n[k]] = v.v[k]; }
    return out;
  }

  function prepare(weights) {
    if (weights && weights.__omniPlan) { return weights; }
    var D = weights.d_model, V = weights.vocab_size;
    var plan = {
      __omniPlan: true,
      vocabSize: V, dModel: D, nLayers: weights.layers.length,
      nonzeroParams: weights.nonzero_params, totalParams: weights.total_params,
      WE: decodeBlock(weights.W_E),
      WU: decodeBlock(weights.W_U),
      bU: decodeVec(weights.b_U),
      layers: []
    };
    for (var li = 0; li < weights.layers.length; li++) {
      var src = weights.layers[li];
      var heads = [];
      for (var hi = 0; hi < src.h.length; hi++) {
        var h = src.h[hi];
        var hp = {
          uniform: h.u === 1,
          scale: h.s, dHead: h.dh, vo: h.vo, qk: h.qk,
          v: decodeBlock(h.v), o: decodeBlock(h.o), q: null, k: null
        };
        if (!hp.uniform) { hp.q = decodeBlock(h.q); hp.k = decodeBlock(h.k); }
        heads.push(hp);
      }
      var lp = {
        heads: heads,
        hasMlp: src.m === 1,
        w1: null, b1: null, w2: null, w2Cols: null,
        b2: src.b2 ? decodeVec(src.b2) : null
      };
      if (lp.hasMlp) {
        lp.w1 = decodeBlock(src.w1);
        lp.b1 = Float64Array.from(src.b1);
        lp.w2 = decodeBlock(src.w2);
        lp.w2Cols = lp.w2.cols;
      }
      plan.layers.push(lp);
    }
    return plan;
  }

  /* ------------------------------------------------------------------ */
  /* sparse kernels                                                     */
  /* ------------------------------------------------------------------ */
  function mulInto(x, T, D, blk, out) {
    var nnz = blk.nnz, mr = blk.mr, ci = blk.ci, vv = blk.vv, C = blk.C;
    for (var t = 0; t < T; t++) {
      var xo = t * D, oo = t * C;
      for (var k = 0; k < nnz; k++) { out[oo + ci[k]] += x[xo + mr[k]] * vv[k]; }
    }
    return out;
  }

  function scatterAdd(x, T, D, cols, src, C) {
    for (var t = 0; t < T; t++) {
      var xo = t * D, so = t * C;
      for (var j = 0; j < C; j++) { x[xo + cols[j]] += src[so + j]; }
    }
  }

  function softmaxInto(scores, off, len, probs, poff) {
    var m = -Infinity, j;
    for (j = 0; j < len; j++) { if (scores[off + j] > m) { m = scores[off + j]; } }
    var s = 0.0;
    for (j = 0; j < len; j++) { var e = Math.exp(scores[off + j] - m); probs[poff + j] = e; s += e; }
    for (j = 0; j < len; j++) { probs[poff + j] /= s; }
  }

  function runLayersPrefill(x, T, plan, cache, maxT) {
    var D = plan.dModel;
    var attn = new Float64Array(T * D);
    for (var li = 0; li < plan.layers.length; li++) {
      var lp = plan.layers[li];
      attn.fill(0.0);
      var layerKv = cache ? [] : null;
      if (cache) { cache.push(layerKv); }
      for (var hi = 0; hi < lp.heads.length; hi++) {
        var h = lp.heads[hi], vo = h.vo, t, j;
        var vAll = new Float64Array(T * vo);
        mulInto(x, T, D, h.v, vAll);
        var vCtx = new Float64Array(T * vo);
        if (h.uniform) {
          if (cache) {
            var vb = new Float64Array(maxT * vo);
            vb.set(vAll);
            layerKv.push({ k: null, v: vb });
          }
          var acc = new Float64Array(vo);
          for (t = 0; t < T; t++) {
            var o = t * vo;
            for (j = 0; j < vo; j++) { acc[j] += vAll[o + j]; }
            var inv = 1.0 / (t + 1);
            for (j = 0; j < vo; j++) { vCtx[o + j] = acc[j] * inv; }
          }
        } else {
          var qk = h.qk;
          var qMat = new Float64Array(T * qk), kMat = new Float64Array(T * qk);
          mulInto(x, T, D, h.q, qMat);
          mulInto(x, T, D, h.k, kMat);
          if (cache) {
            var kb = new Float64Array(maxT * qk), vb2 = new Float64Array(maxT * vo);
            kb.set(kMat); vb2.set(vAll);
            layerKv.push({ k: kb, v: vb2 });
          }
          var scores = new Float64Array(T), probs = new Float64Array(T);
          for (t = 0; t < T; t++) {
            for (j = 0; j <= t; j++) {
              var s = 0.0, d;
              for (d = 0; d < qk; d++) { s += qMat[t * qk + d] * kMat[j * qk + d]; }
              scores[j] = s * h.scale;
            }
            softmaxInto(scores, 0, t + 1, probs, 0);
            var vo0 = t * vo;
            for (j = 0; j <= t; j++) {
              var pr = probs[j], jo = j * vo;
              for (d = 0; d < vo; d++) { vCtx[vo0 + d] += pr * vAll[jo + d]; }
            }
          }
        }
        var tmp = new Float64Array(T * h.o.C);
        mulInto(vCtx, T, vo, h.o, tmp);
        scatterAdd(attn, T, D, h.o.cols, tmp, h.o.C);
      }
      for (var i = 0; i < T * D; i++) { x[i] += attn[i]; }
      if (lp.hasMlp) {
        var m1 = lp.w1.C;
        var hid = new Float64Array(T * m1);
        mulInto(x, T, D, lp.w1, hid);
        for (t = 0; t < T; t++) {
          for (j = 0; j < m1; j++) {
            var hv = hid[t * m1 + j] + lp.b1[j];
            hid[t * m1 + j] = hv > 0.0 ? hv : 0.0;
          }
        }
        var tmp2 = new Float64Array(T * lp.w2.C);
        mulInto(hid, T, m1, lp.w2, tmp2);
        scatterAdd(x, T, D, lp.w2Cols, tmp2, lp.w2.C);
      }
      if (lp.b2) {
        for (t = 0; t < T; t++) {
          var base = t * D;
          for (j = 0; j < D; j++) { x[base + j] += lp.b2[j]; }
        }
      }
    }
    return x;
  }

  function runLayerStep(x, plan, cache, pos) {
    var D = plan.dModel, curLen = pos + 1, invLen = 1.0 / curLen;
    var attn = new Float64Array(D);
    for (var li = 0; li < plan.layers.length; li++) {
      var lp = plan.layers[li], layerKv = cache[li];
      attn.fill(0.0);
      for (var hi = 0; hi < lp.heads.length; hi++) {
        var h = lp.heads[hi], vo = h.vo, j, d;
        var entry = layerKv[hi];
        var vBuf = entry.v, kBuf = entry.k;
        var vNew = new Float64Array(vo);
        mulInto(x, 1, D, h.v, vNew);
        for (j = 0; j < vo; j++) { vBuf[pos * vo + j] = vNew[j]; }
        var vCtx = new Float64Array(vo);
        if (h.uniform || kBuf === null) {
          for (j = 0; j < curLen; j++) {
            var jo = j * vo;
            for (d = 0; d < vo; d++) { vCtx[d] += vBuf[jo + d]; }
          }
          for (d = 0; d < vo; d++) { vCtx[d] *= invLen; }
        } else {
          var qk = h.qk;
          var qNew = new Float64Array(qk), kNew = new Float64Array(qk);
          mulInto(x, 1, D, h.q, qNew);
          mulInto(x, 1, D, h.k, kNew);
          for (j = 0; j < qk; j++) { kBuf[pos * qk + j] = kNew[j]; }
          var scores = new Float64Array(curLen), probs = new Float64Array(curLen);
          for (j = 0; j < curLen; j++) {
            var s = 0.0, ko = j * qk;
            for (d = 0; d < qk; d++) { s += qNew[d] * kBuf[ko + d]; }
            scores[j] = s * h.scale;
          }
          softmaxInto(scores, 0, curLen, probs, 0);
          for (j = 0; j < curLen; j++) {
            var pr = probs[j], vo2 = j * vo;
            for (d = 0; d < vo; d++) { vCtx[d] += pr * vBuf[vo2 + d]; }
          }
        }
        var tmp = new Float64Array(h.o.C);
        mulInto(vCtx, 1, vo, h.o, tmp);
        for (j = 0; j < h.o.C; j++) { attn[h.o.cols[j]] += tmp[j]; }
      }
      for (var i = 0; i < D; i++) { x[i] += attn[i]; }
      if (lp.hasMlp) {
        var m1 = lp.w1.C;
        var hid = new Float64Array(m1);
        mulInto(x, 1, D, lp.w1, hid);
        for (j = 0; j < m1; j++) {
          var hv = hid[j] + lp.b1[j];
          hid[j] = hv > 0.0 ? hv : 0.0;
        }
        var tmp2 = new Float64Array(lp.w2.C);
        mulInto(hid, 1, m1, lp.w2, tmp2);
        for (j = 0; j < lp.w2.C; j++) { x[lp.w2Cols[j]] += tmp2[j]; }
      }
      if (lp.b2) {
        for (j = 0; j < D; j++) { x[j] += lp.b2[j]; }
      }
    }
    return x;
  }

  function embed(plan, ids) {
    var D = plan.dModel, V = plan.vocabSize, T = ids.length;
    var x = new Float64Array(T * D);
    var blk = plan.WE;
    for (var t = 0; t < T; t++) {
      var id = ids[t];
      if (id < 0 || id >= V) { throw new Error('token id out of vocabulary range'); }
      var xo = t * D;
      for (var k = 0; k < blk.nnz; k++) {
        if (blk.mr[k] === id) { x[xo + blk.ci[k]] = blk.vv[k]; }
      }
    }
    return x;
  }

  function unembed(plan, x, T) {
    var V = plan.vocabSize, D = plan.dModel;
    var out = new Float64Array(T * V);
    var tmp = new Float64Array(T * plan.WU.C);
    mulInto(x, T, D, plan.WU, tmp);
    scatterAdd(out, T, V, plan.WU.cols, tmp, plan.WU.C);
    for (var t = 0; t < T; t++) {
      var o = t * V;
      for (var j = 0; j < V; j++) { out[o + j] += plan.bU[j]; }
    }
    return out;
  }

  function argmaxRow(row, off, n) {
    var best = 0, bv = row[off];
    for (var j = 1; j < n; j++) { if (row[off + j] > bv) { bv = row[off + j]; best = j; } }
    return best;
  }

  function checkIds(plan, ids) {
    if (!ids.length || ids.length > MAX_SEQ_LEN) {
      throw new Error('sequence length ' + ids.length + ' outside [1, ' + MAX_SEQ_LEN + ']');
    }
    for (var i = 0; i < ids.length; i++) {
      if (ids[i] < 0 || ids[i] >= plan.vocabSize) { throw new Error('token id out of vocabulary range'); }
    }
  }

  /* ------------------------------------------------------------------ */
  /* public API                                                         */
  /* ------------------------------------------------------------------ */
  function forward(weights, tokenIds) {
    var plan = prepare(weights);
    var ids = Array.prototype.slice.call(tokenIds);
    checkIds(plan, ids);
    var T = ids.length;
    var x = embed(plan, ids);
    runLayersPrefill(x, T, plan, null, 0);
    var flat = unembed(plan, x, T);
    var rows = [];
    for (var t = 0; t < T; t++) { rows.push(Array.prototype.slice.call(flat, t * plan.vocabSize, (t + 1) * plan.vocabSize)); }
    return rows;
  }

  function generate(weights, promptIds, maxNewTokens, stopTokens) {
    var plan = prepare(weights);
    var ids = Array.prototype.slice.call(promptIds);
    if (maxNewTokens === undefined || maxNewTokens === null) { maxNewTokens = 64; }
    if (!stopTokens) { stopTokens = [EOS, TOOL_CALL_END, ANS_END]; }
    if (maxNewTokens <= 0 || ids.length >= MAX_SEQ_LEN) { return []; }
    checkIds(plan, ids);
    var stops = {};
    for (var s = 0; s < stopTokens.length; s++) { stops[stopTokens[s]] = true; }
    var T = ids.length;
    var maxT = Math.min(MAX_SEQ_LEN, T + maxNewTokens);
    var cache = [];
    var x = embed(plan, ids);
    runLayersPrefill(x, T, plan, cache, maxT);
    var logits = unembed(plan, x.subarray((T - 1) * plan.dModel, T * plan.dModel), 1);
    var out = [];
    var nxt = argmaxRow(logits, 0, plan.vocabSize);
    out.push(nxt);
    if (stops[nxt]) { return out; }
    var pos = T;
    for (var step = 1; step < maxNewTokens; step++) {
      if (pos >= MAX_SEQ_LEN) { break; }
      if (nxt < 0 || nxt >= plan.vocabSize) { throw new Error('token id out of vocabulary range'); }
      var xr = embed(plan, [nxt]);
      runLayerStep(xr, plan, cache, pos);
      var lg = unembed(plan, xr, 1);
      nxt = argmaxRow(lg, 0, plan.vocabSize);
      out.push(nxt);
      pos += 1;
      if (stops[nxt]) { break; }
    }
    return out;
  }

  function nextByteBpb(weights, byteIds, startIdx) {
    var plan = prepare(weights);
    if (startIdx === undefined) { startIdx = 1; }
    var rows = forward(plan, byteIds);
    var total = 0.0, count = 0;
    for (var pos = Math.max(1, startIdx); pos < byteIds.length; pos++) {
      var target = byteIds[pos];
      if (target >= 0 && target < 256) {
        var row = rows[pos - 1];
        var m = -Infinity, j;
        for (j = 0; j < 256; j++) { if (row[j] > m) { m = row[j]; } }
        var sum = 0.0;
        for (j = 0; j < 256; j++) { sum += Math.exp(row[j] - m); }
        var lse = m + Math.log(sum);
        total += (lse - row[target]) / Math.LN2;
        count += 1;
      }
    }
    return count ? total / count : 8.0;
  }

  function softmax(row) {
    var m = -Infinity, i;
    for (i = 0; i < row.length; i++) { if (row[i] > m) { m = row[i]; } }
    var out = new Array(row.length), s = 0.0;
    for (i = 0; i < row.length; i++) { out[i] = Math.exp(row[i] - m); s += out[i]; }
    for (i = 0; i < row.length; i++) { out[i] /= s; }
    return out;
  }

  function topK(row, k, limit) {
    var n = limit ? Math.min(limit, row.length) : row.length;
    var idx = [];
    for (var i = 0; i < n; i++) { idx.push(i); }
    idx.sort(function (a, b) { return row[b] - row[a] || a - b; });
    return idx.slice(0, k);
  }

  function encodeBytes(text) {
    var out = [];
    if (typeof TextEncoder !== 'undefined') {
      var u8 = new TextEncoder().encode(text);
      for (var i = 0; i < u8.length; i++) { out.push(u8[i]); }
      return out;
    }
    var s = unescape(encodeURIComponent(text));
    for (var j = 0; j < s.length; j++) { out.push(s.charCodeAt(j) & 0xff); }
    return out;
  }

  function decodeTokens(tokens) {
    var bytes = [];
    for (var i = 0; i < tokens.length; i++) {
      var t = tokens[i] | 0;
      if (t >= 0 && t < 256) { bytes.push(t); }
    }
    if (typeof TextDecoder !== 'undefined') {
      return new TextDecoder('utf-8').decode(new Uint8Array(bytes));
    }
    var s = '';
    for (var j = 0; j < bytes.length; j++) { s += String.fromCharCode(bytes[j]); }
    return s;
  }

  /* ------------------------------------------------------------------ */
  /* live tools (mirror evals.execute_tool)                             */
  /* ------------------------------------------------------------------ */
  var B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  function b64(bytes) {
    var s = '';
    for (var i = 0; i < bytes.length; i += 3) {
      var b0 = bytes[i], b1 = i + 1 < bytes.length ? bytes[i + 1] : 0, b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
      s += B64[b0 >> 2] + B64[((b0 & 3) << 4) | (b1 >> 4)];
      s += (i + 1 < bytes.length) ? B64[((b1 & 15) << 2) | (b2 >> 6)] : '=';
      s += (i + 2 < bytes.length) ? B64[b2 & 63] : '=';
    }
    return s;
  }

  function calcEval(src) {
    var i = 0;
    function skip() { while (i < src.length && src[i] === ' ') { i++; } }
    function parseExpr() {
      var v = parseTerm();
      for (;;) {
        skip();
        if (src[i] === '+') { i++; v = v + parseTerm(); }
        else if (src[i] === '-') { i++; v = v - parseTerm(); }
        else { return v; }
      }
    }
    function parseTerm() {
      var v = parseUnary();
      for (;;) {
        skip();
        if (src[i] === '*') { i++; v = v * parseUnary(); }
        else { return v; }
      }
    }
    function parseUnary() {
      skip();
      if (src[i] === '-') { i++; return -parseUnary(); }
      return parsePrimary();
    }
    function parsePrimary() {
      skip();
      if (src[i] === '(') {
        i++;
        var v = parseExpr();
        skip();
        if (src[i] !== ')') { throw new Error('bad expr'); }
        i++;
        return v;
      }
      var st = i;
      while (i < src.length && src[i] >= '0' && src[i] <= '9') { i++; }
      if (i === st) { throw new Error('bad expr'); }
      var lit = src.slice(st, i);
      if (lit.length > 1 && lit[0] === '0') { throw new Error('bad expr'); }
      return BigInt(lit);
    }
    skip();
    var val = parseExpr();
    skip();
    if (i !== src.length) { throw new Error('bad expr'); }
    return val.toString();
  }

  function executeTool(name, arg) {
    arg = arg === undefined || arg === null ? '' : String(arg);
    if (name === 'calc') {
      var allowed = '0123456789+-*() ';
      if (!arg) { return 'ERR'; }
      for (var i = 0; i < arg.length; i++) { if (allowed.indexOf(arg[i]) < 0) { return 'ERR'; } }
      try { return calcEval(arg); } catch (e) { return 'ERR'; }
    }
    if (name === 'kv_get') {
      var key = arg.replace(/^\s+|\s+$/g, '');
      return Object.prototype.hasOwnProperty.call(KV_STORE, key) ? KV_STORE[key] : 'NOT_FOUND';
    }
    if (name === 'unit_conv') {
      var s = arg.replace(/^\s+|\s+$/g, '');
      var units = [['km->m', 1000, 'm'], ['m->cm', 100, 'cm'], ['kg->g', 1000, 'g']];
      for (var u = 0; u < units.length; u++) {
        var suf = units[u][0];
        if (s.length > suf.length && s.slice(-suf.length) === suf) {
          var head = s.slice(0, s.length - suf.length);
          if (!/^-?\d+$/.test(head)) { return 'ERR'; }
          return (parseInt(head, 10) * units[u][1]) + units[u][2];
        }
      }
      return 'ERR';
    }
    if (name === 'b64_enc') { return b64(encodeBytes(arg)); }
    return 'ERR';
  }

  function extractAnswer(tokens) {
    var t = tokens.slice();
    var a = t.indexOf(ANS_START);
    if (a >= 0) { t = t.slice(a + 1); }
    var b = t.indexOf(ANS_END);
    if (b >= 0) { t = t.slice(0, b); }
    return decodeTokens(t).replace(/^\s+|\s+$/g, '');
  }

  function logSoftmaxAt(row, off, n, tok) {
    var m = -Infinity, j;
    for (j = 0; j < n; j++) { if (row[off + j] > m) { m = row[off + j]; } }
    var s = 0.0;
    for (j = 0; j < n; j++) { s += Math.exp(row[off + j] - m); }
    return row[off + tok] - (m + Math.log(s));
  }

  /* Exact teacher-forced log-probabilities of candidate continuations after <ANS_START>.
     All candidates share the prompt + <ANS_START> prefix, and every step overwrites only its
     own cache slots, so one KV cache is safely reused across all candidates. */
  function scoreCandidates(weights, promptIds, candidates) {
    var plan = prepare(weights);
    var ids = Array.prototype.slice.call(promptIds);
    checkIds(plan, ids);
    var T = ids.length, i, j, maxLen = 0;
    for (i = 0; i < candidates.length; i++) { maxLen = Math.max(maxLen, candidates[i].length); }
    if (T + 1 + maxLen > MAX_SEQ_LEN) {
      throw new RangeError(
        "scoreCandidates sequence length " + (T + 1 + maxLen) + " exceeds MAX_SEQ_LEN=" + MAX_SEQ_LEN
      );
    }
    var maxT = T + 1 + maxLen;
    var cache = [];
    var x = embed(plan, ids);
    runLayersPrefill(x, T, plan, cache, maxT);
    var xr = embed(plan, [ANS_START]);
    runLayerStep(xr, plan, cache, T);
    var cur0 = unembed(plan, xr, 1);
    var out = [];
    for (i = 0; i < candidates.length; i++) {
      var c = candidates[i], logp = 0.0, cur = cur0;
      for (j = 0; j < c.length; j++) {
        logp += logSoftmaxAt(cur, 0, plan.vocabSize, c[j]);
        if (j + 1 < c.length) {
          var step = embed(plan, [c[j]]);
          runLayerStep(step, plan, cache, T + 1 + j);
          cur = unembed(plan, step, 1);
        }
      }
      out.push(logp);
    }
    return out;
  }

  return {
    VOCAB_SIZE: VOCAB_SIZE, BOS: BOS, EOS: EOS, IMG_START: IMG_START, IMG_END: IMG_END,
    TOOL_CALL: TOOL_CALL, TOOL_CALL_END: TOOL_CALL_END, TOOL_RES: TOOL_RES, TOOL_RES_END: TOOL_RES_END,
    ANS_START: ANS_START, ANS_END: ANS_END, SIL0: SIL0, MAX_SEQ_LEN: MAX_SEQ_LEN,
    KV_STORE: KV_STORE,
    prepare: prepare, forward: forward, generate: generate, nextByteBpb: nextByteBpb,
    scoreCandidates: scoreCandidates,
    softmax: softmax, topK: topK, encodeBytes: encodeBytes, decodeTokens: decodeTokens,
    executeTool: executeTool, extractAnswer: extractAnswer
  };
});
