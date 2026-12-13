/* GestureType recognition core: feature extraction, rule baseline, k-NN, stabilizer, vocabulary.
   Works in the browser (window.GT) and in Node (module.exports) so it can be unit-tested. */
(function (root) {
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));

  // 21 MediaPipe landmarks -> 63-dim vector, wrist-centred and scaled by palm size (wrist->middle MCP)
  function features(lm) {
    const w = lm[0], s = d(lm[0], lm[9]) || 1e-6, out = [];
    for (const p of lm) out.push((p.x - w.x) / s, (p.y - w.y) / s, ((p.z || 0) - (w.z || 0)) / s);
    return out;
  }

  const TIPS = [[8, 6], [12, 10], [16, 14], [20, 18]]; // [tip, pip] for index..pinky
  function fingerStates(lm) {
    const w = lm[0], palm = d(lm[0], lm[9]) || 1e-6;
    const ratios = TIPS.map(([t, p]) => d(w, lm[t]) / d(w, lm[p]));
    return { ratios, f: ratios.map(r => r > 1.2), thumb: d(lm[4], lm[5]) > 0.7 * palm };
  }

  // DEMO BASELINE (rule-based, not trained): finger-count digits 0-5.
  function baseline(lm) {
    const { ratios, f, thumb } = fingerStates(lm);
    const pat = f.map(Number).join('');
    const map = { '0000': thumb ? null : '0', '1000': '1', '1100': '2', '1110': '3', '1111': thumb ? '5' : '4' };
    const label = map[pat];
    if (!label) return null;
    const margin = Math.min(...ratios.map(r => Math.abs(r - 1.2)));
    return { label, confidence: Math.min(0.95, 0.55 + margin), source: 'baseline' };
  }

  // Trained classifier: distance-weighted k-NN over user/dataset landmark vectors.
  class KNN {
    constructor(k = 5, maxDist = 1.4) { this.k = k; this.maxDist = maxDist; this.data = []; }
    load(samples) { this.data = samples.map(s => ({ label: s.label, v: s.vec })); return this; }
    predict(vec) {
      if (!this.data.length) return null;
      const sc = this.data.map(s => {
        let a = 0; for (let i = 0; i < vec.length; i++) { const x = s.v[i] - vec[i]; a += x * x; }
        return { l: s.label, dist: Math.sqrt(a) };
      }).sort((a, b) => a.dist - b.dist).slice(0, this.k);
      if (sc[0].dist > this.maxDist) return { label: null, confidence: 0, reason: 'unsupported' };
      const votes = {}; let tot = 0;
      for (const s of sc) { const w = 1 / (s.dist + 1e-3); votes[s.l] = (votes[s.l] || 0) + w; tot += w; }
      const [label, wt] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
      const prox = Math.max(0, 1 - sc[0].dist / this.maxDist);
      return { label, confidence: (wt / tot) * (0.5 + 0.5 * prox), source: 'trained' };
    }
  }

  // Emits a label once it has been stable for `need` frames; re-arms after the hand leaves / changes.
  class Stabilizer {
    constructor(need = 12) { this.need = need; this.cur = null; this.n = 0; this.fired = null; }
    push(label) {
      if (label !== this.cur) { this.cur = label; this.n = 0; if (label === null) this.fired = null; }
      this.n++;
      if (label && this.n >= this.need && this.fired !== label) { this.fired = label; return label; }
      return null;
    }
  }

  const chars = s => s.split('').map(t => ({ t, m: 'Letter ' + t, kind: 'char' }));
  const VOCAB = {
    Alphabet: chars('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
    Numbers: chars('0123456789').map(o => ({ ...o, m: 'Digit ' + o.t })),
    Symbols: [['+', 'Addition'], ['−', 'Subtraction'], ['×', 'Multiplication'], ['÷', 'Division'], ['=', 'Equals']]
      .map(([t, m]) => ({ t, m: m + ' symbol', kind: 'char' })),
    Mathematics: [['Addition', 'Combining numbers to get a sum'], ['Subtraction', 'Taking one quantity from another'],
      ['Multiplication', 'Repeated addition'], ['Division', 'Splitting into equal parts'], ['Algebra', 'Maths with symbols for unknowns'],
      ['Equation', 'Statement that two expressions are equal'], ['Geometry', 'Study of shapes, sizes and space']],
    'Computer Science': [['Computer', 'Machine that processes data'], ['Programming', 'Writing instructions for computers'],
      ['Algorithm', 'Step-by-step procedure to solve a problem'], ['Database', 'Organised collection of data'],
      ['Artificial Intelligence', 'Machines performing tasks needing human intelligence'], ['Internet', 'Global network of networks'],
      ['Software', 'Programs that run on hardware'], ['Hardware', 'Physical parts of a computer']],
    Physics: [['Force', 'Push or pull on an object'], ['Energy', 'Capacity to do work'], ['Gravity', 'Attraction between masses'],
      ['Motion', 'Change of position over time'], ['Electricity', 'Flow of electric charge'], ['Magnetism', 'Force from magnets and moving charge']],
    Chemistry: [['Atom', 'Smallest unit of an element'], ['Molecule', 'Two or more bonded atoms'], ['Element', 'Substance of one atom type'],
      ['Reaction', 'Process that changes substances'], ['Oxygen', 'Element O, supports combustion'], ['Hydrogen', 'Element H, lightest element']],
  };
  for (const k of ['Mathematics', 'Computer Science', 'Physics', 'Chemistry'])
    VOCAB[k] = VOCAB[k].map(([t, m]) => ({ t, m, kind: 'word' }));
  const ALL = {};
  for (const [cat, items] of Object.entries(VOCAB)) for (const it of items) ALL[it.t] = { ...it, cat };
  const BASELINE_LABELS = ['0', '1', '2', '3', '4', '5'];

  function joinToken(text, tok) {
    const kind = (ALL[tok] || {}).kind;
    if (kind === 'word') return text + (text && !text.endsWith(' ') ? ' ' : '') + tok + ' ';
    return text + tok;
  }

  const GT = { features, fingerStates, baseline, KNN, Stabilizer, VOCAB, ALL, BASELINE_LABELS, joinToken };
  if (typeof module !== 'undefined' && module.exports) module.exports = GT; else root.GT = GT;
})(typeof window !== 'undefined' ? window : globalThis);
