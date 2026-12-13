// Run: node tests/test_classifier.js   (unit tests with synthetic landmark data)
const GT = require('../frontend/classifier.js');
const assert = require('assert');
function hand(pattern, thumbOut, jitter = 0) {           // pattern: 4 bools index..pinky
  const r = () => (Math.random() - 0.5) * jitter, lm = Array(21).fill(0).map(() => ({ x: 0.5, y: 0.9, z: 0 }));
  const mx = [0.43, 0.5, 0.57, 0.64];
  pattern.forEach((e, f) => {
    const x = mx[f], b = 5 + 4 * f;
    lm[b] = { x, y: 0.7, z: 0 }; lm[b + 1] = { x, y: e ? 0.63 : 0.65, z: 0 };
    lm[b + 2] = { x, y: e ? 0.54 : 0.7, z: 0 }; lm[b + 3] = { x: x + r(), y: e ? 0.45 : 0.72 + r(), z: 0 };
  });
  lm[1] = { x: 0.45, y: 0.85, z: 0 }; lm[2] = { x: 0.4, y: 0.82, z: 0 }; lm[3] = { x: thumbOut ? 0.34 : 0.44, y: thumbOut ? 0.8 : 0.78, z: 0 };
  lm[4] = thumbOut ? { x: 0.28, y: 0.78, z: 0 } : { x: 0.45, y: 0.75, z: 0 };
  return lm;
}
const cases = [[[0,0,0,0],0,'0'],[[1,0,0,0],0,'1'],[[1,1,0,0],0,'2'],[[1,1,1,0],0,'3'],[[1,1,1,1],0,'4'],[[1,1,1,1],1,'5']];
for (const [p, t, want] of cases) {
  const b = GT.baseline(hand(p.map(Boolean), !!t));
  assert(b && b.label === want, `baseline ${want} got ${b && b.label}`);
}
assert.strictEqual(GT.baseline(hand([0,0,1,1].map(Boolean), false)), null, 'non-contiguous pattern is unsupported');
assert.strictEqual(GT.features(hand([1,1,1,1].map(Boolean), true)).length, 63);

// k-NN: train two custom gestures from noisy samples, test held-out samples + unsupported hand
const mk = (p, t, n) => Array.from({ length: n }, () => ({ label: null, vec: GT.features(hand(p, t, 0.02)) }));
const A = mk([1,0,0,1].map(Boolean), true, 30).map(s => ({ ...s, label: 'Force' }));
const B = mk([0,1,1,0].map(Boolean), false, 30).map(s => ({ ...s, label: 'Energy' }));
const knn = new GT.KNN().load([...A, ...B]);
let ok = 0, n = 0;
for (const [p, t, want] of [[[1,0,0,1],true,'Force'],[[0,1,1,0],false,'Energy']]) for (let i = 0; i < 50; i++) {
  const r = knn.predict(GT.features(hand(p.map(Boolean), t, 0.02))); n++; if (r.label === want && r.confidence > 0.6) ok++;
}
assert(ok / n >= 0.95, `knn accuracy ${ok}/${n}`);
const far = knn.predict(GT.features(hand([1,1,1,1].map(Boolean), true)));
assert(far.label === null || far.confidence < 0.6, 'unrelated gesture must be unsupported/low');
assert.strictEqual(new GT.KNN().predict([0]), null);

// stabiliser: fires once per held sign, re-arms after hand leaves
const s = new GT.Stabilizer(3), out = [];
['A','A','A','A','A',null,'A','A','A','B','B','B'].forEach(l => { const f = s.push(l); if (f) out.push(f); });
assert.deepStrictEqual(out, ['A', 'A', 'B']);
// text joining
assert.strictEqual(GT.joinToken(GT.joinToken('', 'Force'), 'Energy'), 'Force Energy ');
assert.strictEqual(GT.joinToken(GT.joinToken('', 'H'), 'I'), 'HI');
assert.strictEqual(Object.keys(GT.ALL).length >= 26 + 10 + 5 + 27, true);
console.log(`classifier tests passed (knn held-out ${ok}/${n})`);
