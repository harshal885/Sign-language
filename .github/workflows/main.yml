const { useState, useEffect, useRef, useMemo } = React;
const html = htm.bind(React.createElement);
const { VOCAB, ALL, features, baseline, KNN, Stabilizer, joinToken, BASELINE_LABELS } = window.GT;

const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const CONN = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

/* ---------- storage: REST API with localStorage fallback ---------- */
const LS = { get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }, set: (k, v) => localStorage.setItem(k, JSON.stringify(v)) };
async function api(path, opt = {}) {
  const r = await fetch('/api' + path, { headers: { 'Content-Type': 'application/json' }, ...opt });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}
const store = {
  async history() { try { return await api('/history'); } catch { return LS.get('gt_history', []); } },
  async addHistory(text) { try { await api('/history', { method: 'POST', body: JSON.stringify({ text }) }); } catch { LS.set('gt_history', [{ id: Date.now(), text, created_at: new Date().toISOString() }, ...LS.get('gt_history', [])]); } },
  async delHistory(id) { try { await api('/history/' + id, { method: 'DELETE' }); } catch { LS.set('gt_history', LS.get('gt_history', []).filter(h => h.id !== id)); } },
  async clearHistory() { try { await api('/history', { method: 'DELETE' }); } catch { LS.set('gt_history', []); } },
  async samples() { try { return await api('/samples'); } catch { return LS.get('gt_samples', []); } },
  async addSamples(label, category, vectors) {
    try { await api('/samples', { method: 'POST', body: JSON.stringify({ label, category, vectors }) }); }
    catch { LS.set('gt_samples', [...LS.get('gt_samples', []), ...vectors.map(vec => ({ label, category, vec }))]); }
  },
  async delSamples(label) { try { await api('/samples?label=' + encodeURIComponent(label), { method: 'DELETE' }); } catch { LS.set('gt_samples', LS.get('gt_samples', []).filter(s => s.label !== label)); } },
};

/* ---------- camera + MediaPipe hook ---------- */
let landmarkerPromise;
function getLandmarker() {
  landmarkerPromise = landmarkerPromise || (async () => {
    const V = await import(MP + '/vision_bundle.mjs');
    const fs = await V.FilesetResolver.forVisionTasks(MP + '/wasm');
    const make = delegate => V.HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: 'VIDEO', numHands: 1 });
    try { return await make('GPU'); } catch { return await make('CPU'); }
  })();
  landmarkerPromise.catch(() => { landmarkerPromise = null; });
  return landmarkerPromise;
}
function useCamera(onFrame) {
  const video = useRef(), canvas = useRef(), stream = useRef(null), raf = useRef(0), cb = useRef(onFrame);
  cb.current = onFrame;
  const [state, setState] = useState('idle'), [error, setError] = useState('');
  const stop = () => {
    cancelAnimationFrame(raf.current);
    if (stream.current) stream.current.getTracks().forEach(t => t.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    const c = canvas.current; if (c) c.getContext('2d').clearRect(0, 0, c.width, c.height);
    setState('idle');
  };
  const draw = lm => {
    const c = canvas.current, v = video.current; if (!c || !v) return;
    c.width = v.videoWidth; c.height = v.videoHeight;
    const g = c.getContext('2d'); g.clearRect(0, 0, c.width, c.height);
    if (!lm) return;
    g.strokeStyle = '#8b7cff'; g.lineWidth = 3;
    for (const [a, b] of CONN) { g.beginPath(); g.moveTo(lm[a].x * c.width, lm[a].y * c.height); g.lineTo(lm[b].x * c.width, lm[b].y * c.height); g.stroke(); }
    g.fillStyle = '#3b82f6';
    for (const p of lm) { g.beginPath(); g.arc(p.x * c.width, p.y * c.height, 4, 0, 7); g.fill(); }
  };
  const start = async () => {
    setState('loading'); setError('');
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw Object.assign(new Error('Camera needs HTTPS or localhost.'), { name: 'Insecure' });
      const lmk = await getLandmarker();
      stream.current = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 }, audio: false });
      video.current.srcObject = stream.current; await video.current.play();
      setState('running');
      let last = -1;
      const loop = () => {
        if (!stream.current) return;
        const v = video.current;
        if (v.readyState >= 2 && v.currentTime !== last) {
          last = v.currentTime;
          const res = lmk.detectForVideo(v, performance.now());
          const lm = (res.landmarks && res.landmarks[0]) || null;
          draw(lm); cb.current(lm);
        }
        raf.current = requestAnimationFrame(loop);
      };
      loop();
    } catch (e) {
      stop(); setState(e.name === 'NotAllowedError' ? 'denied' : 'error');
      setError(e.name === 'NotAllowedError' ? 'Camera permission was denied. Allow camera access in your browser settings and try again.'
        : e.name === 'NotFoundError' ? 'No camera found on this device.' : e.message || 'Could not start the camera.');
    }
  };
  useEffect(() => stop, []);
  return { video, canvas, state, error, start, stop };
}
function CameraView({ cam }) {
  return html`<div>
    <div className="cam">
      <video ref=${cam.video} playsInline muted></video><canvas ref=${cam.canvas}></canvas>
      ${cam.state === 'idle' && html`<div className="absolute inset-0 flex items-center justify-center mut text-center p-4">Camera is off. Frames are processed on this device and never uploaded.</div>`}
      ${cam.state === 'loading' && html`<div className="absolute inset-0 flex flex-col gap-3 items-center justify-center"><div className="spin"></div><span className="mut text-sm">Loading hand-tracking model…</span></div>`}
    </div>
    ${cam.error && html`<div role="alert" className="card2 mt-2 text-sm" style=${{ color: '#ff8a8a' }}>⚠ ${cam.error}</div>`}
    <div className="flex gap-2 mt-3">
      <button className="btn btn-p" disabled=${cam.state === 'running' || cam.state === 'loading'} onClick=${cam.start}>▶ Start Camera</button>
      <button className="btn" disabled=${cam.state !== 'running'} onClick=${cam.stop}>■ Stop Camera</button>
    </div></div>`;
}

/* ---------- recognition glue ---------- */
function recognize(lm, knn, thr) {
  if (!lm) return { msg: 'No hand detected' };
  const k = knn.predict(features(lm));
  if (k && k.label && k.confidence >= thr) return k;
  const b = baseline(lm);
  if (b && b.confidence >= thr) return b;
  if (k && k.label) return { msg: 'Low confidence — hold the sign steady', confidence: k.confidence, guess: k.label };
  return { msg: knn.data.length ? 'Unsupported gesture' : 'Unsupported gesture — train it in the Learning Center' };
}
const samePred = (a, b) => a && b && a.label === b.label && a.msg === b.msg && Math.round((a.confidence || 0) * 100) === Math.round((b.confidence || 0) * 100);

/* ---------- text to speech ---------- */
function Speech({ text }) {
  const [voices, setVoices] = useState([]), [vi, setVi] = useState(0);
  const ok = 'speechSynthesis' in window;
  useEffect(() => {
    if (!ok) return;
    const load = () => setVoices(speechSynthesis.getVoices().filter(v => v.lang.startsWith('en')));
    load(); speechSynthesis.addEventListener('voiceschanged', load);
    return () => { speechSynthesis.removeEventListener('voiceschanged', load); speechSynthesis.cancel(); };
  }, []);
  if (!ok) return html`<p className="mut text-sm">Text-to-speech is not supported in this browser.</p>`;
  const play = () => {
    if (speechSynthesis.paused) return speechSynthesis.resume();
    if (!text.trim()) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text); if (voices[vi]) u.voice = voices[vi]; u.lang = 'en-US';
    speechSynthesis.speak(u);
  };
  return html`<div className="flex flex-wrap gap-2 items-center">
    <button className="btn" onClick=${play} disabled=${!text.trim()}>🔊 Play</button>
    <button className="btn" onClick=${() => speechSynthesis.pause()}>⏸ Pause</button>
    <button className="btn" onClick=${() => speechSynthesis.cancel()}>⏹ Stop</button>
    <select aria-label="Voice" style=${{ maxWidth: 240 }} value=${vi} onChange=${e => setVi(+e.target.value)}>
      ${voices.length ? voices.map((v, i) => html`<option key=${i} value=${i}>${v.name} (${v.lang})</option>`) : html`<option>Default voice</option>`}
    </select></div>`;
}

/* ---------- pages ---------- */
function Home({ go, stats }) {
  const feats = [['📷', 'Live gesture recognition', 'MediaPipe Hands tracks 21 landmarks in real time.'], ['🧪', 'STEM vocabulary', 'Maths, Computer Science, Physics and Chemistry terms.'],
    ['🔊', 'Text & speech', 'Build sentences and hear them spoken.'], ['🎓', 'Learning Center', 'Record your own signs and practise them.'], ['🕘', 'History', 'Translations saved locally in SQLite.'], ['🔒', 'Private', 'Video never leaves your device.']];
  return html`<div className="grid gap-6">
    <div className="card text-center py-10">
      <div style=${{ fontSize: 56 }}>🤟</div>
      <h1 className="text-4xl md:text-5xl font-extrabold grad">GestureType</h1>
      <p className="mut max-w-2xl mx-auto mt-3">A vision-based sign language translator for technical STEM vocabulary. Show a gesture to your camera and GestureType turns it into letters, numbers, symbols and STEM words.</p>
      <button className="btn btn-p mt-6" onClick=${() => go('translator')}>Start Translation →</button>
    </div>
    <div className="grid gap-4 grid-cols-2 md:grid-cols-4">
      ${[['Vocabulary items', Object.values(ALL).length], ['Gestures trained', stats.gestures], ['Training samples', stats.samples], ['Translations saved', stats.translations]].map(([l, v]) => html`<div key=${l} className="card text-center"><div className="text-3xl font-extrabold grad">${v}</div><div className="mut text-sm">${l}</div></div>`)}
    </div>
    <div className="grid gap-4 md:grid-cols-3">${feats.map(([i, t, d]) => html`<div key=${t} className="card"><div className="text-2xl">${i}</div><h3 className="font-bold mt-1">${t}</h3><p className="mut text-sm">${d}</p></div>`)}</div>
  </div>`;
}

function Translator({ knn, onSaved }) {
  const [text, setText] = useState(''), [pred, setPred] = useState(null), [thr, setThr] = useState(0.6), [copied, setCopied] = useState(false);
  const stab = useRef(new Stabilizer(12));
  const cam = useCamera(lm => {
    const r = recognize(lm, knn, thr);
    setPred(p => (samePred(p, r) ? p : r));
    const fired = stab.current.push(r.label || null);
    if (fired) setText(t => joinToken(t, fired));
  });
  const del = () => setText(t => { const m = t.match(/(\S+) $/); return m && ALL[m[1]] && ALL[m[1]].kind === 'word' ? t.slice(0, -(m[1].length + 1)) : t.slice(0, -1); });
  const copy = async () => { try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1200); } catch { alert('Copy failed — select the text and copy manually.'); } };
  const save = async () => { if (!text.trim()) return; await store.addHistory(text.trim()); onSaved(); setText(''); };
  const conf = Math.round(((pred && pred.confidence) || 0) * 100);
  return html`<div className="grid gap-5 lg:grid-cols-2">
    <div className="card"><h2 className="font-bold text-lg mb-3">Live Translator</h2><${CameraView} cam=${cam} />
      <label className="block mt-4 text-sm mut">Minimum confidence: ${Math.round(thr * 100)}%</label>
      <input type="range" min="0.3" max="0.95" step="0.05" value=${thr} onChange=${e => setThr(+e.target.value)} />
      <p className="mut text-xs mt-2">${knn.data.length ? `Trained model active (${new Set(knn.data.map(d => d.label)).size} gestures). ` : ''}Built-in <b>demo baseline</b> (rule-based) recognises finger-count digits 0–5 only. Train more signs in the Learning Center.</p>
    </div>
    <div className="grid gap-5 content-start">
      <div className="card" aria-live="polite"><div className="mut text-sm">Recognised</div>
        ${pred && pred.label ? html`<div className="text-4xl font-extrabold grad my-1">${pred.label}</div><div className="flex items-center gap-3"><div className="bar flex-1"><i style=${{ width: conf + '%' }}></i></div><b>${conf}%</b><span className="chip">${pred.source === 'trained' ? 'trained model' : 'demo baseline'}</span></div>`
          : html`<div className="text-lg my-2" style=${{ color: pred && pred.msg !== 'No hand detected' ? '#fbbf24' : 'var(--mut)' }}>${pred ? pred.msg : 'Start the camera and show a gesture'}${pred && pred.guess ? ` (closest: ${pred.guess}, ${conf}%)` : ''}</div>`}
      </div>
      <div className="card"><h3 className="font-bold mb-2">Translated text</h3>
        <textarea rows="4" aria-label="Translated text" value=${text} onChange=${e => setText(e.target.value)} placeholder="Recognised gestures appear here…"></textarea>
        <div className="flex flex-wrap gap-2 mt-3">
          <button className="btn" onClick=${() => setText('')}>Clear</button><button className="btn" onClick=${copy}>${copied ? 'Copied ✓' : 'Copy'}</button>
          <button className="btn" onClick=${del}>⌫ Delete</button><button className="btn" onClick=${() => setText(t => t + ' ')}>Space</button>
          <button className="btn btn-p" onClick=${save} disabled=${!text.trim()}>Save to history</button></div>
        <div className="mt-4"><${Speech} text=${text} /></div>
      </div></div></div>`;
}

function Vocabulary({ counts }) {
  const cats = Object.keys(VOCAB), [cat, setCat] = useState('Mathematics');
  return html`<div><h2 className="text-2xl font-bold mb-3">STEM Vocabulary</h2>
    <div className="flex flex-wrap gap-2 mb-4">${cats.map(c => html`<button key=${c} className=${'btn ' + (c === cat ? 'btn-p' : '')} onClick=${() => setCat(c)}>${c}</button>`)}</div>
    <div className="grid gap-3 grid-cols-2 md:grid-cols-4">${VOCAB[cat].map(it => {
      const n = counts[it.t] || 0, base = BASELINE_LABELS.includes(it.t);
      return html`<div key=${it.t} className="card"><div className="font-bold text-lg">${it.t}</div><div className="mut text-xs mb-2">${it.m}</div>
        <span className="chip">${n ? `trained · ${n} samples` : base ? 'demo baseline' : 'not trained'}</span></div>`; })}</div></div>`;
}

function Learning({ knn, counts, reload }) {
  const [cat, setCat] = useState('Mathematics'), [target, setTarget] = useState('Addition'), [mode, setModeS] = useState('idle');
  const [prog, setProg] = useState(0), [match, setMatch] = useState(null), [passes, setPasses] = useState(LS.get('gt_pass', {}));
  const modeRef = useRef('idle'), buf = useRef([]), stab = useRef(new Stabilizer(10));
  const setMode = m => { modeRef.current = m; setModeS(m); };
  const tgtRef = useRef(target); tgtRef.current = target;
  const cam = useCamera(lm => {
    if (!lm) { setMatch(null); return; }
    if (modeRef.current === 'record') {
      buf.current.push(features(lm)); setProg(buf.current.length);
      if (buf.current.length >= 40) {
        const v = buf.current; buf.current = []; setMode('idle');
        store.addSamples(tgtRef.current, (ALL[tgtRef.current] || {}).cat, v).then(reload);
      }
    } else if (modeRef.current === 'practice') {
      const r = recognize(lm, knn, 0.6), ok = r.label === tgtRef.current;
      setMatch(ok); 
      if (stab.current.push(ok ? r.label : null)) setPasses(p => { const n = { ...p, [tgtRef.current]: (p[tgtRef.current] || 0) + 1 }; LS.set('gt_pass', n); return n; });
    }
  });
  const items = VOCAB[cat], trained = Object.keys(ALL).filter(t => counts[t]).length;
  return html`<div className="grid gap-5 lg:grid-cols-2">
    <div className="card"><h2 className="font-bold text-lg">Learning Center</h2>
      <p className="mut text-sm mb-3">Pick a gesture, <b>record</b> 40 frames of your sign (move your hand slightly), then <b>practise</b> to test the model.</p>
      <${CameraView} cam=${cam} />
      <div className="card2 mt-3"><div className="text-sm mut">Selected gesture</div><div className="text-2xl font-extrabold grad">${target}</div><div className="mut text-sm">${(ALL[target] || {}).m}</div></div>
      <div className="flex flex-wrap gap-2 mt-3">
        <button className="btn btn-p" disabled=${cam.state !== 'running' || mode === 'record'} onClick=${() => { buf.current = []; setProg(0); setMode('record'); }}>● Record samples</button>
        <button className=${'btn ' + (mode === 'practice' ? 'btn-p' : '')} disabled=${cam.state !== 'running'} onClick=${() => { stab.current = new Stabilizer(10); setMatch(null); setMode(mode === 'practice' ? 'idle' : 'practice'); }}>${mode === 'practice' ? 'Stop practice' : '🎯 Practice test'}</button>
        <button className="btn" disabled=${!counts[target]} onClick=${async () => { await store.delSamples(target); reload(); }}>Delete samples</button></div>
      ${mode === 'record' && html`<div className="mt-3"><div className="bar"><i style=${{ width: prog / 40 * 100 + '%' }}></i></div><div className="text-xs mut mt-1">Recording ${prog}/40 — keep the sign in view</div></div>`}
      ${mode === 'practice' && html`<div className="card2 mt-3" aria-live="polite">${match === null ? 'Show the sign…' : match ? '✅ Match!' : '❌ Not matching yet'} · passes: <b>${passes[target] || 0}</b></div>`}
    </div>
    <div className="card"><div className="flex justify-between items-center mb-2"><h3 className="font-bold">Gesture cards</h3><span className="chip">progress: ${trained}/${Object.keys(ALL).length} trained</span></div>
      <div className="bar mb-3"><i style=${{ width: trained / Object.keys(ALL).length * 100 + '%' }}></i></div>
      <div className="flex flex-wrap gap-2 mb-3">${Object.keys(VOCAB).map(c => html`<button key=${c} className=${'btn text-xs ' + (c === cat ? 'btn-p' : '')} onClick=${() => { setCat(c); setTarget(VOCAB[c][0].t); }}>${c}</button>`)}</div>
      <div className="grid grid-cols-3 sm:grid-cols-4 gap-2" style=${{ maxHeight: 420, overflow: 'auto' }}>${items.map(it => html`<button key=${it.t} onClick=${() => setTarget(it.t)} className="card2 text-left" style=${{ border: it.t === target ? '2px solid #8b7cff' : '2px solid transparent', cursor: 'pointer', color: 'inherit' }}>
        <div className="font-bold">${it.t}</div><div className="text-xs mut">${counts[it.t] ? '✔ ' + counts[it.t] + ' samples' : BASELINE_LABELS.includes(it.t) ? 'baseline' : '—'}</div></button>`)}</div>
    </div></div>`;
}

function History({ items, reload }) {
  const [q, setQ] = useState('');
  const list = items.filter(h => h.text.toLowerCase().includes(q.toLowerCase()));
  return html`<div><div className="flex flex-wrap gap-3 items-center mb-4"><h2 className="text-2xl font-bold flex-1">Translation History</h2>
    <input style=${{ maxWidth: 260 }} placeholder="Search…" aria-label="Search history" value=${q} onChange=${e => setQ(e.target.value)} />
    <button className="btn" disabled=${!items.length} onClick=${async () => { if (confirm('Delete all history?')) { await store.clearHistory(); reload(); } }}>Delete all</button></div>
    ${list.length ? html`<div className="grid gap-3">${list.map(h => html`<div key=${h.id} className="card flex gap-3 items-start"><div className="flex-1"><div className="mut text-xs">${new Date(h.created_at).toLocaleString()}</div><div className="mt-1" style=${{ wordBreak: 'break-word' }}>${h.text}</div></div>
      <button className="btn" aria-label="Delete" onClick=${async () => { await store.delHistory(h.id); reload(); }}>🗑</button></div>`)}</div>` : html`<div className="card mut text-center">${items.length ? 'No matches.' : 'No saved translations yet.'}</div>`}</div>`;
}

function About() {
  const tech = ['React 18 · Tailwind CSS', 'Flask REST API · SQLite', 'MediaPipe Hands (HandLandmarker)', 'Distance-weighted k-NN on 63-D landmark vectors', 'Web Speech API (TTS)', 'Optional: TensorFlow/Keras MLP (ml/train_model.py)'];
  return html`<div className="grid gap-5 md:grid-cols-2">
    <div className="card"><h2 className="font-bold text-lg mb-2">Objectives</h2><ul className="mut text-sm list-disc pl-5 grid gap-1"><li>Translate hand gestures into letters, numbers, symbols and STEM terms.</li><li>Camera-only: no gloves or special hardware.</li><li>Privacy-first: landmarks are computed in the browser.</li><li>Extensible: add a sign by recording it, no code change.</li></ul></div>
    <div className="card"><h2 className="font-bold text-lg mb-2">Technologies</h2><ul className="mut text-sm list-disc pl-5 grid gap-1">${tech.map(t => html`<li key=${t}>${t}</li>`)}</ul></div>
    <div className="card md:col-span-2"><h2 className="font-bold text-lg mb-3">System architecture</h2>
      <div className="flex flex-wrap items-center gap-2 text-sm">${['Webcam', 'MediaPipe Hands (21 landmarks)', 'Normalise → 63-D vector', 'k-NN classifier / demo baseline', 'Stabiliser', 'Text + TTS', 'Flask + SQLite'].map((s, i, a) => html`<span key=${s} className="flex items-center gap-2"><span className="card2">${s}</span>${i < a.length - 1 ? '→' : ''}</span>`)}</div>
      <p className="mut text-sm mt-3">Honesty note: the built-in baseline is a rule-based demo for digits 0–5. Every other sign is recognised by the model <i>you</i> train from recorded samples, so accuracy depends on the data you provide; this is a research prototype, not a certified sign-language interpreter.</p></div>
    <div className="card md:col-span-2"><h2 className="font-bold text-lg mb-1">Project information</h2><p className="mut text-sm">GestureType — B.Tech CSE Semester VII Project Phase 2, School of Computer Sciences and Engineering, Sandip University. Guide: Mr. Avinash Taskar. Team: Mandali Geethika, Birari Harshal Dilip, N. Mokshagna, Girase Gaurav.</p></div></div>`;
}

/* ---------- shell ---------- */
const PAGES = [['home', 'Home', '🏠'], ['translator', 'Translate', '📷'], ['vocab', 'Vocabulary', '🧪'], ['learn', 'Learn', '🎓'], ['history', 'History', '🕘'], ['about', 'About', 'ℹ️']];
function App() {
  const [page, setPage] = useState((location.hash || '#home').slice(1)), [theme, setTheme] = useState(LS.get('gt_theme', 'dark'));
  const [hist, setHist] = useState([]), [samples, setSamples] = useState([]);
  const go = p => { location.hash = p; setPage(p); window.scrollTo(0, 0); };
  const reload = async () => { setHist(await store.history()); setSamples(await store.samples()); };
  useEffect(() => { reload(); const h = () => setPage(location.hash.slice(1) || 'home'); addEventListener('hashchange', h); return () => removeEventListener('hashchange', h); }, []);
  useEffect(() => { document.documentElement.dataset.theme = theme; LS.set('gt_theme', theme); }, [theme]);
  const knn = useMemo(() => new KNN().load(samples), [samples]);
  const counts = useMemo(() => { const c = {}; for (const s of samples) c[s.label] = (c[s.label] || 0) + 1; return c; }, [samples]);
  const stats = { translations: hist.length, samples: samples.length, gestures: Object.keys(counts).length };
  const body = { home: html`<${Home} go=${go} stats=${stats} />`, translator: html`<${Translator} knn=${knn} onSaved=${reload} />`, vocab: html`<${Vocabulary} counts=${counts} />`,
    learn: html`<${Learning} knn=${knn} counts=${counts} reload=${reload} />`, history: html`<${History} items=${hist} reload=${reload} />`, about: html`<${About} />` }[page] || html`<${Home} go=${go} stats=${stats} />`;
  return html`<div>
    <header style=${{ background: 'var(--card)', borderBottom: '1px solid var(--line)' }} className="sticky top-0 z-10"><div className="max-w-6xl mx-auto px-4 py-3 flex items-center gap-4">
      <a onClick=${() => go('home')} style=${{ cursor: 'pointer' }} className="font-extrabold text-xl grad">🤟 GestureType</a>
      <nav className="nav hidden md:flex gap-1 flex-1">${PAGES.map(([id, l]) => html`<a key=${id} className=${page === id ? 'on' : ''} onClick=${() => go(id)}>${l}</a>`)}</nav><div className="flex-1 md:hidden"></div>
      <button className="btn" aria-label="Toggle light/dark mode" onClick=${() => setTheme(theme === 'dark' ? 'light' : 'dark')}>${theme === 'dark' ? '☀️' : '🌙'}</button></div></header>
    <main className="max-w-6xl mx-auto px-4 py-6 pb-28 md:pb-10">${body}</main>
    <nav className="tabbar md:hidden">${PAGES.map(([id, l, i]) => html`<a key=${id} className=${page === id ? 'on' : ''} onClick=${() => go(id)}><span style=${{ fontSize: 18 }}>${i}</span>${l}</a>`)}</nav></div>`;
}
ReactDOM.createRoot(document.getElementById('root')).render(html`<${App} />`);
