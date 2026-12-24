import React, { useEffect, useId, useRef, useState } from 'react';

async function request(path, body) {
  const response = await fetch('/api/live/' + path, body === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The local server could not complete that action.');
  return data;
}

function Capture({ title, submitText, onCapture, busy, expectedLength }) {
  const fieldId = useId();
  const hintId = useId();
  const input = useRef(null);
  const events = useRef([]);
  const held = useRef(new Map());
  const [typed, setTyped] = useState('');
  const [complete, setComplete] = useState(false);
  const [error, setError] = useState('');

  function clear(message = '', focus = true) {
    events.current = [];
    held.current.clear();
    setTyped('');
    setComplete(false);
    setError(message);
    if (focus) input.current?.focus();
  }

  function keyDown(event) {
    if (busy || event.key === 'Tab' || event.key === 'Escape') return;
    if (event.key === 'Enter') return;
    if (event.key === 'Backspace' || event.key === 'Delete') {
      event.preventDefault();
      clear('Start this attempt again so the timings stay aligned.');
      return;
    }
    if (event.ctrlKey || event.metaKey || event.altKey || !/^[ -~]$/.test(event.key)) return;

    event.preventDefault();
    if (event.repeat || held.current.has(event.code) || events.current.length >= 24) return;

    const entry = {key: event.key, down: event.timeStamp, up: null};
    events.current.push(entry);
    held.current.set(event.code, entry);
    setTyped(events.current.map(item => item.key).join(''));
    setComplete(false);
    setError('');
  }

  function keyUp(event) {
    const entry = held.current.get(event.code);
    if (!entry) return;
    entry.up = event.timeStamp;
    held.current.delete(event.code);
    setComplete(held.current.size === 0);
  }

  async function submit(event) {
    event.preventDefault();
    if (!complete || busy) return;
    const rows = events.current;
    const capture = {
      typed,
      hold: rows.map(item => Math.max(0, item.up - item.down)),
      gap: rows.slice(1).map((item, index) => Math.max(0, item.down - rows[index].down)),
    };
    try {
      await onCapture(capture);
      clear('', false);
    } catch (error) {
      clear(error.message);
    }
  }

  const ready = complete && typed.length >= 6 && !busy;
  return <form className="capture" onSubmit={submit}>
    <label htmlFor={fieldId}>{title}</label>
    <p id={hintId} className="fieldhint">Type naturally, then release the last key. {expectedLength ? `Expected length: ${expectedLength} characters.` : ''}</p>
    <input ref={input} id={fieldId} type="password" value={typed} readOnly={busy}
      autoComplete="off" spellCheck={false} aria-describedby={hintId}
      placeholder="Type the demo passphrase" onKeyDown={keyDown} onKeyUp={keyUp}
      onPaste={event => { event.preventDefault(); clear('Type it on the keyboard to capture your rhythm.'); }}
      onDrop={event => { event.preventDefault(); clear('Type it on the keyboard to capture your rhythm.'); }}
      onChange={() => clear('Type it on the keyboard to capture your rhythm.')}
      onBlur={() => { if (held.current.size) clear('The field lost focus mid-attempt. Try again.', false); }} />
    <div className="live-actions">
      <button className="primary" disabled={!ready}>{busy ? 'Checking…' : submitText}</button>
      <button type="button" disabled={busy || !typed} onClick={() => clear()}>Clear</button>
    </div>
    {error && <p className="error" role="alert">{error}</p>}
  </form>;
}

function Comparison({ result }) {
  const [kind, setKind] = useState('hold');
  const current = kind === 'hold' ? result.holds : result.gaps;
  const reference = kind === 'hold' ? result.profile_holds : result.profile_gaps;
  const max = Math.max(1, ...(current ?? []), ...(reference ?? []));

  return <section className="live-result" aria-live="polite">
    <div className="section-head">
      <div><p className="eyebrow">VERIFICATION RESULT</p>
        <h2 className={result.decision.toLowerCase()}>{result.decision === 'Accept' ? 'Access accepted' : 'Access declined'}</h2></div>
    </div>
    <p>{result.reason}</p>
    <div className="checks">
      <div><span>Passphrase</span><strong>{result.password_match ? 'Matched' : 'Different'}</strong></div>
      <div><span>Typing rhythm</span><strong>{result.rhythm_match === undefined ? 'Passphrase required' : result.rhythm_match ? 'Matched' : 'Outside profile'}</strong></div>
    </div>
    {current && <>
      <div className="section-head live-chart-header">
        <h3>Compare the rhythm</h3>
        <div className="live-actions" role="group" aria-label="Timing measure">
          <button onClick={() => setKind('hold')} aria-pressed={kind === 'hold'}>Key holds</button>
          <button onClick={() => setKind('gap')} aria-pressed={kind === 'gap'}>Key intervals</button>
        </div>
      </div>
      <p className="chart-key"><span>● Enrolled profile</span><span>● Current attempt</span> <span>Milliseconds</span></p>
      <div className="timing-comparison">
        {current.map((value, index) => <div key={index} className="timing-row">
          <span>{kind === 'hold' ? `Key ${index + 1}` : `${index + 1} → ${index + 2}`}</span>
          <div className="timing-lines" role="img" aria-label={`Profile ${reference[index]} milliseconds, attempt ${value} milliseconds`}>
            <i style={{width: Math.max(1, reference[index] / max * 100) + '%'}} />
            <i style={{width: Math.max(1, value / max * 100) + '%'}} />
          </div>
          <span>{reference[index]} / {value}</span>
        </div>)}
      </div>
    </>}
  </section>;
}

const techniques = {
  neural: {label: 'Neural network', description: 'Learns which timing deviations tend to belong to the enrolled typist.'},
  fuzzy: {label: 'Fuzzy system', description: 'Uses rules for close, moderate, or far key holds and intervals.'},
  hybrid: {label: 'Hybrid', description: 'Combines 60% neural score and 40% fuzzy score to decide access.'},
};

function techniqueScore(value) {
  return (100 * value).toFixed(1);
}

function ModelAnalysis({ result }) {
  if (!result.models) return null;
  const [holds, intervals, highHolds, highIntervals] = result.features;
  const rule = result.fuzzy_rule;
  return <section className="model-analysis" aria-label="How each technique scored this attempt">
    <div className="section-head">
      <div><h2>How each technique scored this attempt</h2>
      <p className="muted">Each score is out of 100. A technique accepts at or above its cutoff. The hybrid controls the final decision.</p></div>
    </div>
    <div className="decisions">
      {result.models.map(model => <article className="decision" key={model.key}>
        <h3>{techniques[model.key].label}</h3>
        <div className={'verdict ' + model.decision.toLowerCase()}>{model.decision}</div>
        <p>{techniques[model.key].description}</p>
        <div className="score"><span>Match score</span><strong>{techniqueScore(model.score)} / 100</strong></div>
        <div className="score"><span>Accept at</span><strong>{techniqueScore(model.threshold)} / 100</strong></div>
      </article>)}
    </div>
    <details className="live-technical">
      <summary>See timing features and the strongest fuzzy rule</summary>
      <p>Higher deviations mean the attempt was farther from the enrolled rhythm. These values are scaled using the profile’s enrollment samples.</p>
      <div className="checks">
        <div><span>Mean key hold deviation</span><strong>{holds.toFixed(3)}</strong></div>
        <div><span>Mean key interval deviation</span><strong>{intervals.toFixed(3)}</strong></div>
        <div><span>85th-percentile hold deviation</span><strong>{highHolds.toFixed(3)}</strong></div>
        <div><span>85th-percentile interval deviation</span><strong>{highIntervals.toFixed(3)}</strong></div>
      </div>
      <p><strong>Strongest fuzzy rule:</strong> {rule.holds} holds and {rule.intervals} intervals ({techniqueScore(rule.strength)}% activation).</p>
    </details>
  </section>;
}

export default function Live() {
  const [profiles, setProfiles] = useState([]);
  const [required, setRequired] = useState(8);
  const [selected, setSelected] = useState('');
  const [step, setStep] = useState('setup');
  const [name, setName] = useState('');
  const [phrase, setPhrase] = useState('');
  const [samples, setSamples] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyError, setHistoryError] = useState('');
  const profile = profiles.find(p => String(p.id) === selected);

  useEffect(() => {
    let active = true;
    request('profiles').then(data => {
      if (!active) return;
      setProfiles(data.profiles);
      setRequired(data.samples_required);
      if (data.profiles.length) {
        setSelected(String(data.profiles[0].id));
        setStep('verify');
      }
    }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    setHistory([]);
    setHistoryError('');
    if (selected) request('history/' + selected).then(data => {
      if (active) setHistory(data.attempts);
    }).catch(e => { if (active) setHistoryError(e.message); });
    return () => { active = false; };
  }, [selected, result]);

  function resetEnrollment() {
    setSamples([]);
    setPhrase('');
    setName('');
  }

  function changeStep(nextStep) {
    if (busy) return;
    setResult(null);
    setError('');
    if (nextStep !== 'collect') resetEnrollment();
    setStep(nextStep);
  }

  function begin(event) {
    event.preventDefault();
    if (!name.trim() || !/^[ -~]{6,24}$/.test(phrase) || !phrase.trim()) {
      setError('Enter a profile name and a demo passphrase with 6–24 printable characters.');
      return;
    }
    setError('');
    setStep('collect');
  }

  async function collect(capture) {
    if (capture.typed !== phrase) throw new Error('That repetition differs from the chosen passphrase. Try again.');
    const next = [...samples, capture];
    if (next.length < required) {
      setSamples(next);
      return;
    }

    setBusy(true);
    try {
      const enrolled = await request('enroll', { name, phrase, samples: next });
      setProfiles(current => [enrolled, ...current]);
      setSelected(String(enrolled.id));
      resetEnrollment();
      setStep('verify');
      setResult(null);
      setError('');
    } catch (e) {
      // Return to setup so invalid or inconsistent enrollment can be redone.
      resetEnrollment();
      setStep('setup');
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function verify(capture) {
    if (!profile) throw new Error('Select an enrolled profile.');
    setBusy(true);
    setResult(null);
    try {
      setResult(await request('verify', { ...capture, profile_id: profile.id }));
    } finally {
      setBusy(false);
    }
  }

  return <main>
    <header className="mast">
      <span className="brand"><span className="mark">▥</span> TypePrint</span>
    </header>
    <section className="hero live-hero">
      <p className="eyebrow">LIVE TWO-CHECK DEMO</p>
      <h1>Same passphrase.<br/><em>Your typing rhythm.</em></h1>
      <p>Enroll your typing. Then let someone else try the same demo passphrase and see how the two checks respond.</p>
    </section>
    <nav className="live-tabs" aria-label="Live demo">
      <button aria-pressed={step !== 'verify'} disabled={busy} onClick={() => changeStep('setup')}>Enroll profile</button>
      <button aria-pressed={step === 'verify'} disabled={busy || !profiles.length} onClick={() => changeStep('verify')}>Verify attempt</button>
    </nav>
    {error && <p className="error" role="alert">{error}</p>}

    <div className="live-layout">
      <section className="live-panel">
        {step === 'setup' && <>
          <p className="eyebrow">01 · CHOOSE</p><h2>Create a profile</h2>
          <p className="muted">Choose a passphrase just for this demonstration. You’ll type it {required} times to enroll.</p>
          <form className="setup" onSubmit={begin}>
            <label htmlFor="live-name">Profile name</label>
            <input id="live-name" value={name} onChange={e => setName(e.target.value)} maxLength={32} required placeholder="e.g. Presenter" autoComplete="off" />
            <label htmlFor="live-phrase">Choose a demo passphrase</label>
            <input id="live-phrase" type="password" value={phrase} onChange={e => setPhrase(e.target.value)}
              autoComplete="new-password" minLength={6} maxLength={24} required placeholder="6–24 keyboard characters" />
            <button className="primary">Start enrollment</button>
          </form>
        </>}
        {step === 'collect' && <>
          <p className="eyebrow">02 · ENROLL</p>
          <h2>Sample {samples.length + 1} of {required}</h2>
          <progress value={samples.length} max={required} aria-label="Enrollment progress" />
          <Capture title="Retype your chosen passphrase" expectedLength={phrase.length}
            submitText={samples.length === required - 1 ? 'Save profile' : 'Save sample'}
            onCapture={collect} busy={busy} />
        </>}
        {step === 'verify' && <>
          <p className="eyebrow">03 · VERIFY</p><h2>Try the same passphrase</h2>
          <label htmlFor="live-profile">Enrolled profile</label>
          <select id="live-profile" value={selected} disabled={busy} onChange={e => {setSelected(e.target.value);setResult(null);}}>
            {profiles.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          {profile && <Capture key={profile.id} title="Enter the demo passphrase" expectedLength={profile.phrase_length}
            submitText="Verify typing" onCapture={verify} busy={busy} />}
        </>}
      </section>
      <aside className="live-panel live-side">
        {result ? <Comparison result={result} key={result.distance + result.decision} /> : <>
          <p className="eyebrow">HOW IT WORKS</p>
          <h2>Two checks, one decision</h2>
          <ol>
            <li><strong>Passphrase.</strong> The verifier checks the passphrase you entered.</li>
            <li><strong>Rhythm.</strong> It compares your key holds and intervals with the enrolled profile.</li>
          </ol>
          <p className="muted">For the demo, have the enrolled person try first. Then share the demo passphrase with guests and compare their results on the same keyboard.</p>
        </>}
      </aside>
    </div>
    {result && <ModelAnalysis result={result} />}
    {step === 'verify' && (history.length > 0 || historyError) && <details className="benchmark">
      <summary>Recent attempts <span>Saved locally</span></summary>
      {historyError && <p className="error" role="alert">{historyError}</p>}
      <div className="table-wrap"><table><thead><tr><th>Attempt</th><th>Passphrase</th><th>Neural</th><th>Fuzzy</th><th>Hybrid</th><th>Access</th></tr></thead>
      <tbody>{history.map(row => <tr key={row.id}><td>{row.id}</td><td>{row.password_match ? 'Matched' : 'Different'}</td>
        {Object.keys(techniques).map(key => {
          const model = row.models.find(item => item.key === key);
          return <td key={key}>{model ? `${model.decision} · ${techniqueScore(model.score)}` : '—'}</td>;
        })}
        <td>{row.decision}</td></tr>)}</tbody></table></div>
    </details>}
    <footer>TypePrint · Local classroom demonstration</footer>
  </main>;
}
