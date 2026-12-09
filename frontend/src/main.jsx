import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const FEATURES = [
  { key: 'HighBP', label: 'High blood pressure', hint: 'Have you been told by a health professional that you have high blood pressure?', type: 'select', options: [['0', 'No'], ['1', 'Yes']] },
  { key: 'HighChol', label: 'High cholesterol', hint: 'Have you been told that your cholesterol is high?', type: 'select', options: [['0', 'No'], ['1', 'Yes']] },
  { key: 'BMI', label: 'BMI', hint: 'Body Mass Index. Use a recent value if you know it.', type: 'number', min: 10, max: 80, step: 1 },
  { key: 'Smoker', label: 'Smoking history', hint: 'Have you smoked at least 100 cigarettes in your lifetime?', type: 'select', options: [['0', 'No'], ['1', 'Yes']] },
  { key: 'PhysActivity', label: 'Physical activity', hint: 'Have you done physical activity in the past 30 days, outside of work?', type: 'select', options: [['0', 'No'], ['1', 'Yes']] },
  { key: 'HeartDiseaseorAttack', label: 'Heart disease history', hint: 'Have you ever been told you had heart disease or a heart attack?', type: 'select', options: [['0', 'No'], ['1', 'Yes']] },
  { key: 'GenHlth', label: 'General health', hint: 'How would you rate your general health?', type: 'select', options: [['1', 'Excellent'], ['2', 'Very good'], ['3', 'Good'], ['4', 'Fair'], ['5', 'Poor']] },
  { key: 'MentHlth', label: 'Mental health days', hint: 'Days your mental health was not good during the past 30 days.', type: 'number', min: 0, max: 30, step: 1 },
  { key: 'PhysHlth', label: 'Physical health days', hint: 'Days your physical health was not good during the past 30 days.', type: 'number', min: 0, max: 30, step: 1 },
  { key: 'DiffWalk', label: 'Difficulty walking', hint: 'Do you have serious difficulty walking or climbing stairs?', type: 'select', options: [['0', 'No'], ['1', 'Yes']] },
  { key: 'Age', label: 'Age group', hint: 'Choose the age group used by the survey.', type: 'select', options: [['1', '18–24'], ['2', '25–29'], ['3', '30–34'], ['4', '35–39'], ['5', '40–44'], ['6', '45–49'], ['7', '50–54'], ['8', '55–59'], ['9', '60–64'], ['10', '65–69'], ['11', '70–74'], ['12', '75–79'], ['13', '80+']] },
];


const STEPS = [
  { title: 'About you', keys: ['Age', 'BMI', 'GenHlth'] },
  { title: 'Medical history', keys: ['HighBP', 'HighChol', 'HeartDiseaseorAttack', 'DiffWalk'] },
  { title: 'Lifestyle', keys: ['Smoker', 'PhysActivity', 'MentHlth', 'PhysHlth'] },
];
const BY_KEY = Object.fromEntries(FEATURES.map((f) => [f.key, f]));
const EMPTY = Object.fromEntries(FEATURES.map((f) => [f.key, '']));
const EXAMPLE = { HighBP: '1', HighChol: '1', BMI: '28', Smoker: '0', PhysActivity: '1', HeartDiseaseorAttack: '0', GenHlth: '2', MentHlth: '2', PhysHlth: '1', DiffWalk: '0', Age: '5' };
const valid = (f, v) => v !== '' && (f.type !== 'number' || (Number(v) >= f.min && Number(v) <= f.max));

function Question({ f, value, set }) {
  return <fieldset className="q">
    <legend>{f.label}</legend><p>{f.hint}</p>
    {f.type === 'select'
      ? <div className="choices">{f.options.map(([v, text]) => <label key={v} className={value === v ? 'on' : ''}>
          <input type="radio" name={f.key} checked={value === v} onChange={() => set(v)} />{text}</label>)}</div>
      : <><input className="num" type="number" aria-label={f.label} min={f.min} max={f.max} value={value} placeholder={`${f.min} to ${f.max}`} onChange={(e) => set(e.target.value)} />
          <input type="range" aria-label={`${f.label} slider`} min={f.min} max={f.max} value={value === '' ? f.min : value} onChange={(e) => set(e.target.value)} />
          {value !== '' && !valid(f, value) && <p className="err">Enter a value from {f.min} to {f.max}.</p>}</>}
  </fieldset>;
}

function App() {
  const [values, setValues] = useState(EMPTY);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const answered = FEATURES.filter((f) => valid(f, values[f.key])).length;
  const ready = STEPS[step].keys.every((k) => valid(BY_KEY[k], values[k]));
  const go = (n) => { setStep(n); setError(''); window.scrollTo({ top: 0, behavior: 'smooth' }); };
  const restart = () => { setValues(EMPTY); setResult(null); go(0); };

  async function next(e) {
    e.preventDefault();
    if (!ready) return;
    if (step < STEPS.length - 1) return go(step + 1);
    setBusy(true); setError('');
    try {
      const body = JSON.stringify(Object.fromEntries(Object.entries(values).map(([k, v]) => [k, Number(v)])));
      const res = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error);
      setResult(data);
    } catch (err) { setError('The result could not be calculated. Check that the server is running and try again.'); }
    setBusy(false);
  }

  const pct = result ? Math.round(result.probability * 100) : 0;
  return <>
    <header><div className="brand"><img src="/logo.svg" alt="" /><b>Diabetes Risk Predictor</b></div>
      <button className="link" onClick={() => { setValues(EXAMPLE); setResult(null); go(0); }}>Fill with example</button></header>
    <main>
      {result ? <section className="panel result" aria-live="polite">
        <div className={`ring ${result.prediction ? 'warn' : ''}`} style={{ '--p': pct }}><span>{pct}%<small>model score</small></span></div>
        <h1>{result.label}</h1>
        <p>This is how the model classifies a profile like yours. The score is not a calibrated personal risk, and this is not a diagnosis. If you have concerns, talk to a healthcare professional.</p>
        <div className="actions"><button className="ghost" onClick={() => { setResult(null); go(0); }}>Edit answers</button><button className="main" onClick={restart}>Start again</button></div>
      </section> : <>
        <h1>{STEPS[step].title}</h1>
        <p className="lead">Step {step + 1} of 3 · {answered} of {FEATURES.length} answered</p>
        <div className="bar"><i style={{ width: `${(answered / FEATURES.length) * 100}%` }} /></div>
        <form onSubmit={next} noValidate>
          <div className="panel" key={step}>{STEPS[step].keys.map((k) => <Question key={k} f={BY_KEY[k]} value={values[k]} set={(v) => setValues((c) => ({ ...c, [k]: v }))} />)}</div>
          {error && <p className="err" role="alert">{error}</p>}
          <div className="actions">
            <button type="button" className="ghost" disabled={step === 0} onClick={() => go(step - 1)}>Back</button>
            <button className="main" disabled={!ready || busy}>{busy ? 'Calculating…' : step === 2 ? 'See my result' : 'Continue'}</button>
          </div>
        </form></>}
      <footer>Educational use only. Answers are sent to this app’s server to compute the result.<br />Oussema Cherif · 3GLSI · ISI Kef</footer>
    </main>
  </>;
}

createRoot(document.getElementById('root')).render(<App />);
