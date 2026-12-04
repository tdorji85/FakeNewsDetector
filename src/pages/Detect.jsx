import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import Layout from "../components/Layout.jsx";
import { analyzeStory } from "../lib/analyzeStory.js";

// Colours each word by how much it pushed the model toward Fake (red) or Truth (green).
function WordHighlight({ words }) {
  const strongest = Math.max(...words.map((w) => Math.abs(w.score)), 0) || 1;
  return (
    <div className="word-highlight">
      <p className="word-highlight-title">Word highlighting</p>
      <p className="word-highlight-text">
        {words.map((word, index) => {
          if (!word.score) return <span key={index}>{word.text}</span>;
          const side = word.score < 0 ? "fake" : "truth";
          const strength = 0.15 + 0.6 * (Math.abs(word.score) / strongest);
          return (
            <mark
              key={index}
              className={`word ${side}`}
              style={{ "--strength": strength }}
              title={`${side === "fake" ? "Toward Fake" : "Toward Truth"} (${word.score.toFixed(3)})`}
            >
              {word.text}
            </mark>
          );
        })}
      </p>
      <p className="word-legend">
        <mark className="word fake" style={{ "--strength": 0.45 }}>toward Fake</mark>
        <mark className="word truth" style={{ "--strength": 0.45 }}>toward Truth</mark>
        <span>Darker = stronger. Plain words were unknown or ignored.</span>
      </p>
    </div>
  );
}

export default function Detect() {
  const storyRef = useRef(null);
  const [story, setStory] = useState("");
  const [error, setError] = useState(false);
  const [status, setStatus] = useState("");
  const [reading, setReading] = useState(null);

  const [loading, setLoading] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();
    const text = story.trim();

    if (text.length < 30) {
      setError(true);
      setReading(null);
      storyRef.current?.focus();
      return;
    }

    setError(false);
    setLoading(true);
    setStatus("Reading the story...");

    try {
      setReading(await analyzeStory(text));
      setStatus("Analysis complete.");
    } catch (failure) {
      setReading(null);
      setStatus(failure.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <Layout
      footerNote="Results are educational and should be checked against trusted sources."
      action={
        <Link className="button button-dark button-small" to="/">
          Back home
        </Link>
      }
    >
      <div className="shell detect-layout">
        <section className="detector-panel" aria-labelledby="detector-title">
          <div className="panel-heading">
            <p className="section-kicker">Detection workspace</p>
            <h1 id="detector-title">Check a story.</h1>
            <p>Paste a headline or a short article. FakeNewsDetector will return a clear, explainable reading.</p>
          </div>
          <form className="detector-form" onSubmit={handleSubmit} noValidate>
            <div className="field">
              <label htmlFor="story">Story or claim</label>
              <textarea
                id="story"
                ref={storyRef}
                name="story"
                rows="11"
                required
                value={story}
                placeholder="Paste the headline or article you want to inspect..."
                onChange={(event) => setStory(event.target.value)}
              />
              {error && <p className="field-error">Please paste a story before checking it.</p>}
            </div>
            <div className="form-footer">
              <button className="button button-accent" type="submit" disabled={loading}>
                Analyze the news<span aria-hidden="true">→</span>
              </button>
              <p className="form-status" role="status" aria-live="polite">
                {status}
              </p>
            </div>
          </form>
        </section>

        <aside className="result-panel" aria-labelledby="result-title" aria-live="polite">
          {!reading ? (
            <div className="result-empty">
              <p className="section-kicker">Result</p>
              <h2 id="result-title">Waiting for a story.</h2>
              <p>Your verdict, confidence, and the reasons behind it will appear here.</p>
              <div className="empty-marks" aria-hidden="true">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          ) : (
            <div className="result-content">
              <div className="result-top">
                <p className="section-kicker">Result</p>
                <span className={`verdict ${reading.tone}`}>{reading.label}</span>
              </div>
              <h2 id="result-title">{reading.headline}</h2>
              <p className="confidence-copy">Confidence {reading.score}%</p>
              <div className="split-labels">
                <span className="split-fake">Fake {reading.fake_percent}%</span>
                <span className="split-truth">Truth {reading.truth_percent}%</span>
              </div>
              <div
                className="split-track"
                role="img"
                aria-label={`Fake ${reading.fake_percent}%, Truth ${reading.truth_percent}%`}
              >
                <span className="split-bar fake" style={{ width: `${reading.fake_percent}%` }}></span>
                <span className="split-bar truth" style={{ width: `${reading.truth_percent}%` }}></span>
              </div>
              {reading.words?.length > 0 && <WordHighlight words={reading.words} />}
              <dl className="signal-list">
                <div>
                  <dt>Language</dt>
                  <dd>{reading.language}</dd>
                </div>
                <div>
                  <dt>Source signals</dt>
                  <dd>{reading.source}</dd>
                </div>
                <div>
                  <dt>Caution</dt>
                  <dd>{reading.caution}</dd>
                </div>
              </dl>
              <p className="result-note">{reading.note}</p>
            </div>
          )}
        </aside>
      </div>
    </Layout>
  );
}
