import { Link } from "react-router-dom";
import Layout from "../components/Layout.jsx";

const steps = [
  ["01", "What is being claimed?", "Separate the central claim from the emotional framing around it."],
  ["02", "What supports it?", "Look for source quality, evidence, and language that signals certainty."],
  ["03", "How confident should you be?", "Get a readable result with the reasons behind it, not just a label."],
];

export default function Home() {
  return (
    <Layout
      footerNote="Designed for careful readers."
      action={
        <Link className="button button-dark button-small" to="/detect">
          Check a story <span aria-hidden="true">→</span>
        </Link>
      }
    >
      <section className="hero shell">
        <div className="hero-copy reveal">
          <p className="eyebrow">A second look for the stories you share</p>
          <h1>Read past the headline.</h1>
          <p className="hero-lede">
            Verity helps you pause, inspect, and understand whether a news story deserves your trust.
          </p>
          <div className="hero-actions">
            <Link className="button button-accent" to="/detect">
              Check a story <span aria-hidden="true">→</span>
            </Link>
            <a className="text-link" href="#how-it-works">
              See how it works
            </a>
          </div>
        </div>
        <div className="hero-art reveal" aria-label="A visual showing a news claim being checked">
          <div className="paper-card paper-back">
            <span>source</span>
            <strong>Context matters.</strong>
          </div>
          <div className="paper-card paper-front">
            <div className="paper-top">
              <span className="source-dot"></span>
              <span>VERITY REVIEW</span>
              <span>2026</span>
            </div>
            <p className="claim">“A claim should survive more than one quick read.”</p>
            <div className="signal-row">
              <span className="signal-line"></span>
              <span>evidence trail</span>
            </div>
            <div className="paper-status">
              <span className="status-dot"></span>Ready to inspect
            </div>
          </div>
          <div className="orbit-note">
            slow down
            <br />
            look closer
          </div>
        </div>
      </section>

      <section className="statement shell" id="about">
        <p className="section-kicker">The problem is not a lack of information.</p>
        <h2>It is knowing what to do with it.</h2>
        <p className="statement-copy">
          False stories often look polished, urgent, and familiar. Verity gives you a simple place to test the language, the source, and the signals behind a claim.
        </p>
      </section>

      <section className="process shell" id="how-it-works">
        <div className="process-intro">
          <p className="section-kicker">A clearer path</p>
          <h2>Three questions before you share.</h2>
        </div>
        <ol className="process-list">
          {steps.map(([number, title, copy]) => (
            <li key={number}>
              <span className="process-number">{number}</span>
              <div>
                <h3>{title}</h3>
                <p>{copy}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="cta-band shell">
        <div>
          <p className="section-kicker">Make room for a second thought</p>
          <h2>Bring a story. Leave with context.</h2>
        </div>
        <Link className="button button-dark" to="/detect">
          Start checking <span aria-hidden="true">→</span>
        </Link>
      </section>
    </Layout>
  );
}
