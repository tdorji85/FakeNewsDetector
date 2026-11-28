import { NavLink } from "react-router-dom";

export function Brand() {
  return (
    <NavLink className="brand" to="/" aria-label="FakeNewsDetector home">
      <span className="brand-mark">F</span>
      <span>FakeNewsDetector</span>
    </NavLink>
  );
}

export default function Layout({ children, footerNote, action }) {
  return (
    <>
      <header className="site-header shell">
        <Brand />
        <nav className="nav-links" aria-label="Main navigation">
          <NavLink to="/" end>
            Home
          </NavLink>
          <a href="/#how-it-works">How it works</a>
          <a href="/#about">About</a>
          <NavLink to="/detect">Check a story</NavLink>
        </nav>
        {action}
      </header>
      <main>{children}</main>
      <footer className="site-footer shell">
        <Brand />
        <p>{footerNote}</p>
        <p>© 2026 FakeNewsDetector</p>
      </footer>
    </>
  );
}
