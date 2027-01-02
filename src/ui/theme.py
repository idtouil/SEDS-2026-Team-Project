"""Shared theme, CSS and reusable HTML fragments for the dashboard."""
from __future__ import annotations

import html

import gradio as gr

CSS = """
.gradio-container { max-width: 1440px !important; margin: 0 auto !important; }
.hero {
  background: linear-gradient(120deg, #0B1F3A 0%, #103A6B 55%, #0057B8 100%);
  color: #ffffff; border-radius: 16px; padding: 22px 28px; margin-bottom: 12px;
}
.hero-kicker { letter-spacing: .16em; text-transform: uppercase; font-size: 12px; color: #FFB81C; font-weight: 700; }
.hero h1 { margin: 6px 0 4px; font-size: 28px; font-weight: 800; }
.hero p { margin: 0; opacity: .88; font-size: 14px; max-width: 900px; line-height: 1.5; }
.kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 8px 0 12px; }
.kpi-card {
  background: #ffffff; border: 1px solid #E5E7EB; border-left: 5px solid #0057B8;
  border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(11,31,58,.06);
}
.kpi-label { font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #6B7280; font-weight: 700; }
.kpi-value { font-size: 30px; font-weight: 800; color: #0B1F3A; line-height: 1.15; margin: 2px 0; }
.kpi-sub { font-size: 11.5px; color: #6B7280; line-height: 1.35; }
.kpi-blue { border-left-color: #0057B8; }
.kpi-green { border-left-color: #00A651; }
.kpi-purple { border-left-color: #7B4FA0; }
.kpi-gold { border-left-color: #FFB81C; }
.kpi-red { border-left-color: #EE334E; }
.note-box {
  font-size: 12.5px; color: #4B5563; background: #F8FAFC; border: 1px solid #E5E7EB;
  border-radius: 10px; padding: 10px 12px; line-height: 1.55;
}
.note-box b, .note-box strong { color: #1F2937; }
.note-box.note-subtle {
  background: transparent; border: none; padding: 4px 0; font-size: 12px; color: #6B7280;
}
.footnote b { color: #374151; }
.profile-card {
  display: flex; gap: 22px; background: #ffffff; border: 1px solid #E5E7EB;
  border-radius: 16px; padding: 20px 22px; box-shadow: 0 2px 6px rgba(11,31,58,.06);
}
.pf-left { display: flex; flex-direction: column; align-items: center; gap: 8px; min-width: 130px; }
.pf-avatar {
  width: 96px; height: 96px; border-radius: 50%;
  background: linear-gradient(135deg, #0057B8, #0B1F3A); color: #ffffff;
  display: flex; align-items: center; justify-content: center;
  font-size: 32px; font-weight: 800; letter-spacing: .04em;
}
.pf-photo-note { font-size: 11px; color: #6B7280; text-align: center; max-width: 132px; line-height: 1.35; }
.pf-right { flex: 1; min-width: 0; }
.pf-name { font-size: 24px; font-weight: 800; color: #0B1F3A; line-height: 1.2; }
.pf-meta { color: #4B5563; font-size: 14px; margin: 6px 0 14px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.noc-badge { background: #0B1F3A; color: #ffffff; font-weight: 700; padding: 2px 8px; border-radius: 6px; font-size: 12px; letter-spacing: .05em; }
.pf-dot { color: #CBD5E1; }
.pf-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px 20px; }
.pf-label { font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: #6B7280; font-weight: 700; margin-bottom: 2px; }
.pf-value { font-size: 14px; color: #111827; line-height: 1.45; }
.pf-missing { color: #9CA3AF; font-style: italic; }
.pf-section { margin-top: 12px; }
.pf-medals { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
.medal-chip { border: 1px solid #CBD5E1; border-left-width: 4px; border-radius: 8px; padding: 3px 8px; font-size: 12px; background: #F9FAFB; color: #1F2937; }
.profile-empty { color: #6B7280; font-size: 14px; padding: 18px; border: 1px dashed #CBD5E1; border-radius: 12px; background: #F9FAFB; }
.footnote { font-size: 12px; color: #6B7280; line-height: 1.55; margin-top: 4px; }

/* Section headers and filter shell */
.section-head { margin: 14px 0 6px; }
.section-head h2 { margin: 0; font-size: 17px; font-weight: 800; color: #0B1F3A; }
.section-head p { margin: 2px 0 0; font-size: 12.5px; color: #6B7280; }
.filter-shell {
  background: #F8FAFC; border: 1px solid #E5E7EB; border-radius: 14px;
  padding: 12px 14px; margin-bottom: 6px;
}
.filter-header { display: flex; align-items: center; }
.filter-title { font-size: 12px; font-weight: 800; color: #0B1F3A; text-transform: uppercase; letter-spacing: .08em; }
.filter-hint { font-size: 12.5px; color: #6B7280; }
.filter-bar { align-items: flex-end; }

/* Responsive layout: keep tabs visible and charts inside the screen */
.tab-wrapper .tab-container button { font-size: 13px; padding: 0 10px; }
.gradio-container .block, .gradio-container .form { min-width: 0; }
.js-plotly-plot, .plot-container, .svg-container { max-width: 100% !important; }
@media (max-width: 640px) {
  .hero { padding: 16px 18px; }
  .hero h1 { font-size: 22px; }
  .kpi-row { grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); }
  .profile-card { flex-direction: column; }
  .tab-wrapper .tab-container button { font-size: 12px; padding: 0 7px; }
}

/* ML / AI tab */
.panel-card { background: #ffffff; border: 1px solid #E5E7EB; border-radius: 16px; padding: 14px; }
.section-title { font-size: 14px; font-weight: 800; color: #0B1F3A; }
.pred-card {
  background: #ffffff; border: 1px solid #E5E7EB; border-radius: 16px;
  padding: 18px 20px; box-shadow: 0 2px 6px rgba(11,31,58,.06);
}
.pred-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
.pred-prob { font-size: 34px; font-weight: 800; color: #0B1F3A; line-height: 1.1; }
.pred-badge {
  font-size: 12.5px; font-weight: 800; padding: 5px 10px; border-radius: 999px; white-space: nowrap;
}
.pred-badge-pos { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
.pred-badge-neg { background: #DBEAFE; color: #1E3A8A; border: 1px solid #93C5FD; }
.pred-bar-wrap { margin: 12px 0 6px; }
.pred-bar-track { position: relative; height: 14px; background: #E5E7EB; border-radius: 999px; }
.pred-bar-fill { height: 100%; border-radius: 999px; }
.pred-bar-marker { position: absolute; top: -4px; width: 2px; height: 22px; background: #0B1F3A; }
.pred-bar-labels { display: flex; justify-content: space-between; font-size: 11.5px; color: #6B7280; margin-top: 6px; gap: 8px; }
.pred-meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px 16px; margin-top: 10px; }
"""

HEADER_HTML = """
<div class="hero">
  <div class="hero-kicker">Paris 2024 · Olympic Summer Games</div>
  <h1>Olympic Analytics Dashboard</h1>
  <p>Explore athletes, medals, countries and the competition schedule, and try the medal predictor.</p>
</div>
"""

FOOTER_HTML = """
<div class="footnote">
  <b>Data:</b> Paris 2024 Olympic Summer Games dataset (Kaggle, piterfm) · CC-BY-NC-SA-4.0.
  Venue locations: OpenStreetMap contributors.
</div>
"""


def section_header_html(title: str, subtitle: str = "") -> str:
    """Return a compact section title with an optional short caption."""
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    return f'<div class="section-head"><h2>{html.escape(title)}</h2>{sub}</div>'


RESIZE_JS = """
() => {
  const resizePlots = () => {
    if (!window.Plotly) return;
    document.querySelectorAll('.js-plotly-plot').forEach((el) => {
      if (el.clientWidth > 0) {
        try { window.Plotly.Plots.resize(el); } catch (err) {}
      }
    });
  };
  const schedule = () => {
    requestAnimationFrame(() => {
      setTimeout(resizePlots, 60);
      setTimeout(resizePlots, 250);
    });
  };
  window.addEventListener('resize', schedule);
  document.addEventListener('click', (e) => {
    if (e.target && e.target.closest && e.target.closest('[role="tab"]')) schedule();
  }, true);
  [100, 400, 900].forEach((t) => setTimeout(resizePlots, t));
}
"""


def build_theme() -> gr.Theme:
    """Return the shared Gradio theme."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=["Inter", "Segoe UI", "Helvetica", "Arial", "sans-serif"],
    )
