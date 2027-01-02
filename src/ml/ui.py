"""Gradio UI builder for the Part B 'ML / AI' tab.

Only presentation lives here. Inference, explainability, and W&B monitoring
logic remain in ``src.ml.predict`` and ``src.ml.monitoring``.
"""
from __future__ import annotations

import html

import gradio as gr
import pandas as pd

from src.ml.monitoring import (
    get_monitoring_summary,
    log_inference_event,
    log_user_feedback,
)
from src.ml.predict import (
    explanation_figure,
    load_model_bundle,
    model_available,
    model_comparison_dataframe,
    predict_athlete,
)
from src.ui.theme import section_header_html
from src.utils.helpers import empty_figure


def _prediction_card_html(result: dict) -> str:
    """Prominent prediction hero card with visual probability bar & threshold marker."""
    prob_pct = max(0.0, min(100.0, result["probability"] * 100.0))
    thr_pct = max(0.0, min(100.0, result["threshold"] * 100.0))
    is_pos = result["predicted_label"] == 1

    # Colorblind-safe semantic pair using CSS classes so both Light and Dark modes match cleanly
    bar_color = "#0D9488" if is_pos else "#2563EB"
    badge_cls = "pred-badge pred-badge-pos" if is_pos else "pred-badge pred-badge-neg"

    return f"""
    <div class="pred-card">
      <div class="pred-top">
        <div>
          <div class="pf-label">Calibrated Medal Probability</div>
          <div class="pred-prob">{prob_pct:.1f}%</div>
        </div>
        <div class="{badge_cls}">
          {html.escape(result['decision'])}
        </div>
      </div>
      <div class="pred-bar-wrap">
        <div class="pred-bar-track" title="Probability {prob_pct:.1f}% vs decision threshold {thr_pct:.1f}%">
          <div class="pred-bar-fill" style="width:{prob_pct:.1f}%;background:{bar_color};"></div>
          <div class="pred-bar-marker" style="left:calc({thr_pct:.1f}% - 1px);" title="Decision threshold ({thr_pct:.1f}%)"></div>
        </div>
        <div class="pred-bar-labels">
          <span>0%</span>
          <span>Decision threshold: <b>{thr_pct:.1f}%</b></span>
          <span>100%</span>
        </div>
      </div>
      <div class="pred-meta-grid">
        <div>
          <div class="pf-label">Confidence</div>
          <div class="pf-value"><b>{html.escape(result['confidence_band'])}</b></div>
        </div>
        <div>
          <div class="pf-label">Inference Latency</div>
          <div class="pf-value"><b>{result['latency_ms']:.1f} ms</b></div>
        </div>
        <div>
          <div class="pf-label">Active Model</div>
          <div class="pf-value">{html.escape(result['model_name'])}</div>
        </div>
        <div>
          <div class="pf-label">Model Family</div>
          <div class="pf-value">{html.escape(result['model_family'])}</div>
        </div>
      </div>
    </div>
    """


def _monitoring_summary_html(summary: dict) -> str:
    drift_status = html.escape(str(summary.get("drift_status", "No reference")))
    drift_psi = float(summary.get("drift_psi", 0.0))
    drift_samples = int(summary.get("drift_samples", 0))
    return f"""
    <div class="note-box">
      <b>W&amp;B Status:</b> {html.escape(summary['wandb_status'])}<br/>
      <b>Logged predictions:</b> {summary['total_predictions']} &nbsp;·&nbsp;
      <b>Avg probability:</b> {summary['avg_probability']*100:.1f}% &nbsp;·&nbsp;
      <b>Avg latency:</b> {summary['avg_latency_ms']:.1f} ms &nbsp;·&nbsp;
      <b>Positive rate:</b> {summary['positive_rate']*100:.1f}% &nbsp;·&nbsp;
      <b>Feedback entries:</b> {summary['feedback_count']}<br/>
      <b>Prediction drift:</b> {drift_status} (PSI {drift_psi:.3f}, {drift_samples} live predictions)
    </div>
    """


def _model_info_html(metadata: dict) -> str:
    tm = metadata.get("test_metrics", {})
    cvm = metadata.get("cv_metrics", {})
    return (
        '<div class="kpi-row">'
        '<div class="kpi-card kpi-blue">'
        '<div class="kpi-label">Active Model</div>'
        f'<div class="kpi-value" style="font-size:18px;margin-top:8px;">{html.escape(str(metadata.get("model_name")))}</div>'
        f'<div class="kpi-sub">{html.escape(str(metadata.get("model_family")))} · {"calibrated" if metadata.get("calibrated") else "raw scores"} · W&amp;B: {html.escape(str(metadata.get("wandb_mode", "offline")))}</div>'
        "</div>"
        '<div class="kpi-card kpi-green">'
        '<div class="kpi-label">Test ROC-AUC</div>'
        f'<div class="kpi-value">{tm.get("roc_auc", 0):.3f}</div>'
        f'<div class="kpi-sub">5-fold CV: {cvm.get("roc_auc", 0):.3f}</div>'
        "</div>"
        '<div class="kpi-card kpi-gold">'
        '<div class="kpi-label">Test PR-AUC</div>'
        f'<div class="kpi-value">{tm.get("pr_auc", 0):.3f}</div>'
        f'<div class="kpi-sub">Positive rate: {metadata.get("positive_rate", 0)*100:.1f}%</div>'
        "</div>"
        '<div class="kpi-card kpi-purple">'
        '<div class="kpi-label">Test F1-Score</div>'
        f'<div class="kpi-value">{tm.get("f1", 0):.3f}</div>'
        f'<div class="kpi-sub">Trained on {metadata.get("train_rows", 0):,} athletes</div>'
        "</div>"
        "</div>"
    )


def build_ml_tab(data: dict[str, pd.DataFrame]) -> None:
    """Populate the 'ML / AI — Medal Predictor' tab inside an active ``gr.Tab``."""
    if not model_available():
        gr.HTML(
            '<div class="profile-empty">'
            "No trained model found yet. Train the model first (see README)."
            "</div>"
        )
        return

    bundle = load_model_bundle()
    metadata = bundle["metadata"]
    choices = metadata.get("choices", {})
    lookups = metadata.get("context_lookups", {})
    delegation_map = lookups.get("delegation_sizes", {})
    country_sport_map = lookups.get("country_sport_sizes", {})
    continent_map = lookups.get("continent_map", {})

    noc_df = data["nocs"].sort_values("country_long").drop_duplicates("country_code")
    noc_choices = [(f"{r.country_long} ({r.country_code})", r.country_code) for r in noc_df.itertuples(index=False)]
    sport_choices = choices.get("sports") or sorted(data["events"]["sport"].dropna().unique().tolist())
    gender_choices = choices.get("genders") or ["Female", "Male"]
    continent_choices = choices.get("continents") or ["Europe", "Americas", "Asia", "Africa", "Oceania", "Not applicable"]

    default_noc = "FRA" if any(c[1] == "FRA" for c in noc_choices) else noc_choices[0][1]
    default_sport = "Swimming" if "Swimming" in sport_choices else sport_choices[0]
    default_continent = continent_map.get(default_noc, "Europe")
    default_delegation = int(delegation_map.get(default_noc, 50))
    default_cs_size = int(country_sport_map.get(f"{default_noc}||{default_sport}", 5))

    gr.HTML(
        section_header_html(
            "Medal Probability Predictor (ML / AI)",
            "Estimate the chance to win a medal from pre-competition athlete details.",
        )
    )
    gr.HTML(_model_info_html(metadata))

    latest_pred_id = gr.State(value=None)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320, elem_classes="panel-card"):
            gr.HTML('<div class="section-title" style="margin-bottom:8px;">Athlete &amp; Delegation Inputs</div>')
            noc_input = gr.Dropdown(
                choices=noc_choices,
                value=default_noc,
                label="Country / NOC",
                info="Auto-fills continent & delegation context",
                filterable=True,
            )
            sport_input = gr.Dropdown(
                choices=sport_choices,
                value=default_sport,
                label="Primary sport",
                filterable=True,
            )
            gender_input = gr.Radio(choices=gender_choices, value=gender_choices[0], label="Gender")
            age_input = gr.Slider(minimum=12, maximum=68, step=0.5, value=25.0, label="Age at Games start (years)")
            with gr.Row():
                height_known_cb = gr.Checkbox(value=False, label="Height recorded")
                height_input = gr.Slider(minimum=135, maximum=225, step=1, value=180, label="Height (cm)")
            with gr.Row():
                n_disc_input = gr.Slider(minimum=1, maximum=4, step=1, value=1, label="Disciplines")
                n_events_input = gr.Slider(minimum=1, maximum=8, step=1, value=2, label="Events")
            with gr.Row():
                delegation_input = gr.Number(
                    value=default_delegation, precision=0, minimum=1, maximum=700, label="Delegation size"
                )
                cs_size_input = gr.Number(
                    value=default_cs_size, precision=0, minimum=1, maximum=150, label="Athletes in sport"
                )
            continent_input = gr.Dropdown(choices=continent_choices, value=default_continent, label="Continent")
            has_coach_cb = gr.Checkbox(value=True, label="Coach listed")
            predict_btn = gr.Button("Predict Medal Probability", variant="primary", size="lg")

        with gr.Column(scale=2, min_width=420):
            result_html = gr.HTML(
                '<div class="profile-empty">Set the athlete details on the left and click <b>Predict Medal Probability</b> to see the score and explanation.</div>'
            )
            explain_plot = gr.Plot(empty_figure("Run a prediction to see feature impacts.", height=360), show_label=False)

            with gr.Accordion("Live Monitoring & User Feedback (W&B)", open=True):
                monitoring_html = gr.HTML(_monitoring_summary_html(get_monitoring_summary()))
                with gr.Row(elem_classes="filter-bar"):
                    feedback_rating = gr.Radio(
                        choices=["Accurate / Helpful", "Needs Improvement", "Surprising"],
                        value="Accurate / Helpful",
                        label="Rate this prediction",
                        scale=2,
                        min_width=240,
                    )
                    feedback_comment = gr.Textbox(
                        placeholder="Optional comment for monitoring...",
                        label="Notes",
                        scale=2,
                        min_width=200,
                    )
                    feedback_btn = gr.Button("Send Feedback", variant="secondary", scale=1, min_width=140)
                feedback_status = gr.HTML("")

    with gr.Accordion("Model Comparison (5-Fold CV & Hold-Out Test)", open=False):
        gr.Dataframe(
            value=model_comparison_dataframe(metadata),
            label="Candidate models evaluated during training",
            interactive=False,
            wrap=True,
        )

    def autofill_context(noc_code: str, sport: str):
        cont = continent_map.get(str(noc_code), "Not applicable")
        del_size = int(delegation_map.get(str(noc_code), 1))
        cs_size = int(country_sport_map.get(f"{noc_code}||{sport}", 1))
        return cont, del_size, cs_size

    def run_prediction(
        age,
        gender,
        sport,
        continent,
        height_known,
        height_cm,
        n_disc,
        n_events,
        delegation_size,
        cs_size,
        has_coach,
    ):
        res = predict_athlete(
            age=float(age),
            gender=str(gender),
            discipline_primary=str(sport),
            continent=str(continent),
            height_cm=float(height_cm) if height_known else None,
            n_disciplines=int(n_disc),
            n_events=int(n_events),
            delegation_size=max(int(delegation_size or 1), 1),
            country_sport_size=max(int(cs_size or 1), 1),
            has_coach=bool(has_coach),
            bundle=bundle,
        )
        pred_id = log_inference_event(
            inputs=res["inputs"],
            probability=res["probability"],
            predicted_label=res["predicted_label"],
            decision=res["decision"],
            confidence_band=res["confidence_band"],
            latency_ms=res["latency_ms"],
            model_name=res["model_name"],
        )
        return (
            _prediction_card_html(res),
            explanation_figure(res["contributions"]),
            _monitoring_summary_html(get_monitoring_summary()),
            pred_id,
            "",
        )

    def submit_feedback(pred_id, rating, comment):
        log_user_feedback(prediction_id=pred_id, rating=rating, comment=comment or "")
        return (
            _monitoring_summary_html(get_monitoring_summary()),
            '<div class="note-box note-subtle">Thanks — feedback recorded in monitoring.</div>',
        )

    noc_input.change(autofill_context, [noc_input, sport_input], [continent_input, delegation_input, cs_size_input])
    sport_input.change(autofill_context, [noc_input, sport_input], [continent_input, delegation_input, cs_size_input])

    predict_btn.click(
        run_prediction,
        [
            age_input,
            gender_input,
            sport_input,
            continent_input,
            height_known_cb,
            height_input,
            n_disc_input,
            n_events_input,
            delegation_input,
            cs_size_input,
            has_coach_cb,
        ],
        [result_html, explain_plot, monitoring_html, latest_pred_id, feedback_status],
    )
    feedback_btn.click(
        submit_feedback,
        [latest_pred_id, feedback_rating, feedback_comment],
        [monitoring_html, feedback_status],
    )
