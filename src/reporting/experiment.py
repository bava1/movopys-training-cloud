"""Self-contained, escaped HTML reports without network resources."""

import html
import json

from src.experiments.storage import atomic_json, atomic_text


def write_report(directory, report):
    escape = lambda value: html.escape(str(value))
    rows = []
    for version, result in report.get("versions", {}).items():
        for label in ("domain", "other", "science", "retention"):
            metrics = result["categories"].get(label)
            if metrics:
                cells = [version, label, metrics["count"], metrics["correct"], metrics["incorrect"],
                         metrics["unparseable"], f"{metrics['accuracy']:.1%}"]
            else:
                cells = [version, label, "Unavailable", "—", "—", "—", "—"]
            rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in cells) + "</tr>")
    losses = []
    for version, result in report.get("versions", {}).items():
        losses.append(f"<tr><td>{escape(version)}</td><td>{escape(result.get('training_loss', 'unavailable'))}</td>"
                      f"<td>{escape(result.get('fixed_validation_loss', {}).get('loss'))}</td>"
                      f"<td>{escape(result.get('resources', {}))}</td></tr>")
    comparisons = []
    for version, result in report.get("comparisons", {}).items():
        comparisons.append(f"<li>{escape(version)} versus V0: {len(result['improved'])} improved, "
                           f"{len(result['regressed'])} regressed, {result['paired_questions']} paired questions.</li>")
    qualitative = []
    for version, result in report.get("versions", {}).items():
        for row in result.get("predictions", []):
            if not row["objective"]:
                qualitative.append(f"<details><summary>{escape(version)}: {escape(row['question'])}</summary>"
                                   f"<p>Reference: {escape(row['reference'])}</p><pre>{escape(row['response'])}</pre>"
                                   "<p>Unscored; independent human review required.</p></details>")
    content = ("<!doctype html><html lang='en'><meta charset='utf-8'><title>Movopys Training Cloud experiment report</title>"
               "<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:1rem}"
               "table{border-collapse:collapse;width:100%;margin:1rem 0}td,th{border:1px solid #ccc;padding:.4rem}"
               "pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}</style>"
               f"<h1>{escape(report['experiment'])}</h1><p>Status: {escape(report['status'])}</p>"
               "<p>Research experiment. Structural quality and loss do not establish task quality. "
               "Missing categories are unavailable, never passed. Retention changes indicate possible forgetting; "
               "they cannot establish or rule out catastrophic forgetting on absent capabilities.</p>"
               "<h2>Repeated monitoring (fixed validation questions)</h2><table><tr><th>Version</th><th>Category</th>"
               "<th>Count</th><th>Correct</th><th>Incorrect</th><th>Unparseable</th><th>Accuracy</th></tr>"
               + "".join(rows) + "</table><ul>" + "".join(comparisons) + "</ul>"
               "<h2>Loss and GPU usage</h2><table><tr><th>Version</th><th>Training loss</th>"
               "<th>Fixed validation loss</th><th>GPU usage</th></tr>" + "".join(losses) + "</table>"
               "<h2>Independent final evaluation</h2><pre>" + escape(json.dumps(report.get("final", "Not run"), indent=2))
               + "</pre><h2>Qualitative comparisons</h2>" + "".join(qualitative)
               + "<h2>Diagnostics and provenance</h2><pre>" + escape(json.dumps({k: v for k, v in report.items()
                   if k not in {"versions", "comparisons", "final"}}, indent=2)) + "</pre>"
               "<p><a href='report.json'>Machine-readable report</a> · <a href='../config.json'>Configuration</a> · "
               "<a href='../status.txt'>Status</a></p></html>")
    atomic_json(directory / "report.json", report)
    atomic_text(directory / "report.html", content)
    return [directory / "report.json", directory / "report.html"]
