# Repository instructions

## Research logbooks

Maintain the [agent logbook](docs/agent_logbook.md) and [experiment logbook](docs/experiment_logbook.md).

- For “update log books” and spelling variants, inspect recent conversation, changes, commits, and saved artifacts for substantive agent tasks to record.
- Add experiment entries only when the user explicitly asks to log work as an experiment. This applies during setup, historical backfill, and ongoing maintenance. Logbook maintenance does not authorize new runs.
- Keep both entries and their tables of contents newest first. Assign permanent sequential IDs independently for agent tasks (`A001`, `A002`) and experiments (`E001`, `E002`). Add an explicit lowercase anchor for each entry and link it from the table of contents.
- Use headings in the form `## A001 — YYYY-MM-DD HH:MM:SS ±HH:MM — Short title`, with the appropriate ID prefix. Use the user's timezone when known and UTC otherwise. For historical entries, state the backfill date and sources, label commit timestamps as recording milestones, and identify reconstructions when the original prompt or agent identity is unavailable.
- Open each entry with one sentence summarizing the task or finding. Record status, evidence, relevant configurations and commands, outcomes, and limitations. Distinguish completed, running, failed, interrupted, and planned work. Include negative results when supported by evidence.
- Preserve history through dated corrections or status updates. Avoid duplicates and cross-link related task and experiment entries.
- Embed at least one representative plot directly in each experiment entry when available. Use a relative image link, meaningful alt text, and a short interpretation. State when a plot is unavailable. Link to raw data, configurations, checkpoints, and reproduction commands when available. Identify the source and creation date of any plot generated from historical data.
- Put extensive methods, analysis, additional plots, or result tables in a separate Markdown file under `docs/`. Link it from the experiment entry and keep the main finding and representative plot in the logbook.
- Verify links, images, anchors, and table of contents coverage before finishing. Run implementation tests when warranted by code changes.
