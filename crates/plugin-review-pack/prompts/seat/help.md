The review tool of this seat. Each command is one shell command.

  {triage} context          list the gathered context files: tickets, decisions, history, code graph
  {triage} context NAME     print one of them
  {triage} finding          file one finding; the JSON object comes on standard input
  {triage} ruled-out TEXT   record one thing that you checked and found sound, with what you saw
  {triage} note TEXT        record one remark that your lens puts in `notes`
  {triage} findings         list what this seat filed
  {triage} done             finish

File a finding:

  {triage} finding <<'FINDING'
  {"kind":"defect|intent_drift|product_risk|churn_bloat","rule":"<short-kebab-rule>","title":"<short title>","summary":"<what happens, and to whom>","severity":"info|low|medium|high|critical","confidence_bps":8500,"anchor":{"path":"<repo-relative-path>","start_line":1,"end_line":1},"evidence":"<code, diff lines, quoted ticket words, or the command and its output>","fixes":[{"description":"<what the fix changes>","replacement":"<code>"}]}
  FINDING

The tool answers `filed` with the count, or names the field to correct.
