The final cut tool of this seat. Each command is one shell command.

  {triage} candidates               list the findings: number, decision so far, title
  {triage} candidate N              print one finding with what the verifier checked
  {triage} context [NAME]           list the gathered context files, or print one
  {triage} send N --why "..."       a maintainer wants to see finding N before the merge
  {triage} note N --why "..."       finding N is accurate, but a maintainer would merge without it
  {triage} done                     finish
