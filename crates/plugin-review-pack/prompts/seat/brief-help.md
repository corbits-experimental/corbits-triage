The brief tool of this seat. Each command is one shell command.

  {triage} context                            list the gathered context files: tickets, decisions, history, review routing
  {triage} context NAME                       print one of them
  {triage} brief                              write the brief; the markdown comes on standard input
  {triage} question TEXT                      add one open question for a person other than the routed one
  {triage} route --to "..." --why "..."       route the change to a person: who, and the decision that they must make
  {triage} done                               finish

Write the brief:

  {triage} brief <<'BRIEF'
  Do not ship yet: ...

  ## Look here
  - ...
  BRIEF
