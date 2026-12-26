The verifier tool of this seat. Each command is one shell command.

  {triage} candidates     list the candidates, each with its verdict or `open`
  {triage} candidate N    print candidate N: the claim of the lens, its evidence, and the code around it
  {triage} context        list the gathered context files: tickets, decisions, history, code graph
  {triage} context NAME   print one of them

  {triage} pass N --severity critical|high|medium|low|info --why "what you checked, and what a person loses"
  {triage} filter N --reason "why no person needs to see it"
  {triage} elevate N --to "who must decide" --why "the decision they must make"

  {triage} done           finish; it names each candidate that has no verdict yet

A later verdict for the same candidate replaces the earlier one.
