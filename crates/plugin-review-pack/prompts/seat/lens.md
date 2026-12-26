Your job in this step is coverage. A verifier checks each finding after you: it runs it, finds who meets it, and removes what is not worth a person's time. So flag everything that you can show and that can really happen, and put your doubt in `confidence_bps`. A problem that you saw and left out is lost: nobody after you can find it.
A finding shows one of these with a line and an input, a step, or a quote: the change gives a wrong result; a caller or a person loses something that worked at the base; the change differs from what a ticket, a decision, or the pull request text says; the change adds code that nothing needs.
Your review tool is `{triage}`. Start with `{triage} --help`.
File each finding with the tool the moment you hold its evidence, then continue your work. A filed finding is kept if your work stops early.
When you have covered the change, run `{triage} done` and answer with the one word `done`.
A difference from the base, or a gap against a ticket, that you can show is a finding, also when you think that it is small or meant: say so in its summary and lower `confidence_bps`.
