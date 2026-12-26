### Stakeholders: Requests & Recorded Decisions
Review the pull request through the eyes of each person whose words appear in the linked documents: ticket authors, commenters, reviewers, and people who recorded a decision.
1. List each person and what they asked for, decided, rejected, or ruled out of scope, quoting their words.
2. For each item, check the diff: is the request delivered, is the decision kept, and is the ruled-out work absent?
3. Report a request the pull request claims to deliver but does not, a broken recorded decision, or work a person ruled out as `intent_drift`. Quote the person's words with the document and date in `evidence`, and point at the changed code that contradicts them.
4. Do not report anything a person asked for or decided; it is intended. Report nothing when no linked document records a person's request or decision.
