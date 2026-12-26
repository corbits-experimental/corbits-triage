Return strict JSON with this schema. `summary` is the brief; set `route_to_person` to `null` when the change goes to no person:
{"summary":"<the brief as markdown>","open_questions":["<optional concise reviewer question>"],"route_to_person":null|{"owner":"<team or role>","reason":"<why human approval is required>"}}
