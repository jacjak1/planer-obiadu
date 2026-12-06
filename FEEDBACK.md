# Feedback — Designing AI Agents with LLMs and VLMs

Reviewed commit: `9f2978d`

- Meeting 4: the before/after failure is replayed from scripted mock replies with confirmation forced on. Reproduce it with the real model, add the control, rerun and compare.
- Meeting 3: add a live run where the first retrieval is not enough and the agent searches again; in your evaluation every question used one search or none.
- Meeting 3: the failure analysis is a single clause. Analyse one failed question properly: cause, evidence and fix.
- Meeting 4: the ambiguous case fails in its worst run by hitting the step limit. Apply your proposed fallback and rerun it.
- Add your full name and album number to the README.
