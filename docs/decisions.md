# Profile decisions

## PROFILE-D001 — Event-driven, batched updates

- Date: 2026-12-16
- Status: accepted
- Decision: review after material KB milestones and periodically, but publish only when one major or two moderate significance triggers pass. Correct factual, privacy, confidentiality, or security problems immediately.
- Why: the profile should reflect durable capability changes, not produce redundant commits from ordinary project activity.
- Reconsideration trigger: evidence that the threshold leaves the public profile materially stale.

## PROFILE-D002 — General themes with representative projects

- Date: 2026-12-16
- Status: accepted
- Decision: organize the README around recurring engineering themes and 3–5 representative public projects instead of appending every project or maintaining an exhaustive technology inventory.
- Why: readers need a fast, coherent explanation; breadth remains discoverable through repositories while the profile emphasizes differentiated, evidenced work.
- Reconsideration trigger: a different audience or role requires a purpose-built profile variant.
- Superseded in part by: PROFILE-D005. The 3–5 project depth limit remains; breadth now uses a compact capability map.

## PROFILE-D003 — Evidence-gated experiments; ideas excluded

- Date: 2026-12-16
- Status: accepted
- Decision: experiments may appear only when public, replayable, outcome-bearing, bounded, and distinct. Raw ideas and discussion-only concepts remain in the private KB or project roadmap.
- Why: experiments can show research and learning, but idea lists easily imply implementation or competence that evidence does not support.
- Reconsideration trigger: a dedicated public lab index with its own evidence and maturity contract is established.

## PROFILE-D004 — Candidate automation, human-reviewed publication

- Date: 2026-12-16
- Status: accepted
- Decision: agents or scheduled checks may evaluate the significance gate and prepare a candidate. Public publication remains an explicit reviewed action.
- Why: evidence retrieval can be automated; public attribution, confidentiality, and positioning still require accountable review.
- Reconsideration trigger: an approved-public dataset and automated policy checks demonstrate safe end-to-end release behavior.

## PROFILE-D005 — Capability breadth with progressive project depth

- Date: 2026-12-16
- Status: accepted
- Decision: cover all current core capability families in a compact evidence map, give narrative depth to 3–5 representative projects, and route narrower outcome-bearing experiments through a clearly labeled labs section.
- Why: GitHub recommends showcasing skills and 3–5 best projects, while reviewer discussions consistently favor a few understandable, well-documented projects over exhaustive repository or badge inventories. The capability map preserves breadth without treating every project as equally mature.
- Rejected alternative: list every repository or give all projects equal descriptions. This would weaken scanability, blur maturity differences, and duplicate information owned by project READMEs.
- Reconsideration trigger: a dedicated public portfolio index or a materially different target audience can own broader project-level navigation.
