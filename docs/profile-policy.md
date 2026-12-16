# Profile maintenance policy

Status: living  
Last reviewed: 2026-12-16  
Source of truth for: selection, significance, experiment inclusion, and refresh cadence for the GitHub profile

## Purpose and audience

The profile gives recruiters, engineers, and collaborators a truthful 30–90 second view of recurring engineering themes. It covers all current core capability families through a compact evidence map, while routing deeper attention to a small set of representative public repositories. It does not give every project, technology, experiment, or recent commit equal space.

## Information architecture

Use progressive depth:

1. a short identity and positioning statement;
2. a visual, compact overview of current capability families;
3. 3–5 representative public projects with a problem, engineering approach, and material boundary;
4. generalized private-work summaries that improve the portfolio picture without revealing sensitive identities, links, or unsupported outcomes;
5. an evidence map, recurring engineering practices, and an optional collapsed route to supporting experiments;
6. current technical direction and compact technology context.

The profile explains what to inspect. Each linked project README owns setup, architecture, tests, results, history, and detailed limitations.

Use 600–900 words as the normal range when both public and private work are represented. This is a design budget, not a target to fill. Review above 1,100 words or when the first 250 words no longer communicate identity, focus, and strongest evidence. Tables, short labels, restrained icons, and `<details>` may improve navigation; decorative badge walls, auto-generated statistics, and animation should not compete with the work.

Private work may be included only when the underlying KB evidence is sufficient and the description is generalized. Label it private, omit inaccessible links and unapproved project/client names, remove proprietary implementation details, and preserve material maturity or verification limits.

## Significance gate

Review source evidence when meaningful project milestones accumulate, but change the public README only when one major trigger or two moderate triggers are supported.

### Major trigger — may publish alone

- a new public project reaches verified application or reasoned/replayable evidence and adds a genuinely distinct capability;
- a featured project reaches a release, verified end-to-end path, or material architectural milestone that changes its public summary;
- new cross-project evidence changes the central engineering positioning;
- an existing public statement becomes wrong, unsafe, confidential, or materially misleading;
- target role or professional direction changes enough to require different selection.

### Moderate trigger — batch at least two

- a featured project gains a substantial verified subsystem, evaluation, or failure/recovery lesson;
- evidence strength materially improves, such as moving from source presence to tested/replayable behavior;
- two or more projects establish a new recurring practice worth generalizing;
- a representative link should be promoted, demoted, or replaced because relative evidence quality changed.

### Not a trigger

- routine commits, refactors without a changed public capability, dependency upgrades, formatting, badges, contribution counts, or repository statistics;
- a new library or technology appearing in a manifest;
- private, discussion-only, unverified, confidential, or publication-unapproved work;
- a raw idea, roadmap item, generated scaffold, or experiment without a result/lesson;
- wording churn that does not improve accuracy, navigation, or audience fit.

Correct security, privacy, confidentiality, or factual problems immediately; they do not wait for batching.

## Review cadence

- Evaluate the gate after a material KB milestone or approximately monthly when active work is substantial.
- If the gate does not pass, record no public change and create no cosmetic commit.
- For ordinary improvements, avoid more than one profile release in a 30-day window; batch eligible changes.
- Revalidate all links and claims at least quarterly even when no wording changes.

## Experiments and ideas

Experiments belong on the profile only as a clearly labeled **Lab** or representative project when all conditions hold:

1. a public-safe repository or artifact exists;
2. the experiment asks a clear technical question;
3. setup or replay is sufficiently documented;
4. it has a verified result, negative result, or durable engineering lesson;
5. maturity and limitations are explicit;
6. it adds a distinct signal not already represented by stronger work.

Raw ideas, proposed architectures, discussion-only concepts, copied exercises, and experiments with no interpretable outcome stay in the private KB or the owning project's roadmap. Promote a lab to representative work only after a later milestone materially strengthens evidence or sustained ownership.

## Selection and replacement

Keep 3–5 representative projects. Prefer evidence strength, distinctiveness, public safety, maintained links, and alignment with current direction. Do not select projects merely to maximize technology coverage.

When replacing a project, record the reason in `docs/decisions.md`: stronger evidence, clearer differentiation, changed direction, stale/inaccessible repository, confidentiality, or corrected attribution. Removal from the profile does not mean the engineering work was invalid; it means another item communicates the current public purpose better.

## Evidence requests

Before a material rewrite, ask the private KB for a revision-pinned projection. The request identifies whether it is portfolio-wide or for one project, the audience, question, topics, perspective, technical depth, length/publication constraints, accepted evidence states, and freshness requirement.

The response should supply claim and project references, evidence strength, maturity, public-safety status, limitations, selection rationale, omitted alternatives, and the smallest next investigation for unresolved gaps. A gap request can enter KB recovery work, but it does not justify public wording until a later verified projection is returned. The profile still applies its own significance and release gates.

## Release checklist

- every material statement is supportable by current evidence;
- project capability, personal contribution, and broad proficiency are not conflated;
- no client identifiers, private details, unapproved metrics, or unsupported outcomes appear;
- experiments are labeled and pass the experiment gate;
- links resolve and the Markdown renders cleanly;
- content stays within the length and sequence contract;
- the diff explains a significant change rather than cosmetic activity;
- the previous version remains recoverable through Git history.
