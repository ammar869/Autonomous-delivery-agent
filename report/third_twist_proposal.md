# Third Twist — Proposal for Instructor Approval

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c`. Assigned twists: `wind_drift`, `teleport_tunnels`.

## Submission paragraph (one paragraph)

> **Limited carrying capacity.** The delivery agent can carry at most **K = 2** parcels at a time, and the depot is the only place it can load or unload; whenever the agent is at the depot it may reload up to K parcels for the stops it has not yet served, and it may deliver a parcel only to the stop that matches it. This adds the set of currently carried parcels and an at-depot flag to the state (so the state becomes position, delivered set, carried set, at-depot), makes the depot a mandatory waypoint that must be revisited whenever more than K stops remain, and adds the cost of those extra depot trips to the total, turning the single-tour problem into a capacitated multi-trip routing problem.

## Formal effect (for our records — not part of the one-paragraph submission)

- **State space:** `DeliveryState` gains `cargo: frozenset[int]` (carried parcels) and an at-depot condition; goal requires all stops delivered subject to capacity K.
- **Cost function:** total path cost plus the cost of mandatory depot returns (no separate penalty needed; extra trips are real cost).
- **Transition model:** loading only at the depot; delivering only the matching stop; capacity constraint enforced on load.

## Uniqueness

This rule is specific to our group's instance and is not one of the eight assigned twists; we will confirm with the instructor that no other group has proposed the same rule before it is recorded on the sheet.

## Status

**APPROVED and integrated.** The twist is active (`third_twist="limited_carrying_capacity"`, K=2): state includes `cargo`, loading only at the depot, delivering only carried stops, extra depot-trip cost. Planning, replanning, and experiments all reflect it.