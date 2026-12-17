# Part C — The Rival Agent (Minimax, Alpha-Beta, Uncertainty)

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c`, adversary **interceptor**, rival search depth 5.

## C1–C2. Reduced game, Minimax and Alpha-Beta

The interaction is modelled on a local window (pursuit-evasion): the agent (maximiser) reaches a target cell; the interceptor rival (minimiser) tries to catch it. Minimax and Alpha-Beta are implemented from scratch with an own move ordering (children sorted best-first by static eval). Node counts by depth and pruning savings are in `artifacts/partC.txt` (Alpha-Beta ≡ Minimax value; savings grow with depth).

## C3. Slip and replanning

Over 5 seeds: mean slips 30.00, mean replans 30.00. Planned cost 239.0 vs actual 398.8 → extra cost 159.8 (66.9%). All runs delivered every stop: True.

**What the deterministic assumption gets wrong:** Minimax/Alpha-Beta plan as if moves always land; with slip 0.25 the realized cell differs, so the planned line is invalidated and must be recomputed. The deterministic value therefore underestimates true cost by the extra-cost margin above and overstates the reliability of a single line.

## C4. Evaluation weight tuning

Grid search over the four feature weights; best win rate 0.833 at `{'progress': 0.5, 'safety': 0.0, 'race': 0.0, 'mobility': 0.0}`.

## C5. 30 games vs interceptor

- Wins 26/30 (86.7%, 95% CI [70.3, 94.7])
- Draws 4/30 (13.3%, 95% CI [5.3, 29.7])
- Losses 0/30 (0.0%, 95% CI [0.0, 11.4])
