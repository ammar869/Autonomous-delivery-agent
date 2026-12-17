# Part A — World Model and Agent Formalisation

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c` — grid 35×35, terrain road=1/grass=4/mud=7/ford=9, obstacle density 0.299,
start (5,6), stops (22,13),(18,22),(32,2),(29,13), adversary **interceptor**, slip 0.25,
adversary depth 5, assigned twists **wind_drift** + **teleport_tunnels**.
Third twist: *limited carrying capacity* (Option A) — **PENDING INSTRUCTOR APPROVAL**.

## A1–A2. Cost map (vectorised) and speed-up

The grid is loaded into a NumPy array (0=road,1=grass,2=mud,3=ford,-1=blocked). The cost map
is built with a single lookup-table fancy-index (`build_cost_map_vectorised`) and benchmarked
against a pure-Python nested loop (`build_cost_map_loop`). Both produce identical maps; the
vectorised build is ~22× faster on this instance (see `artifacts/partA_benchmark.txt`).

## A3. PEAS description (including both twists)

- **Performance measure:** total delivery cost (sum of terrain costs of traversed cells) with a
  large penalty for undelivered stops / missed deadlines; success = all 4 stops delivered; tie-break
  on fewer re-plans (slip) and lower peak memory. Under the proposed third twist, add a penalty for
  extra depot trips.
- **Environment:** the 35×35 grid city with terrain costs, blocked cells, the four delivery stops,
  the **interceptor** rival, and the two twists — **wind_drift** (movement is pushed off the intended
  cell) and **teleport_tunnels** (some cells warp the agent to a paired cell).
- **Actuators:** move (down/up/left/right), wait, and (Part C) rival moves; the LLM dispatcher's
  tool calls (`plan_route`, `simulate`, twist tool) act through these.
- **Sensors:** the agent perceives its own cell and, in Part B, the full map; under fog it would be
  limited (not active here). It observes slip outcomes and rival interference after each step.

## A4. Environment classification (justified against the twists)

| Axis | Classification | Justification (twist-aware) |
|------|----------------|-----------------------------|
| Observable | **Partially observable** | Slip (0.25) makes the *outcome* of an action uncertain; wind_drift perturbs the resulting cell. The agent knows the map but not the realized next state in advance. |
| Deterministic | **Stochastic** | Slip probability and wind_drift make transitions non-deterministic; teleport_tunnels are deterministic but still change the effective graph. |
| Episodic | **Sequential (non-episodic)** | Delivering all stops is a long horizon; each move changes future options (fuel/budget/time under twists). |
| Static | **Static** (per episode) | Terrain and stops do not change mid-episode; the rival acts, but the *world* is static aside from the agent. |
| Discrete | **Discrete** | Grid cells, discrete actions, integer costs. |
| Single/Multi-agent | **Multi-agent** | The interceptor rival actively interferes (Part C). |

## A5. Agent type and why a simple reflex agent fails

A **goal-based / utility-based** agent fits: it must plan a route that delivers all stops at minimum
cost (goal-based) and, under uncertainty and competition, choose actions that maximize expected
utility (utility-based) — balancing delivery, slip re-planning, and rival interference.

A **simple reflex agent** fails because it maps percepts directly to actions with no model of the
future: it cannot account for slip (it would not re-plan), cannot plan a multi-stop route, and cannot
reason about the rival's future moves or the twists' effect on the transition model. It has no notion
of the goal "all parcels delivered at low cost", so it cannot choose among long-horizon plans.