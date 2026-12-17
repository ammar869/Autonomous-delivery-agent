# Part D — LLM Dispatcher

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c`. 20 requests; tools: `plan_route`, `simulate`, `twist_info` (twist-specific).

## D3. LLM vs direct planner

- LLM success (with validation): 70.0%
- LLM success (no validation): 65.0%
- Direct planner success: 55.0%
- Tool calls: 1 per request (validate + execute) vs 1 direct.

## D4. Validation layer

Validation raises success from 65.0% to 70.0% by rejecting/correcting invalid arguments before execution.

## D3. Error taxonomy (with validation)

- wrong tool: 1
- ignored constraint: 4
- invented arguments: 1

## D5. Traces
See `report/partD_traces.md` for Thought/Action/Observation traces mapped to Sense–Reason–Act.
