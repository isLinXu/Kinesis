# Continuous embodied control

Kinesis exposes one simulation-safe contract for the supported embodiments. The
model can inspect action spaces, send low-level joint targets, and verify a task
from observations without selecting a pre-trained named skill.

## HTTP API

```text
GET  /v1/embodied/spaces
GET  /v1/embodied/observation
GET  /v1/embodied/tools
POST /v1/embodied/step
POST /v1/embodied/tools/call
POST /v1/embodied/dynamics
```

An action uses `control_mode` and a vector field. For example, the Microduck
simulation accepts `joint_position`, `joint_velocity`, and `torque` with a
17-element vector. Every vector passes through joint-limit projection before it
reaches the simulator. Hardware drivers remain opt-in and raw low-level control
is rejected when the driver does not advertise that protocol.

## Adaptive duration

Use the `execute_until_verified` tool when the model must decide whether an
action is complete. The model supplies an initial `duration_sec`, an upper bound
`max_duration_sec`, an extension chunk, and a state predicate. Kinesis checks the
predicate after every chunk and returns the intermediate trace. The tool either
finishes when the predicate passes, stops on a safety failure, or returns
`needs_replan` after the upper bound is reached.

The returned trace includes every verification observation. This lets a planner
distinguish a partial movement from a completed movement and choose a new action
when extension alone cannot satisfy the predicate.

## Optional MuJoCo backend

Install the optional dependency with

```powershell
python -m pip install -r requirements-dynamics.txt
```

Then load an XML model with `/v1/embodied/dynamics`. MuJoCo is loaded lazily, so
the default installation continues to work without the optional dependency.
