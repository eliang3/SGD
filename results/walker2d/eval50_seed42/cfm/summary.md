# Walker2D Evaluation Summary

| Env | Method | Score | BS>=0 |
|---|---|---:|---|
| Walker2D | cfm | 0.948 +/- 0.172 | No |

| Env | Method | Score | Planned BS>=0 | Rollout BS>=0 | Min BS |
|---|---|---:|---:|---:|---:|
| Walker2D | cfm | 0.948 +/- 0.172 | 50/50 | 43/50 | -0.0155 |

Notes:
- Score is D4RL normalized score as returned by D4RL, on the 0-1 style scale.
- BS is the Walker2D upright safety margin: min(height - 0.8, 2.0 - height, angle + 1.0, 1.0 - angle).
- safety_enabled: False; one_shot_enabled: True.
- BS>=0 means every evaluated rollout stayed inside the upright region.
