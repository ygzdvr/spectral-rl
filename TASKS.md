# TASKS.md — Environment Primitive Taxonomy

Source: `PLAN.md` §4. Each env is labeled with one or more primitive structures
that the task activates. A primitive that a task activates is marked with ✓.

**Primitives** (hypotheses; experiments validate and may revise):
- **S** — spectral / periodic (gait, oscillation, rhythmic control)
- **R** — retrieval / short-horizon landmark lookup (goal-in-obs navigation)
- **Q** — sequential state integration (contact-rich manipulation, object state)

---

## Main niche map (18 envs)

| Task              | S | R | Q |
|-------------------|:-:|:-:|:-:|
| `ant`             | ✓ |   |   |
| `cheetah`         | ✓ |   |   |
| `humanoid`        | ✓ |   |   |
| `arm_reach`       |   | ✓ |   |
| `reacher`         |   | ✓ |   |
| `simple_u_maze`   |   | ✓ |   |
| `arm_grasp`       |   |   | ✓ |
| `pusher_easy`     |   |   | ✓ |
| `ant_u_maze`      | ✓ | ✓ |   |
| `ant_big_maze`    | ✓ | ✓ |   |
| `humanoid_u_maze` | ✓ | ✓ |   |
| `arm_push_easy`   |   | ✓ | ✓ |
| `arm_push_hard`   |   | ✓ | ✓ |
| `arm_binpick_easy`|   | ✓ | ✓ |
| `pusher_hard`     |   | ✓ | ✓ |
| `ant_push`        | ✓ | ✓ | ✓ |
| `ant_ball_big_maze`| ✓ | ✓ | ✓ |
| `arm_binpick_hard`| ✓ | ✓ | ✓ |

---

## Held-out compound envs (5)

These are not in the main sweep — they evaluate the composition law fit on
unseen envs. Labels below are the plan's tentative assignments by analogy
to the main envs (e.g. `ant_hardest_maze` is labeled like `ant_big_maze`).

| Task                    | S | R | Q | Note                        |
|-------------------------|:-:|:-:|:-:|-----------------------------|
| `ant_hardest_maze`      | ✓ | ✓ |   | harder ant maze             |
| `humanoid_big_maze`     | ✓ | ✓ |   | humanoid in maze            |
| `humanoid_hardest_maze` | ✓ | ✓ |   | hardest humanoid maze       |
| `ant_ball`              | ✓ |   | ✓ | locomotion + ball contact   |
| `pusher2`               |   | ✓ | ✓ | two-object pusher variant   |

---

## Counts by category

| Category       | Count | Envs                                                              |
|----------------|:-----:|-------------------------------------------------------------------|
| Pure S         | 3     | ant, cheetah, humanoid                                            |
| Pure R         | 3     | arm_reach, reacher, simple_u_maze                                 |
| Pure Q         | 2     | arm_grasp, pusher_easy                                            |
| S + R          | 3     | ant_u_maze, ant_big_maze, humanoid_u_maze                         |
| R + Q          | 4     | arm_push_easy, arm_push_hard, arm_binpick_easy, pusher_hard       |
| S + R + Q      | 3     | ant_push, ant_ball_big_maze, arm_binpick_hard                     |
| **Main total** | **18**|                                                                   |
| Held-out       | 5     | ant_hardest_maze, humanoid_big_maze, humanoid_hardest_maze, ant_ball, pusher2 |
| **Grand total**| **23**|                                                                   |
