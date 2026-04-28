"""Import JaxGCRL env classes without pulling their agent code.

JaxGCRL is a sibling directory (not pip-installed); we prepend it to
``sys.path`` so its env modules resolve, then dispatch to the right class
via lazy per-env imports.

Two compatibility shims:

1. ``jaxgcrl/__init__.py`` does ``from . import agents, envs, utils`` at
   package load, so even ``from jaxgcrl.envs.ant import Ant`` transitively
   triggers the import of ``jaxgcrl.agents`` (which pulls ``brax.v1``,
   broken on JAX >= 0.7) and ``jaxgcrl.utils`` (which pulls ``wandb_osh``
   and ``matplotlib``). We preempt both by pre-populating ``sys.modules``
   with empty stub modules so the package's ``from . import ...`` resolves
   to no-op modules rather than executing the real submodule code.

2. Env classes themselves depend only on Brax + MJX + MuJoCo — those import
   cleanly under JAX >= 0.5 (Brax >= 0.12).

See PLAN.md §5.5.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# sys.path bridge to the sibling JaxGCRL/ directory
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
# env_bridge.py -> .../src/stj/rl/env_bridge.py
# parents[3] -> .../spectral-transformer-jax/
_REPO_ROOT = _THIS_FILE.parents[3]
_JAXGCRL_PATH = _REPO_ROOT / "JaxGCRL"

if _JAXGCRL_PATH.exists():
    _jaxgcrl_str = str(_JAXGCRL_PATH)
    if _jaxgcrl_str not in sys.path:
        sys.path.insert(0, _jaxgcrl_str)

# Stub ``jaxgcrl.agents`` and ``jaxgcrl.utils`` BEFORE any import of the
# jaxgcrl package. The package's ``__init__.py`` does
# ``from . import agents, envs, utils`` — Python honors already-loaded
# sys.modules entries, so our stubs prevent the real submodules from running.
# Only ``jaxgcrl.envs`` is imported normally (that's the part we need).
_STUB_SUBPKGS = ("jaxgcrl.agents", "jaxgcrl.utils")
for _name in _STUB_SUBPKGS:
    if _name not in sys.modules:
        _stub = types.ModuleType(_name)
        _stub.__path__ = []  # mark as a package so ``from . import X`` works
        sys.modules[_name] = _stub

JAXGCRL_ASSET_DIR = _JAXGCRL_PATH / "jaxgcrl" / "envs" / "assets"
if JAXGCRL_ASSET_DIR.exists():
    os.environ.setdefault("JAXGCRL_ASSET_DIR", str(JAXGCRL_ASSET_DIR))


# ---------------------------------------------------------------------------
# Legal envs (matches jaxgcrl.utils.env.legal_envs)
# ---------------------------------------------------------------------------

LEGAL_ENVS: tuple[str, ...] = (
    # -- JaxGCRL goal-conditioned envs --
    "ant",
    "ant_random_start",
    "ant_ball",
    "ant_push",
    "humanoid",
    "reacher",
    "cheetah",
    "pusher_easy",
    "pusher_hard",
    "pusher_reacher",
    "pusher2",
    "arm_reach",
    "arm_grasp",
    "arm_push_easy",
    "arm_push_hard",
    "arm_binpick_easy",
    "arm_binpick_hard",
    "ant_ball_big_maze",
    "ant_u_maze",
    "ant_big_maze",
    "ant_hardest_maze",
    "humanoid_u_maze",
    "humanoid_big_maze",
    "humanoid_hardest_maze",
    "simple_u_maze",
    "simple_big_maze",
    "simple_hardest_maze",
    # -- Brax native envs (dense reward, published PPO baselines) --
    # Used as anchor benchmarks for reviewer trust + niche-map coverage.
    # Locomotion (S-category):
    "brax_ant",
    "brax_humanoid",
    "brax_halfcheetah",
    "brax_hopper",
    "brax_walker2d",
    "brax_humanoidstandup",
    # Short-horizon reach (R-category):
    "brax_reacher",
    # Manipulation (Q-category):
    "brax_pusher",
    "brax_grasp",
    "brax_fetch",
    # Balance / control (mixed):
    "brax_inverted_pendulum",
    "brax_inverted_double_pendulum",
)


# ---------------------------------------------------------------------------
# create_env: lazy dispatch to the right env class
# ---------------------------------------------------------------------------


import contextlib


@contextlib.contextmanager
def _chdir(path: Path):
    """Python < 3.11-safe chdir context manager."""
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def create_env(
    env_name: str,
    backend: Optional[str] = None,
    **env_kwargs: Any,
) -> Any:
    """Create a JaxGCRL env by name.

    Args:
        env_name: one of ``LEGAL_ENVS``.
        backend: optional Brax backend override. Passing ``None`` uses the
            env's default backend (which is what JaxGCRL's original script
            does).
        **env_kwargs: extra keyword arguments forwarded to the underlying
            env constructor (e.g. ``dense_reward=True``). The caller is
            responsible for passing only kwargs the target env supports.
    Returns:
        A Brax-compatible env with ``reset`` / ``step`` / ``observation_size``
        / ``action_size``. NOT vmapped — use ``wrap_for_training`` to wrap
        it for parallel rollouts.

    Implementation note: the ``arm_*`` manipulation envs hardcode the asset
    path as ``"envs/assets/panda_*.xml"`` (CWD-relative), so we change to
    ``JaxGCRL/jaxgcrl`` for the duration of construction. The non-arm envs
    use ``__file__``-relative paths and don't need this, but the chdir is
    cheap and covers any other envs with similar bugs.
    """
    if not _JAXGCRL_PATH.exists():
        raise ImportError(
            f"JaxGCRL not found at {_JAXGCRL_PATH}. Expected layout: a sibling "
            f"'JaxGCRL/' directory next to the 'spectral-transformer-jax' repo root."
        )
    if env_name not in LEGAL_ENVS:
        raise ValueError(
            f"Unknown env '{env_name}'. Legal envs: {LEGAL_ENVS}"
        )

    # chdir into JaxGCRL/jaxgcrl for the duration of env construction so that
    # CWD-relative asset paths (e.g. arm envs' ``envs/assets/panda_reach.xml``)
    # resolve. Restored before we return.
    with _chdir(_JAXGCRL_PATH / "jaxgcrl"):
        return _dispatch(env_name, backend, **env_kwargs)


def _dispatch(env_name: str, backend: Optional[str], **env_kwargs: Any) -> Any:
    """Inner dispatcher — assumes CWD is JaxGCRL/jaxgcrl."""
    # -- Brax native locomotion (dense reward, published baselines) --
    # These bypass JaxGCRL entirely; ``backend`` selects the Brax sim backend.
    if env_name.startswith("brax_"):
        from brax import envs as brax_envs
        brax_name = env_name[len("brax_"):]
        if backend is not None:
            env_kwargs.setdefault("backend", backend)
        return brax_envs.create(brax_name, **env_kwargs)

    # -- JaxGCRL locomotion / ant variants --
    if env_name == "ant":
        from jaxgcrl.envs.ant import Ant
        return Ant(backend=backend or "spring", **env_kwargs)
    if env_name == "ant_random_start":
        from jaxgcrl.envs.ant import Ant
        return Ant(backend=backend or "spring", randomize_start=True, **env_kwargs)
    if env_name == "ant_ball":
        from jaxgcrl.envs.ant_ball import AntBall
        return AntBall(backend=backend or "spring", **env_kwargs)
    if env_name == "ant_push":
        if backend not in (None, "mjx"):
            raise ValueError(
                f"ant_push is stable only in backend='mjx'; got backend={backend!r}."
            )
        from jaxgcrl.envs.ant_push import AntPush
        return AntPush(backend="mjx", **env_kwargs)
    if env_name == "humanoid":
        from jaxgcrl.envs.humanoid import Humanoid
        return Humanoid(backend=backend or "spring", **env_kwargs)
    if env_name == "cheetah":
        from jaxgcrl.envs.half_cheetah import Halfcheetah
        # Halfcheetah constructor takes no backend kw in JaxGCRL.
        return Halfcheetah(**env_kwargs)

    # -- mazes (locomotion + maze layout) --
    if "maze" in env_name:
        if env_name.startswith("ant_ball_"):
            from jaxgcrl.envs.ant_ball_maze import AntBallMaze
            layout = env_name[len("ant_ball_"):]
            return AntBallMaze(backend=backend or "spring", maze_layout_name=layout, **env_kwargs)
        if env_name.startswith("ant_"):
            from jaxgcrl.envs.ant_maze import AntMaze
            layout = env_name[len("ant_"):]
            return AntMaze(backend=backend or "spring", maze_layout_name=layout, **env_kwargs)
        if env_name.startswith("humanoid_"):
            from jaxgcrl.envs.humanoid_maze import HumanoidMaze
            layout = env_name[len("humanoid_"):]
            return HumanoidMaze(backend=backend or "spring", maze_layout_name=layout, **env_kwargs)
        if env_name.startswith("simple_"):
            from jaxgcrl.envs.simple_maze import SimpleMaze
            layout = env_name[len("simple_"):]
            return SimpleMaze(backend=backend or "spring", maze_layout_name=layout, **env_kwargs)
        raise ValueError(f"Unknown maze family in env_name: {env_name!r}")

    # -- reacher / pushers --
    if env_name == "reacher":
        from jaxgcrl.envs.reacher import Reacher
        return Reacher(backend=backend or "generalized", **env_kwargs)
    if env_name in ("pusher_easy", "pusher_hard"):
        from jaxgcrl.envs.pusher import Pusher
        kind = "easy" if env_name == "pusher_easy" else "hard"
        return Pusher(backend=backend or "generalized", kind=kind, **env_kwargs)
    if env_name == "pusher_reacher":
        from jaxgcrl.envs.pusher import PusherReacher
        return PusherReacher(backend=backend or "generalized", **env_kwargs)
    if env_name == "pusher2":
        from jaxgcrl.envs.pusher2 import Pusher2
        return Pusher2(backend=backend or "generalized", **env_kwargs)

    # -- arm manipulation --
    if env_name == "arm_reach":
        from jaxgcrl.envs.manipulation.arm_reach import ArmReach
        return ArmReach(backend=backend or "mjx", **env_kwargs)
    if env_name == "arm_grasp":
        from jaxgcrl.envs.manipulation.arm_grasp import ArmGrasp
        return ArmGrasp(backend=backend or "mjx", **env_kwargs)
    if env_name == "arm_push_easy":
        from jaxgcrl.envs.manipulation.arm_push_easy import ArmPushEasy
        return ArmPushEasy(backend=backend or "mjx", **env_kwargs)
    if env_name == "arm_push_hard":
        from jaxgcrl.envs.manipulation.arm_push_hard import ArmPushHard
        return ArmPushHard(backend=backend or "mjx", **env_kwargs)
    if env_name == "arm_binpick_easy":
        from jaxgcrl.envs.manipulation.arm_binpick_easy import ArmBinpickEasy
        return ArmBinpickEasy(backend=backend or "mjx", **env_kwargs)
    if env_name == "arm_binpick_hard":
        from jaxgcrl.envs.manipulation.arm_binpick_hard import ArmBinpickHard
        return ArmBinpickHard(backend=backend or "mjx", **env_kwargs)

    # Unreachable — LEGAL_ENVS check at top covers all cases.
    raise ValueError(f"Env '{env_name}' not handled by dispatcher (bug).")


# ---------------------------------------------------------------------------
# wrap_for_training: delegate to brax.envs.training.wrap
# ---------------------------------------------------------------------------


def wrap_for_training(
    env: Any, *, episode_length: int = 1001, action_repeat: int = 1
) -> Any:
    """Wrap a raw env with Brax's training wrapper (auto-reset + batching).

    Returns an env whose ``reset(key_batch)`` accepts a ``(num_envs, 2)`` key
    array and produces batched state; ``step(state, action)`` advances all
    envs in parallel with automatic reset on termination/truncation.

    Kept separate from ``create_env`` so callers can inspect or wrap envs
    in other ways before training-wrap.
    """
    from brax import envs as brax_envs
    return brax_envs.training.wrap(
        env, episode_length=episode_length, action_repeat=action_repeat
    )


__all__ = [
    "LEGAL_ENVS",
    "JAXGCRL_ASSET_DIR",
    "create_env",
    "wrap_for_training",
]
