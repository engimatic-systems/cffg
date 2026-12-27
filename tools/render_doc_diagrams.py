"""Render canonical paper-style CFFG SVG diagrams into docs/assets/ via cffg.viz.

Usage:
  uv run python tools/render_doc_diagrams.py
  uv run python tools/render_doc_diagrams.py --check
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from cffg import build_gridworld
from cffg.core import (
    BlobRef,
    Broadcast,
    Expose,
    FactorSpec,
    PlateSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)
from cffg.models import build_rollout, lgssm, rslds
from cffg.viz import render_svg


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "docs" / "assets"


def _quickstart_gridworld() -> Template:
    template, _ = build_gridworld(past=1, steps=1, k=2, acc=1.0)
    return template


def _gfe_rollout() -> Template:
    template, _ = build_rollout(
        "gfe-rollout",
        steps=2,
        d=np.array([0.5, 0.5]),
        A=np.array([[0.9, 0.1], [0.1, 0.9]]),
        c=np.array([0.9, 0.1]),
        e=np.array([0.5, 0.5]),
        Bs=np.array(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.0, 1.0], [1.0, 0.0]],
            ]
        ),
        learned_a=True,
    )
    return template


def _lgssm_kalman() -> Template:
    template, _ = lgssm(
        n_steps=3,
        f=np.array([[0.8]]),
        q=np.array([[0.1]]),
        h=np.array([[1.0]]),
        r=np.array([[0.2]]),
        m0=np.array([0.0]),
        p0=np.array([[1.0]]),
    )
    return template


def _hybrid_rslds() -> Template:
    template, _ = rslds(
        2,
        dynamics_matrix=np.array([[[0.85]], [[-0.45]]]),
        dynamics_offset=np.array([[0.15], [-0.25]]),
        dynamics_covariance=np.array([[[0.18]], [[0.28]]]),
        recurrence_weights=np.array([[[1.1]], [[-0.9]]]),
        recurrence_offsets=np.array([[-0.1], [0.2]]),
        emission_matrix=np.ones((1, 1)),
        emission_covariance=np.array([[0.12]]),
        initial_state_mean=np.array([0.1]),
        initial_state_covariance=np.array([[0.7]]),
        initial_regime_probability=np.array([0.55, 0.45]),
    )
    return template


def _plated_sensors() -> Template:
    sensor_fragment = Template(
        name="sensor_slice",
        variables={
            "z": VariableSpec("z", 3),
            "y": VariableSpec("y", 3),
        },
        factors={
            "emit": FactorSpec(
                "emit",
                "matrix_cat",
                edges={"in": "z", "out": "y"},
                param_blobs={"matrix": "A"},
            )
        },
        ports={
            "state": PortSpec("state", "z", PortRole.GLUE),
            "obs": PortSpec("obs", "y", PortRole.DATA),
        },
        blobs={"A": BlobRef("A", "A.npy")},
    )
    return Template(
        name="plated-sensor-bank",
        variables={"z_hub": VariableSpec("z_hub", 3)},
        factors={
            "prior": FactorSpec(
                "prior",
                "categorical",
                edges={"out": "z_hub"},
                param_blobs={"statistic": "d"},
            )
        },
        blobs={"d": BlobRef("d", "d.npy")},
        plates={
            "sensors": PlateSpec(
                fragment=sensor_fragment,
                dims=(4,),
                bonds=(Broadcast("state", "z_hub"), Expose()),
            )
        },
    )


def _hard_constraint() -> Template:
    return Template(
        name="three-way-assignment",
        variables={f"x{i}": VariableSpec(f"x{i}", 3) for i in range(3)},
        factors={
            **{
                f"prior{i}": FactorSpec(
                    f"prior{i}",
                    "categorical",
                    edges={"out": f"x{i}"},
                    param_blobs={"statistic": f"p{i}"},
                )
                for i in range(3)
            },
            "distinct": FactorSpec(
                "distinct",
                "alldifferent",
                edges={f"x{i}": f"x{i}" for i in range(3)},
            ),
        },
        blobs={f"p{i}": BlobRef(f"p{i}", f"p{i}.npy") for i in range(3)},
    )


DIAGRAMS = {
    "quickstart-gridworld.svg": _quickstart_gridworld,
    "gfe-rollout.svg": _gfe_rollout,
    "lgssm-kalman.svg": _lgssm_kalman,
    "hybrid-rslds.svg": _hybrid_rslds,
    "plated-sensors.svg": _plated_sensors,
    "hard-constraint.svg": _hard_constraint,
}


def render_all() -> dict[str, str]:
    return {name: render_svg(builder()).rstrip("\n") + "\n" for name, builder in DIAGRAMS.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Directory for rendered SVG assets (default: docs/assets).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing SVG assets match freshly rendered output.",
    )
    args = parser.parse_args(argv)

    rendered = render_all()
    if args.check:
        stale = []
        for name, svg in rendered.items():
            path = args.out_dir / name
            if not path.is_file() or path.read_text() != svg:
                stale.append(name)
        if stale:
            print(
                f"Stale or missing SVG diagrams in {args.out_dir}: {stale}. "
                "Re-run `uv run python tools/render_doc_diagrams.py`.",
                file=sys.stderr,
            )
            return 1
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, svg in rendered.items():
        (args.out_dir / name).write_text(svg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
