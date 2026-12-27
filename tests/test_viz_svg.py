"""SVG backend: well-formedness, paper notation coverage, golden files.

Goldens pin the full pipeline for the canonical models. After a deliberate
visual change, regenerate with:

    CFFG_UPDATE_GOLDENS=1 uv run pytest tests/test_viz_svg.py
"""

from collections import Counter
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest

from cffg.models.tmaze import build_tmaze
from cffg.viz import build_scene, render_svg, save_svg, to_svg

GOLDEN = Path(__file__).parent / "golden"


def elements(svg: str, tag: str) -> list:
    root = ET.fromstring(svg)  # raises on malformed XML
    return [e for e in root.iter() if e.tag.endswith(f"}}{tag}")]


@pytest.fixture(scope="module")
def tmaze():
    return build_tmaze()[0]


def test_svg_is_well_formed_at_every_level(tmaze, viz_gallery):
    for level in range(5):
        svg = render_svg(tmaze, level=level)
        ET.fromstring(svg)
        viz_gallery(svg, tag=f"level {level}")  # the p.19 compression story


def test_notation_inventory(tmaze):
    svg = render_svg(tmaze, level=4)
    texts = [t.text for t in elements(svg, "text") if t.text]
    assert "Cat" in texts and "TM" in texts and "=" in texts
    # 2 planning slices: 2 dashed composite boxes + 2 P-substitution squares
    rects = elements(svg, "rect")
    assert sum(1 for r in rects if r.get("stroke-dasharray")) == 2
    squares = [r for r in rects if r.get("width") == r.get("height") == "12.0"]
    assert len(squares) == 2
    # subscripts render as absolute-size tspans (cairosvg chokes on %)
    assert all("%" not in (t.get("font-size") or "") for t in elements(svg, "tspan"))


def test_compression_removes_beads(tmaze):
    full = len(elements(render_svg(tmaze, level=0), "circle"))
    compressed = len(elements(render_svg(tmaze, level=4), "circle"))
    assert compressed < full


def test_save_svg(tmaze, tmp_path):
    out = save_svg(tmaze, tmp_path / "tmaze.svg")
    assert out.read_text().startswith("<svg")


def test_render_is_deterministic(tmaze):
    assert render_svg(tmaze) == render_svg(tmaze)


def test_svg_uses_each_scene_caption_once_including_repeated_blob_refs():
    from test_kalman import F, H, M0, P0, Q, R, lgssm

    template, _ = lgssm(n_steps=3, f=F, q=Q, h=H, r=R, m0=M0, p0=P0)
    scene = build_scene(template, level=4)
    labels = scene.labels()
    blob_refs = Counter(label.ref for label in labels if label.ref.startswith("blob:"))
    assert any(count > 1 for count in blob_refs.values())

    expected = Counter((label.text, f"{label.x:.1f}", f"{label.y:.1f}", label.size, label.anchor)
                       for label in labels)
    texts = elements(to_svg(scene), "text")
    actual = Counter(("".join(node.itertext()), node.get("x"), node.get("y"),
                      float(node.get("font-size")), node.get("text-anchor", "start"))
                     for node in texts if node.get("font-style") == "italic"
                     and node.get("dominant-baseline") is None)
    assert actual == expected


@pytest.mark.parametrize("role", ["prior", "goal", None])
def test_continuous_open_ring_and_full_dimension_scale(role):
    from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec
    from cffg.viz import derive
    from cffg.viz.diagram import TerminalKind
    from cffg.viz.scene import Path, Terminal
    from test_kalman import _check_domain_geometry

    template = Template("gaussian-open-domains")
    for name, dimension in (("x", 1), ("latent", 128)):
        template.variables[name] = VariableSpec(name, dim=dimension)
        blobs = {role: f"{role}_{name}" for role in ("mean", "cov")}
        template.factors[name] = FactorSpec(name, "gaussian", {"out": name}, param_blobs=blobs)
        template.blobs.update({blob: BlobRef(blob, f"{blob}.npy") for blob in blobs.values()})
        if role is not None:
            template.ports[name] = PortSpec(name, name, PortRole(role))
    for name in template.variables:
        assert derive(template).wires[f"var:{name}"].label == name

    for level in range(5):
        scene = build_scene(template, level=level)
        assert _finite_scene_points(scene)
        svg = to_svg(scene)
        texts = Counter("".join(node.itertext()) for node in elements(svg, "text"))
        groups = {g.findtext("{*}title"): g for g in elements(svg, "g")}
        for name, dimension, value in (("x", 1, "ℝ¹"), ("latent", 128, "ℝ¹²⁸")):
            ref = f"var:{name}"
            path, = [item for item in scene.by_ref(ref) if isinstance(item, Path)]
            assert path.label == name and path.domain_label.text == value and texts[value] == 1
            _check_domain_geometry(scene, path)
            end = f"port:{name}" if role is not None else ref
            terminal, = [item for item in scene.by_ref(end) if isinstance(item, Terminal)]
            assert (terminal.kind, terminal.dimension) == (TerminalKind.OPEN, dimension)
            group = groups[end]
            outer, inner = group.findall("{*}circle")
            assert outer.get("fill") == "none" and inner.get("fill") == "#ffffff"
            assert float(outer.get("r")) == terminal.ring_radius > float(inner.get("r"))
            assert (outer.get("cx"), outer.get("cy")) == (inner.get("cx"), inner.get("cy"))


def _finite_scene_points(scene):
    from math import isfinite
    from cffg.viz.layout import _item_points

    return all(isfinite(coordinate) for item in scene.items for point in _item_points(item) for coordinate in point)


def test_svg_entrypoints_explain_template_and_scene_inputs(tmaze):
    scene = build_scene(tmaze)
    assert to_svg(scene) == render_svg(tmaze)
    with pytest.raises(TypeError, match="to_svg expects a Scene; use render_svg"):
        to_svg(tmaze)
    with pytest.raises(TypeError, match="expects a Template; use to_svg"):
        render_svg(scene)


def test_disconnected_and_empty_templates_render_without_inference():
    from cffg.core import Template
    from test_viz_layout import gaussian_components

    for template in (Template("empty"), gaussian_components(2)):
        ET.fromstring(render_svg(template))
        assert to_svg(build_scene(template)) == render_svg(template)


def test_gridworld_renders(viz_gallery):
    from cffg.models.gridworld import build_gridworld

    svg = render_svg(build_gridworld()[0], level=4)
    ET.fromstring(svg)
    viz_gallery(svg, tag="gridworld, compressed")


@pytest.mark.parametrize(
    "name,level",
    [("hmm_slice", 0), ("hmm_slice", 4), ("tmaze", 4),
     ("lgssm_domain", 0), ("lgssm_domain", 4),
     ("gaussian_linear", 0), ("gaussian_linear", 4),
     ("gaussian_mixture_linear", 0), ("gaussian_mixture_linear", 4),
     ("fig23_overlay", 4), ("fig24_overlay", 4), ("fig27_overlay", 4)],
)
def test_golden(name, level, hmm_slice, tmaze, viz_gallery):
    from test_kalman import domain_lgssm
    from test_viz_layout import gaussian_junction

    overlay = None
    if name.endswith("_overlay"):
        from cffg import Engine, compile_template
        from cffg.viz import derive_schedule_overlay

        template, arrays = build_tmaze(steps=2, past=int(name == "fig24_overlay"))
        if name == "fig23_overlay":
            arrays["e"] = arrays["e"].copy()
            arrays["e"][:] = [1, 0, 0, 0]  # Fix both future commands.
        overlay = derive_schedule_overlay(template, Engine(compile_template(template, arrays=arrays)))
        if name == "fig23_overlay":
            # Project the priming pass onto the forward prediction path for a fixed policy.
            forward_roles = {"categorical": {"out"}, "transition_mixture": {"out"}, "equality": {"b", "c"}}
            forward = tuple(
                e for e in overlay.events if e.phase == "prime"
                and e.source_role in forward_roles.get(template.factors[e.source_ref[7:]].type, ())
            )
            assert forward and all(not e.gfe for e in forward)
            overlay = replace(overlay, events=forward)
        elif name == "fig24_overlay":
            step = next(e.step for e in overlay.events if e.gfe and e.source_role == "in")
            overlay = overlay.select_step(step)
    elif name.startswith("gaussian"):
        template = gaussian_junction(name)
    elif name == "lgssm_domain":
        template = domain_lgssm()
    else:
        template = {"hmm_slice": hmm_slice, "tmaze": tmaze}[name]
    svg = render_svg(template, level=level, overlay=overlay)
    viz_gallery(svg, tag=f"{name}, level {level}")
    path = GOLDEN / f"{name}_l{level}.svg"
    if os.environ.get("CFFG_UPDATE_GOLDENS") == "1":
        path.parent.mkdir(exist_ok=True)
        path.write_text(svg)
    assert path.exists(), "golden missing; run with CFFG_UPDATE_GOLDENS=1"
    assert svg == path.read_text(), (
        f"render drifted from {path.name}; if intended, regenerate with "
        "CFFG_UPDATE_GOLDENS=1"
    )


def test_rounded_detour_clears_adjacent_box_even_at_large_radius():
    """Each quadratic curve stays in the rectangle containing its control polygon."""
    import re

    from cffg.viz import LayoutStyle, SvgStyle, derive
    from cffg.viz.layout import _place_factors
    from test_viz_layout import _wire_paths, gaussian_junction

    template = gaussian_junction("gaussian_linear")
    grid, _ = _place_factors(derive(template))
    columns = {"xprior": 0, "yprior": 1, "junction": 3}
    offsets = {name: (columns[name] - x, -y) for name, (x, y) in grid.items()}
    # Only 4px between boxes. The x wire has to pass the y prior.
    style = LayoutStyle(compact_box=80, compact_pitch_x=84, compact_pitch_y=84)
    scene = build_scene(template, level=4, style=style, offsets=offsets)
    paths = _wire_paths(template, scene)
    assert len(paths["var:x"].points) > 2
    svg = to_svg(scene, SvgStyle(corner_r=1000))
    group = ET.fromstring(svg).find("{*}g")
    wire_svg = group.findall("{*}path")[list(paths).index("var:x")]
    corners = re.findall(r"L([\d.,-]+) Q([\d.,-]+) ([\d.,-]+)", wire_svg.attrib["d"])
    assert corners
    rectangles = [g.find("{*}rect") for g in group.findall("{*}g")
                  if g.findtext("{*}title") in template.factors]
    assert len(rectangles) == len(template.factors)
    for corner in corners:
        xs, ys = zip(*(map(float, p.split(",")) for p in corner))
        for rect in rectangles:
            x, y, w, h = (float(rect.attrib[key]) for key in ("x", "y", "width", "height"))
            assert max(xs) <= x or min(xs) >= x + w or max(ys) <= y or min(ys) >= y + h
