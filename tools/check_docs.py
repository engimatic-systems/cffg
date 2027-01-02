"""Validate documentation layout, line budgets, links, facades, and ticket badges.

Usage:
  uv run python tools/check_docs.py
"""

from __future__ import annotations

import ast
from importlib import import_module
from types import ModuleType
from pathlib import Path
import re
import sys

import cffg
import cffg.core
import cffg.goals
import cffg.kernels
import cffg.models
import cffg.viz


REPO = Path(__file__).resolve().parents[1]

ROOT_BUDGETS: dict[str, int] = {
    "AGENTS.md": 300,
    "README.md": 200,
    "docs/NORTH_STAR.md": 220,
    "docs/ROADMAP.md": 250,
    "docs/CAPABILITIES.md": 260,
    "docs/LIMITATIONS.md": 260,
    "docs/READING.md": 160,
}

DIR_BUDGETS: dict[str, int] = {
    "docs/guides": 420,
    "docs/architecture": 750,
    "docs/derivations": 600,
}

EXEMPT_TOP_DIRS = {
    ".git",
    ".venv",
    ".tickets",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "notes",
}

def discover_examples(repo: Path = REPO) -> set[str]:
    examples_dir = repo / "examples"
    if not examples_dir.is_dir():
        return set()
    return {p.relative_to(repo).as_posix() for p in sorted(examples_dir.glob("*.py"))}


EXAMPLES = discover_examples(REPO)


def find_repo_markdown(repo: Path = REPO) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo.rglob("*.md")):
        rel = path.relative_to(repo)
        if rel.parts[0] in EXEMPT_TOP_DIRS:
            continue
        if len(rel.parts) >= 2 and rel.parts[:2] == ("docs", "todo-notes"):
            continue
        files.append(path)
    return files


def check_layout_and_budgets(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    for rel_str in ROOT_BUDGETS:
        if not (repo / rel_str).is_file():
            errors.append(f"Missing required canonical document: {rel_str}")

    for dir_rel in DIR_BUDGETS:
        dir_path = repo / dir_rel
        if not dir_path.is_dir() or not any(dir_path.glob("*.md")):
            errors.append(f"Missing or empty documentation directory: {dir_rel}/")

    for path in find_repo_markdown(repo):
        rel_str = path.relative_to(repo).as_posix()
        parent_str = path.parent.relative_to(repo).as_posix()
        line_count = len(path.read_text().splitlines())
        if rel_str in ROOT_BUDGETS:
            limit = ROOT_BUDGETS[rel_str]
            if line_count > limit:
                errors.append(f"{rel_str}: {line_count} lines exceeds budget of {limit}")
        elif parent_str in DIR_BUDGETS:
            limit = DIR_BUDGETS[parent_str]
            if line_count > limit:
                errors.append(f"{rel_str}: {line_count} lines exceeds {parent_str}/ budget of {limit}")
        else:
            errors.append(f"Unsanctioned markdown path: {rel_str}")

    # Every file inside docs/guides, docs/architecture, docs/derivations must be indexed.
    readme_text = (repo / "README.md").read_text() if (repo / "README.md").is_file() else ""
    for dir_rel in ("docs/architecture", "docs/derivations"):
        index_path = repo / dir_rel / "README.md"
        if not index_path.is_file():
            errors.append(f"Missing index file: {dir_rel}/README.md")
            continue
        index_text = index_path.read_text()
        for member in sorted((repo / dir_rel).glob("*.md")):
            if member.name == "README.md":
                continue
            if member.name not in index_text:
                errors.append(f"{dir_rel}/{member.name} is not linked in {dir_rel}/README.md")

    guides_dir = repo / "docs" / "guides"
    if guides_dir.is_dir():
        for guide in sorted(guides_dir.glob("*.md")):
            if guide.name == "README.md":
                continue
            if f"docs/guides/{guide.name}" not in readme_text:
                errors.append(f"docs/guides/{guide.name} is not linked from root README.md")

    return errors


def heading_anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    in_fence = False
    for line in path.read_text().splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r"^#{1,6}\s+(.+)$", line)
        if match:
            raw = match.group(1).strip()
            slug = re.sub(r"[^a-z0-9 _-]", "", raw.lower()).replace(" ", "-")
            anchors.add(re.sub(r"-+", "-", slug))
    return anchors


def _strip_fences(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    cleaned = "\n".join(out)
    # Strip display/inline LaTeX math and inline code spans so expressions like
    # `$\bar{B}_u[z', z](\log q_w)$` are not mistaken for markdown links.
    cleaned = re.sub(r"\$\$.*?\$\$", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"`[^`\n]+`", "", cleaned)
    cleaned = re.sub(r"\$[^$\n]+\$", "", cleaned)
    return cleaned


def check_links_and_examples(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    linked_examples: set[str] = set()
    md_files = find_repo_markdown(repo)
    bench_dir = repo / "notes" / "benchmarks"
    if bench_dir.is_dir():
        md_files.extend(sorted(bench_dir.glob("*.md")))

    anchor_cache: dict[Path, set[str]] = {}
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    for doc in md_files:
        rel_doc = doc.relative_to(repo).as_posix()
        prose = _strip_fences(doc.read_text())
        if rel_doc != "AGENTS.md" and "agent-share" in prose:
            # Allow literal CLI output description only in 07-studio.md if needed, never links.
            for dest in link_pattern.findall(prose):
                if "agent-share" in dest:
                    errors.append(f"{rel_doc}: forbidden link into agent-share ({dest})")

        for raw_dest in link_pattern.findall(prose):
            dest = raw_dest.strip().split()[0]
            if dest.startswith(("http://", "https://", "mailto:")):
                continue
            target_part, _, fragment = dest.partition("#")
            target_path = doc if not target_part else (doc.parent / target_part).resolve()
            if not target_path.exists():
                errors.append(f"{rel_doc}: broken link {dest!r}")
                continue
            try:
                target_rel = target_path.relative_to(repo.resolve()).as_posix()
            except ValueError:
                errors.append(f"{rel_doc}: link escapes repository ({dest!r})")
                continue
            if target_rel.startswith("examples/") and target_rel.endswith(".py"):
                linked_examples.add(target_rel)
            if fragment and target_path.suffix == ".md":
                anchors = anchor_cache.setdefault(target_path, heading_anchors(target_path))
                if fragment not in anchors:
                    errors.append(f"{rel_doc}: missing anchor #{fragment} in {target_rel}")

    missing_examples = sorted(discover_examples(repo) - linked_examples)
    if missing_examples:
        errors.append(f"Runnable examples not linked from documentation: {missing_examples}")
    return errors


def _marked(text: str, name: str) -> str:
    start = f"<!-- {name}:start -->"
    end = f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Expected unique marker {name!r}")
    return text.split(start, 1)[1].split(end, 1)[0]


def _symbols(text: str, name: str) -> list[str]:
    return re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", _marked(text, name))


def _entry_point(token: str) -> bool:
    if token.startswith(('"', "'")):
        try:
            factor = ast.literal_eval(token)
        except (ValueError, SyntaxError):
            return False
        return isinstance(factor, str) and factor in cffg.core.FACTOR_TYPES
    if token in ('semiring="max"', 'semiring="sum"'):
        return True
    parts = token.split(".")
    if len(parts) == 1:
        return token in cffg.__all__ and callable(getattr(cffg, token, None))
    if parts[0] != "cffg" or not all(p.isidentifier() and not p.startswith("_") for p in parts):
        return False
    owner = cffg
    for part in parts[1:]:
        if hasattr(owner, part):
            owner = getattr(owner, part)
        elif isinstance(owner, ModuleType) and hasattr(owner, "__path__"):
            try:
                owner = import_module(f"{owner.__name__}.{part}")
            except ModuleNotFoundError:
                return False
        else:
            return False
    return callable(owner) or isinstance(owner, ModuleType)


def check_entry_points(readme: str) -> list[str]:
    """Resolve only the Entry Points column of the domain table."""
    table = readme.partition("| Domain | Entry Points |")[2].split("\n\n", 1)[0]
    rows = [line.split("|") for line in table.splitlines()[2:] if line.startswith("|")]
    errors = [] if rows else ["README.md missing domain Entry Points table"]
    for fields in rows:
        entries = re.findall(r"`([^`]+)`", fields[2]) if len(fields) > 2 else []
        if not entries:
            errors.append(f"README.md missing entry points for {fields[1].strip()}")
        for token in entries:
            if not _entry_point(token):
                errors.append(f"README.md invalid entry point `{token}`")
    return errors


def check_quickstart_and_vocabularies(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    readme = (repo / "README.md").read_text()
    errors.extend(check_entry_points(readme))
    for required in (
        "uv init --python 3.12",
        "uv add --editable ../cffg",
        "uv run python -c 'import cffg;",
    ):
        if required not in readme:
            errors.append(f"README.md missing installation line: {required!r}")
    if "\n[tool.uv.sources]\n" in readme:
        errors.append("README.md should not include hand-written [tool.uv.sources]")

    try:
        marked = _marked(readme, "executable-quickstart")
        source = marked.split("```python", 1)[1].split("```", 1)[0]
        syntax = ast.parse(source)
        imports = [node for node in ast.walk(syntax) if isinstance(node, ast.ImportFrom)]
        if not imports or not all(node.module == "cffg" for node in imports):
            errors.append("Quickstart must import exclusively from top-level `cffg`")
        for node in imports:
            for alias in node.names:
                if alias.name not in cffg.__all__:
                    errors.append(f"Quickstart imports non-facade symbol {alias.name!r}")
        if ".require_converged()" not in source or "objective_contract" not in source:
            errors.append("Quickstart must demonstrate .require_converged() and objective_contract")
    except Exception as exc:
        errors.append(f"README.md executable-quickstart invalid: {exc}")

    cap_path = repo / "docs" / "CAPABILITIES.md"
    if not cap_path.is_file():
        errors.append("Missing docs/CAPABILITIES.md")
        return errors
    cap_text = cap_path.read_text()

    for factor in cffg.core.FACTOR_TYPES:
        if f"`{factor}`" not in cap_text:
            errors.append(f"docs/CAPABILITIES.md missing built-in factor `{factor}`")
    for constraint in cffg.core.ConstraintKind:
        if f"`{constraint.value}`" not in cap_text:
            errors.append(f"docs/CAPABILITIES.md missing ConstraintKind `{constraint.value}`")

    expected_facades = {
        "facade-cffg": ("cffg", cffg.__all__),
        "facade-core": ("cffg.core", cffg.core.__all__),
        "facade-goals": ("cffg.goals", cffg.goals.__all__),
        "facade-kernels": ("cffg.kernels", cffg.kernels.__all__),
        "facade-models": ("cffg.models", cffg.models.__all__),
        "facade-viz": ("cffg.viz", cffg.viz.__all__),
    }
    for marker, (mod_label, runtime_exports) in expected_facades.items():
        try:
            documented = _symbols(cap_text, marker)
            if documented != list(runtime_exports):
                errors.append(
                    f"docs/CAPABILITIES.md {marker} mismatch: documented={documented!r} != runtime={list(runtime_exports)!r}"
                )
        except ValueError as exc:
            errors.append(f"docs/CAPABILITIES.md: {exc}")
        summary_match = re.search(
            rf"<summary><code>{re.escape(mod_label)}</code>[^<]*\((\d+)\)</summary>",
            cap_text,
        )
        if not summary_match:
            errors.append(f"docs/CAPABILITIES.md missing <summary> export count for `{mod_label}`")
        elif int(summary_match.group(1)) != len(runtime_exports):
            errors.append(
                f"docs/CAPABILITIES.md `{mod_label}` <summary> count ({summary_match.group(1)}) "
                f"!= runtime export count ({len(runtime_exports)})"
            )

    return errors


def check_derivation_headers(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    deriv_dir = repo / "docs" / "derivations"
    if not deriv_dir.is_dir():
        return errors

    for path in sorted(deriv_dir.glob("D*.md")):
        rel = path.relative_to(repo).as_posix()
        text = path.read_text()
        preamble = re.split(r"^##\s+", text, maxsplit=1, flags=re.MULTILINE)[0]
        if "[← Back to Derivations Index](README.md)" not in preamble:
            errors.append(f"{rel}: missing '[← Back to Derivations Index](README.md)' header link")
        if "| Field | Summary |" not in preamble:
            errors.append(f"{rel}: missing '| Field | Summary |' metadata summary table above first ## section")
    return errors


def check_architecture_headings(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    arch_dir = repo / "docs" / "architecture"
    if not arch_dir.is_dir():
        return errors

    terminal_h2 = {"## Dependency and Interchange Policy"}
    for path in sorted(arch_dir.glob("*.md")):
        rel = path.relative_to(repo).as_posix()
        seen_h2 = False
        current_h2 = ""
        in_fence = False
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if line.startswith("## "):
                seen_h2 = True
                current_h2 = line.strip()
            elif re.match(r"^#{3,6}\s+", line):
                if not seen_h2:
                    errors.append(
                        f"{rel}:{lineno}: orphan subsection {line.strip()!r} appears before the first ## section"
                    )
                elif current_h2 in terminal_h2:
                    errors.append(
                        f"{rel}:{lineno}: subsection {line.strip()!r} appended under terminal section {current_h2!r}"
                    )
    return errors


def check_open_ticket_badges(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    tickets_dir = repo / ".tickets"
    if not tickets_dir.is_dir():
        return errors

    ticket_status: dict[str, str] = {}
    for ticket_file in tickets_dir.glob("*.md"):
        m = re.search(r"^status:\s*(\S+)", ticket_file.read_text(), re.MULTILINE)
        if m:
            ticket_status[ticket_file.stem] = m.group(1)

    # Lines bearing 🚧 in CAPABILITIES.md, LIMITATIONS.md, or ROADMAP.md must not cite closed tickets.
    ticket_re = re.compile(r"`([a-z][a-z0-9]{1,6}-[a-z0-9]{4})`")
    for rel in ("docs/CAPABILITIES.md", "docs/LIMITATIONS.md", "docs/ROADMAP.md"):
        path = repo / rel
        if not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if "🚧" not in line:
                continue
            for tid in ticket_re.findall(line):
                if tid not in ticket_status:
                    errors.append(f"{rel}:{lineno}: unknown ticket `{tid}` on active-gap row")
                elif ticket_status[tid] == "closed":
                    errors.append(
                        f"{rel}:{lineno}: ticket `{tid}` is closed in .tickets/ — update 🚧 status badge"
                    )
    return errors


DELETED_DOC_RE = re.compile(r"\b(?:docs/)?(?:ARCHITECTURE|DERIVATIONS)\.md\b")


def check_open_ticket_doc_paths(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    tickets_dir = repo / ".tickets"
    if not tickets_dir.is_dir():
        return errors

    for ticket_file in sorted(tickets_dir.glob("*.md")):
        text = ticket_file.read_text()
        m = re.search(r"^status:\s*(\S+)", text, re.MULTILINE)
        if not m or m.group(1) not in {"open", "in_progress"}:
            continue
        active_body = re.split(r"^##\s+(?:Notes|Handoff)\b", text, maxsplit=1, flags=re.MULTILINE)[0]
        for lineno, line in enumerate(active_body.splitlines(), start=1):
            for hit in DELETED_DOC_RE.findall(line):
                errors.append(
                    f".tickets/{ticket_file.name}:{lineno}: active ticket references deleted {hit!r} "
                    "(use docs/architecture/README.md or docs/derivations/)"
                )
    return errors


def check_svg_assets(repo: Path = REPO) -> list[str]:
    from render_doc_diagrams import render_all

    errors: list[str] = []
    assets_dir = repo / "docs" / "assets"
    for name, expected_svg in render_all().items():
        path = assets_dir / name
        if not path.is_file():
            errors.append(f"Missing SVG diagram: docs/assets/{name}")
        elif path.read_text() != expected_svg:
            errors.append(
                f"Stale SVG diagram: docs/assets/{name} (re-run tools/render_doc_diagrams.py)"
            )
    return errors


COMPOSABILITY_CELL_MAX_WORDS = 12
LIMITATIONS_CELL_MAX_WORDS = 25
CAPABILITIES_STATUS_MAX_WORDS = 18
COMPOSABILITY_GLYPHS = ("✅", "≈", "🚧", "❌", "❓")
WHY_TEMPLATE_START_DATE = "2027-01-01"
WHY_REQUIRED_LABELS = (
    "User story",
    "Approach & North Star",
    "Before vs. after",
    "Not included yet",
)


def _visible_words(cell: str) -> int:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cell)
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace(r"\|", " ")
    text = re.sub(r"[`*_~]", "", text)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9_./+-]*", text))


def _strip_fenced_blocks(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _section_body(text: str, heading: str) -> str | None:
    clean = _strip_fenced_blocks(text)
    pattern = rf"^{re.escape(heading)}\s*$"
    match = re.search(pattern, clean, re.MULTILINE)
    if not match:
        return None
    rest = clean[match.end():]
    next_h2 = re.search(r"^##\s+", rest, re.MULTILINE)
    return rest[: next_h2.start()] if next_h2 else rest


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def _table_data_rows(section: str) -> list[tuple[int, list[str]]]:
    rows: list[tuple[int, list[str]]] = []
    in_table = False
    pending_header = False
    for idx, line in enumerate(section.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or "|" not in stripped:
            in_table = False
            pending_header = False
            continue
        cells = _split_table_row(stripped)
        if len(cells) >= 2 and all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            in_table = pending_header
            pending_header = False
            continue
        if in_table:
            rows.append((idx, cells))
        else:
            pending_header = len(cells) >= 2
    return rows


def check_composability_and_cell_budgets(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    lim_path = repo / "docs" / "LIMITATIONS.md"
    if lim_path.is_file():
        lim_text = lim_path.read_text()
        comp_sec = _section_body(lim_text, "## 1. Composability Matrix")
        if comp_sec is None:
            errors.append("docs/LIMITATIONS.md: missing '## 1. Composability Matrix' section")
        else:
            legend_line = next(
                (ln for ln in comp_sec.splitlines() if ln.strip().lower().startswith("legend:")),
                None,
            )
            if legend_line is None:
                errors.append("docs/LIMITATIONS.md: Composability Matrix missing 'Legend:' line")
            else:
                missing_glyphs = [g for g in COMPOSABILITY_GLYPHS if g not in legend_line]
                if missing_glyphs:
                    errors.append(
                        f"docs/LIMITATIONS.md: Composability Matrix Legend missing glyph(s): {missing_glyphs}"
                    )
            if "no transitive" not in comp_sec.lower():
                errors.append(
                    "docs/LIMITATIONS.md: Composability Matrix must state 'No transitive claims across cells'"
                )
            comp_rows = _table_data_rows(comp_sec)
            if not comp_rows:
                errors.append("docs/LIMITATIONS.md: Composability Matrix has no data rows")
            for row_idx, cells in comp_rows:
                row_label = cells[0] if cells else f"row {row_idx}"
                for col_idx, cell in enumerate(cells, start=1):
                    count = _visible_words(cell)
                    if count > COMPOSABILITY_CELL_MAX_WORDS:
                        errors.append(
                            f"docs/LIMITATIONS.md §1 {row_label} col {col_idx}: "
                            f"{count} visible words exceeds cap ({COMPOSABILITY_CELL_MAX_WORDS})"
                        )
                    if col_idx > 1 and "≈" in cell and not re.search(r"\]\([^)\s]+\)", cell):
                        errors.append(
                            f"docs/LIMITATIONS.md §1 {row_label} col {col_idx}: "
                            "approximate cell ('≈') must link to a non-empty derivation or limitation"
                        )

        prac_sec = _section_body(lim_text, "## 3. Practical Limitations and Workarounds")
        if prac_sec is None:
            errors.append("docs/LIMITATIONS.md: missing '## 3. Practical Limitations and Workarounds' section")
        else:
            prac_rows = _table_data_rows(prac_sec)
            if not prac_rows:
                errors.append("docs/LIMITATIONS.md: §3 Practical Limitations and Workarounds has no data rows")
            for row_idx, cells in prac_rows:
                row_label = cells[0] if cells else f"row {row_idx}"
                for col_idx, cell in enumerate(cells, start=1):
                    count = _visible_words(cell)
                    if count > LIMITATIONS_CELL_MAX_WORDS:
                        errors.append(
                            f"docs/LIMITATIONS.md §3 {row_label} col {col_idx}: "
                            f"{count} visible words exceeds cap ({LIMITATIONS_CELL_MAX_WORDS})"
                        )

    cap_path = repo / "docs" / "CAPABILITIES.md"
    if cap_path.is_file():
        cap_text = cap_path.read_text()
        surf_sec = _section_body(cap_text, "## 1. Support Across Runtime Surfaces")
        if surf_sec is None:
            errors.append("docs/CAPABILITIES.md: missing '## 1. Support Across Runtime Surfaces' section")
        else:
            surf_rows = _table_data_rows(surf_sec)
            if not surf_rows:
                errors.append("docs/CAPABILITIES.md: §1 Support Across Runtime Surfaces has no data rows")
            for row_idx, cells in surf_rows:
                row_label = cells[0] if cells else f"row {row_idx}"
                for col_idx, cell in enumerate(cells[1:7], start=2):
                    count = _visible_words(cell)
                    if count > CAPABILITIES_STATUS_MAX_WORDS:
                        errors.append(
                            f"docs/CAPABILITIES.md §1 {row_label} col {col_idx}: "
                            f"{count} visible words exceeds cap ({CAPABILITIES_STATUS_MAX_WORDS})"
                        )
    return errors


def check_new_ticket_why_template(repo: Path = REPO) -> list[str]:
    errors: list[str] = []
    tickets_dir = repo / ".tickets"
    if not tickets_dir.is_dir():
        return errors

    for ticket_file in sorted(tickets_dir.glob("*.md")):
        text = ticket_file.read_text()
        status_m = re.search(r"^status:\s*(\S+)", text, re.MULTILINE)
        if not status_m or status_m.group(1) not in {"open", "in_progress"}:
            continue
        created_m = re.search(r"^created:\s*(\d{4}-\d{2}-\d{2})", text, re.MULTILINE)
        if not created_m or created_m.group(1) < WHY_TEMPLATE_START_DATE:
            continue
        why_sec = _section_body(text, "## Why / Capability")
        if why_sec is None:
            errors.append(f".tickets/{ticket_file.name}: missing '## Why / Capability' section")
            continue
        lines = why_sec.splitlines()
        for label in WHY_REQUIRED_LABELS:
            pat = re.compile(
                rf"^\s*[-*+]\s*[*`]*{re.escape(label)}[*`]*\s*:[*`]*(.*)$",
                re.IGNORECASE,
            )
            found = False
            for i, line in enumerate(lines):
                m = pat.match(line)
                if not m:
                    continue
                body_parts = [m.group(1)]
                for cont in lines[i + 1 :]:
                    if not cont.strip() or re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|#)", cont):
                        break
                    body_parts.append(cont)
                if re.search(r"[A-Za-z0-9]", " ".join(body_parts)):
                    found = True
                    break
            if not found:
                errors.append(
                    f".tickets/{ticket_file.name}: Why section missing nonempty bullet '{label}:'"
                )
    return errors


def run_all_checks(repo: Path = REPO) -> list[str]:
    sys.path.insert(0, str(repo / "tools"))
    errors: list[str] = []
    errors.extend(check_layout_and_budgets(repo))
    errors.extend(check_links_and_examples(repo))
    if (repo / "README.md").is_file() and (repo / "docs" / "CAPABILITIES.md").is_file():
        errors.extend(check_quickstart_and_vocabularies(repo))
    errors.extend(check_derivation_headers(repo))
    errors.extend(check_architecture_headings(repo))
    errors.extend(check_open_ticket_badges(repo))
    errors.extend(check_open_ticket_doc_paths(repo))
    errors.extend(check_composability_and_cell_budgets(repo))
    errors.extend(check_new_ticket_why_template(repo))
    errors.extend(check_svg_assets(repo))
    return errors


def main() -> int:
    errors = run_all_checks(REPO)
    if errors:
        for err in errors:
            print(f"DOC CHECK FAILED: {err}", file=sys.stderr)
        return 1
    print("All documentation layout, budget, link, vocabulary, ticket, and SVG checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
