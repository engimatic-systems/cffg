"""Build and exercise a versioned wheel from a commit on the release branch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib


COMMIT = re.compile(r"[0-9a-f]{40}")
NUMBER = r"(?:0|[1-9][0-9]*)"
RELEASE_SERIES = rf"{NUMBER}\.{NUMBER}\.{NUMBER}"
RELEASE_VERSION = re.compile(rf"(?P<series>{RELEASE_SERIES})(?:(?:a|b|rc){NUMBER})?")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def source_commit(args):
    if not COMMIT.fullmatch(args.main_sha):
        raise SystemExit("Expected the full SHA of the main dispatch commit.")
    if args.tag and args.source_sha:
        raise SystemExit("Choose either a release tag or a development source SHA.")
    if args.tag:
        if not args.tag.startswith("v") or not RELEASE_VERSION.fullmatch(args.tag[1:]):
            raise SystemExit("Expected a release tag such as v0.1.1 or v0.1.1a1.")
        try:
            sha = git("rev-parse", "--verify", "--quiet", f"refs/tags/{args.tag}^{{commit}}")
        except subprocess.CalledProcessError:
            raise SystemExit(f"Release tag {args.tag} does not resolve to a commit.") from None
    else:
        sha = args.source_sha or args.main_sha
        if not COMMIT.fullmatch(sha):
            raise SystemExit("Expected a full, lowercase development source SHA.")
    ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", sha, args.main_sha])
    if ancestry.returncode:
        raise SystemExit(f"Source {sha} must be on main at the dispatch commit.")
    return sha


def development_version(source_version, series, run_id):
    release = RELEASE_VERSION.fullmatch(source_version)
    if release is None:
        raise SystemExit(f"Expected a source release version such as 0.1.0. Got {source_version}.")
    source_series = release["series"]
    base = tuple(map(int, source_series.split(".")))
    if series:
        if not re.fullmatch(RELEASE_SERIES, series):
            raise SystemExit("Expected a development series such as 0.1.1.")
        if tuple(map(int, series.split("."))) <= base:
            raise SystemExit(f"Development series {series} must be greater than {source_series}.")
    else:
        major, minor, patch = base
        series = f"{major}.{minor}.{patch + 1}"
    return f"{series}.dev{run_id}"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smoke_test(wheel, version, example, project):
    project.mkdir()
    (project / "pyproject.toml").write_text(
        f"""[project]
name = "cffg-wheel-smoke"
version = "0.0.0"
requires-python = ">=3.12"
dependencies = ["cffg=={version}"]

[tool.uv.sources]
cffg = {{ path = {json.dumps(str(wheel))} }}
""",
        encoding="utf-8",
    )
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "1"}
    env.pop("PYTHONPATH", None)
    subprocess.run(["uv", "sync", "--python", sys.executable], cwd=project, env=env, check=True)
    subprocess.run(
        [
            "uv", "run", "--locked", "python", "-c",
            """from importlib.metadata import version
from pathlib import Path
from runpy import run_path
import sys
import cffg

assert version("cffg") == sys.argv[1]
assert Path(cffg.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
run_path(sys.argv[2], run_name="__main__")
""",
            version, str(example),
        ],
        cwd=project,
        env=env,
        check=True,
    )


def build(args):
    source_sha = source_commit(args)
    run_id = int(os.environ["GITHUB_RUN_ID"])
    run_attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    if min(run_id, run_attempt) < 1:
        raise SystemExit("Expected positive GitHub run ID and attempt.")

    uv_version = subprocess.check_output(["uv", "--version"], text=True).split()[1]
    backend = f"uv_build=={uv_version}"
    python_version = platform.python_version()
    with tempfile.TemporaryDirectory(prefix="cffg-wheel-") as directory:
        work = Path(directory)
        source = work / "source"
        source.mkdir()
        with tempfile.TemporaryFile() as archive:
            subprocess.run(["git", "archive", source_sha], stdout=archive, check=True)
            archive.seek(0)
            with tarfile.open(fileobj=archive) as snapshot:
                snapshot.extractall(source, filter="data")
        project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))
        if (
            project["project"]["name"] != "cffg"
            or project["build-system"]["build-backend"] != "uv_build"
        ):
            raise SystemExit("Expected CFFG with the uv_build backend.")
        version = project["project"]["version"]
        if args.tag:
            if args.tag != f"v{version}":
                raise SystemExit(f"Tag {args.tag} must match CFFG's version {version}.")
        else:
            version = development_version(version, args.dev_series, run_id)
            subprocess.run(["uv", "version", "--frozen", version], cwd=source, check=True)

        constraint = work / "build-constraints.txt"
        constraint.write_text(backend + "\n", encoding="utf-8")
        epoch = git("show", "-s", "--format=%ct", source_sha)
        distribution = work / "dist"
        command = [
            "uv", "build", "--no-sources", "--wheel", "--python", python_version,
            "--build-constraint", "../build-constraints.txt", "--out-dir", "../dist",
        ]
        subprocess.run(
            command, cwd=source, env={**os.environ, "SOURCE_DATE_EPOCH": epoch}, check=True,
        )
        wheel, = distribution.glob("*.whl")
        smoke_test(wheel, version, source / "examples" / "discrete_rollout.py", work / "consumer")
        manifest = {
            "schema_version": 1,
            "package": "cffg",
            "version": version,
            "wheel_filename": wheel.name,
            "wheel_sha256": sha256(wheel),
            "source_sha": source_sha,
            "lock_sha256": sha256(source / "uv.lock"),
            "tag": args.tag or None,
            "build_command": f"SOURCE_DATE_EPOCH={epoch} {shlex.join(command)}",
            "python_version": python_version,
            "uv_version": uv_version,
            "build_backend": backend,
            "runner_image": f"{os.getenv('ImageOS', platform.system())}/{os.getenv('ImageVersion', platform.release())}",
            "runner_arch": platform.machine(),
            "github_run_id": run_id,
            "github_run_attempt": run_attempt,
        }
        args.output.mkdir(parents=True)
        shutil.copyfile(wheel, args.output / wheel.name)
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
        )
        print(f"Built and checked {wheel.name} from {source_sha} ({manifest['wheel_sha256']}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-sha", required=True)
    parser.add_argument("--source-sha", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--dev-series", default="")
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
