"""Send a checked wheel and manifest to the tailnet package index."""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen


TAILNET_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+ts\.net")


def upload_token(audience):
    request_url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    join = "&" if "?" in request_url else "?"
    request = Request(
        request_url + join + urlencode({"audience": audience}),
        headers={"Authorization": f"Bearer {os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}"},
    )
    with urlopen(request, timeout=15) as response:
        token = json.load(response)["value"]
    print(f"::add-mask::{token}", flush=True)
    # This checks the claim for diagnostics. The publisher verifies the signature.
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    if claims.get("job_workflow_ref") != os.environ["GITHUB_WORKFLOW_REF"]:
        raise SystemExit("GitHub's job_workflow_ref does not match this workflow. Check the publisher policy.")
    if claims.get("aud") != audience:
        raise SystemExit("GitHub's OIDC audience does not match the publisher endpoint.")
    return token


def upload(endpoint, token, wheel, manifest):
    with tempfile.TemporaryDirectory(prefix="cffg-publish-") as directory:
        response = Path(directory) / "response.json"
        result = subprocess.run(
            [
                "curl", "--disable", "--silent", "--show-error",
                "--connect-timeout", "15", "--max-time", "120",
                "--header", "@-", "--form", f"wheel=@{wheel}",
                "--form", f"manifest=@{manifest};type=application/json",
                "--output", str(response), "--write-out", "%{http_code}", endpoint,
            ],
            input=f"Authorization: Bearer {token}\n",
            text=True, stdout=subprocess.PIPE, check=True,
        )
        status = result.stdout
        if status not in {"200", "201"}:
            message = response.read_text(encoding="utf-8", errors="replace")[:1000].strip()
            raise SystemExit(f"Wheel publication failed (HTTP {status}): {message}")
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("host")
    args = parser.parse_args()
    if len(args.host) > 253 or not TAILNET_HOST.fullmatch(args.host):
        raise SystemExit("CFFG_PYPI_HOST must be the package index's tailnet DNS name.")
    manifest_path = args.directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wheel = args.directory / manifest["wheel_filename"]
    if wheel.parent != args.directory or not wheel.is_file() or wheel.is_symlink():
        raise SystemExit("The manifest must name a wheel file in the release directory.")
    audience = f"https://{args.host}:8443"
    status = upload(f"{audience}/v1/publish", upload_token(audience), wheel, manifest_path)
    pin = f"cffg=={manifest['version']}"
    print(f"Published {pin} to the tailnet index (HTTP {status}).")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write(
            f"## CFFG wheel published\n\n"
            f"- Pin: `{pin}`\n"
            f"- Source: `{manifest['source_sha']}`\n"
            f"- Wheel SHA-256: `{manifest['wheel_sha256']}`\n"
        )


if __name__ == "__main__":
    main()
