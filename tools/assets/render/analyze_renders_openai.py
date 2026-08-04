"""Analyze Isaac Sim asset renders with the OpenAI Responses API.

The API key is read from ``OPENAI_API_KEY`` and is never written to disk. The
script stores the model's report and usage metadata, but not request payloads or
base64-encoded images.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.common.paths import ASSET_MEDIA_ROOT  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask an OpenAI vision model to review Isaac RTX evidence.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ASSET_MEDIA_ROOT / "isaac" / "render_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ASSET_MEDIA_ROOT / "isaac" / "analysis",
    )
    parser.add_argument("--model", default="gpt-5.6")
    parser.add_argument(
        "--detail",
        choices=("low", "high", "original", "auto"),
        default="high",
    )
    parser.add_argument("--max-output-tokens", type=int, default=2600)
    parser.add_argument(
        "--asset",
        action="append",
        help="Analyze only this manifest asset; repeat to select multiple assets.",
    )
    args = parser.parse_args()
    if args.max_output_tokens <= 0:
        parser.error("--max-output-tokens must be positive")
    return args


def _data_url(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        raise ValueError(f"unsupported image type: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _prompt(asset: dict[str, object]) -> str:
    facts = json.dumps(asset["facts"], indent=2)
    view_names = ", ".join(str(view["name"]) for view in asset["views"])
    return f"""You are performing evidence-grounded QA of one 3D asset intended
for a public Physical AI training repository.

Asset: {asset["asset"]}
Views, in the same order as the attached images: {view_names}

Nonvisual USD facts measured by Isaac Sim (authoritative for schema/count claims):
{facts}

Write a concise engineering review in Markdown with these exact sections:
## Verdict
## Visible observations
## Materials and part readability
## Simulation-readiness interpretation
## Defects or uncertainties
## Recommended actions

Rules:
- Explicitly distinguish what is visible in the renders from what is established by the USD facts.
- Do not infer working joints, collision fidelity, mass, stability, or dynamics from appearance.
- Identify rendering defects, missing/flat materials, z-fighting, clipping,
  bad normals, scale ambiguity, or visually merged components when evidence supports them.
- Treat filenames and labels only as context, not proof of manufacturer or mechanical specifications.
- For simulation readiness, explain what the supplied counts support and what still requires dynamic testing.
- Rank recommended actions as P0, P1, or P2. Do not recommend cosmetic work
  unless it improves comprehension, dataset quality, or simulation review.
"""


def _extract_output_text(response: dict[str, object]) -> str:
    chunks: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if isinstance(content, dict) and content.get("type") == "output_text":
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    if not chunks:
        raise RuntimeError("OpenAI response contained no output_text")
    return "\n".join(chunks).strip()


def _request_analysis(
    *, asset: dict[str, object], api_key: str, model: str, detail: str, max_tokens: int
) -> tuple[str, dict[str, object]]:
    content: list[dict[str, object]] = [{"type": "input_text", "text": _prompt(asset)}]
    for view in asset["views"]:
        path = Path(str(view["image"]))
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        content.append(
            {
                "type": "input_image",
                "image_url": _data_url(path),
                "detail": detail,
            }
        )
    payload = {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": max_tokens,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API returned HTTP {error.code}: {body}") from error

    report = _extract_output_text(result)
    metadata = {
        "model": result.get("model", model),
        "status": result.get("status"),
        "usage": result.get("usage", {}),
        "image_detail": detail,
        "image_count": len(asset["views"]),
    }
    return report, metadata


def main() -> None:
    args = _parse_args()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    manifest = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    assets = manifest.get("assets", [])
    if args.asset:
        requested = set(args.asset)
        assets = [asset for asset in assets if asset.get("asset") in requested]
        missing = requested - {str(asset.get("asset")) for asset in assets}
        if missing:
            raise ValueError(f"assets not present in manifest: {sorted(missing)}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        name = str(asset["asset"])
        print(f"[openai-analysis] analyzing {name} with {args.model}", flush=True)
        report, metadata = _request_analysis(
            asset=asset,
            api_key=api_key,
            model=args.model,
            detail=args.detail,
            max_tokens=args.max_output_tokens,
        )
        report_path = output_dir / f"{name}.md"
        metadata_path = output_dir / f"{name}.json"
        report_path.write_text(report.rstrip() + "\n", encoding="utf-8")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    index_parts = [
        "# OpenAI vision review of Isaac Sim RTX evidence",
        "",
        "These reports combine rendered observations with separately measured USD facts. "
        "They are advisory and do not replace deterministic validation or dynamic tests.",
        "",
    ]
    for asset in manifest.get("assets", []):
        name = str(asset["asset"])
        report_path = output_dir / f"{name}.md"
        if report_path.is_file():
            index_parts.extend([f"## {name}", "", report_path.read_text(encoding="utf-8").strip(), ""])
    index_path = output_dir / "README.md"
    index_path.write_text("\n".join(index_parts).rstrip() + "\n", encoding="utf-8")
    print(f"[openai-analysis] wrote {index_path}", flush=True)


if __name__ == "__main__":
    main()
