#!/usr/bin/env python3
"""Apply idempotent FLUXGS PATCH fixes to upstream flux-gs-project viewer JS.

Fixes in render_shared/main.js:
1. Capture document.currentScript.src synchronously at script top so relative
   asset lookups remain valid after the first await.
2. Use credentials: "same-origin" (and forward optional ?token= Bearer header)
   so fetches work behind cookie/token-authenticated reverse proxies.
3. Resolve ../tools/tmc3.js against _FLUXGS_SHARED_SCRIPT_URL instead of
   window.location.href so nested job viewers (/viewer/jobs/<id>/) do not 404.
4. Surface worker importScripts(TMC3_URL) failures back to the UI instead of
   hanging silently at "Decomposing model 50%".
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SCRIPT_URL_HEADER = """\
// FLUXGS PATCH: capture this script's own URL synchronously (document.currentScript is
// null after the first await). Used to resolve ../tools/ relative to the shared script
// location, so viewer pages work at any depth (e.g. /viewer/jobs/<id>/).
const _FLUXGS_SHARED_SCRIPT_URL = (
    typeof document !== "undefined" && document.currentScript && document.currentScript.src
) ? document.currentScript.src : window.location.href;
"""

WORKER_ERROR_POST = """\
        // FLUXGS PATCH: surface the failure to the page instead of hanging silently
        // at "Decomposing model 50%" forever.
        try {
            postMessage({ error: "Failed to load TMC3 decoder: " + (e && e.message ? e.message : e) });
        } catch (err2) {}"""

WORKER_ERROR_HANDLER = """\
        if (e.data.error) {
            // FLUXGS PATCH: visible error instead of silent hang
            const sp = document.getElementById("spinner");
            if (sp) sp.style.display = "none";
            const msg = document.getElementById("message");
            if (msg) msg.innerText = "Viewer error: " + e.data.error;
            if (progressPanel) progressPanel.style.display = "block";
            showProgress(100, "Error");
            return;
        } else """


def patch_viewer_main(main_js_path: Path) -> list[str]:
    if not main_js_path.exists():
        raise FileNotFoundError(f"Missing {main_js_path}")

    text = main_js_path.read_text()
    applied: list[str] = []

    # 1. Capture shared script URL synchronously at top of file.
    if "_FLUXGS_SHARED_SCRIPT_URL" not in text:
        text = SCRIPT_URL_HEADER + "\n" + text
        applied.append("script_url_capture")

    # 2. Same-origin credentials + optional token query forwarding for reverse proxies.
    if 'credentials: "omit"' in text:
        text = text.replace('credentials: "omit"', 'credentials: "same-origin"')
        applied.append("credentials_same_origin")

    if 'const token = params.get("token");' not in text:
        fetch_pattern = re.compile(
            r'(const req = await fetch\(url,\s*\{[\s\S]*?credentials:\s*"same-origin",)'
        )
        new_text, count = fetch_pattern.subn(
            'const token = params.get("token");\n'
            '    if (token) url.searchParams.set("token", token);\n'
            '    \\1\n'
            '        ...(token ? { headers: { Authorization: `Bearer ${token}` } } : {}),',
            text,
            count=1,
        )
        if count:
            text = new_text
            applied.append("token_forwarding")

    # 3. Resolve ../tools/tmc3.js against _FLUXGS_SHARED_SCRIPT_URL.
    tmc3_pattern = re.compile(
        r'new URL\(\s*["\']\.\./tools/tmc3\.js["\']\s*,\s*(?:window\.)?location\.href\s*\)'
    )
    new_text, count = tmc3_pattern.subn(
        'new URL("../tools/tmc3.js", _FLUXGS_SHARED_SCRIPT_URL)',
        text,
    )
    if count:
        text = new_text
        applied.append("tmc3_script_relative_url")

    # 4a. Post worker importScripts errors to the page instead of swallowing them.
    if "Failed to load TMC3 decoder:" not in text:
        catch_pattern = re.compile(
            r'(catch\s*\(\s*e\s*\)\s*\{\s*console\.error\("Failed to load TMC3",\s*e\);)'
        )
        new_text, count = catch_pattern.subn(r"\1\n" + WORKER_ERROR_POST, text, count=1)
        if count:
            text = new_text
            applied.append("worker_error_post")

    # 4b. Handle e.data.error in worker.onmessage.
    if "if (e.data.error)" not in text:
        onmessage_pattern = re.compile(
            r"(worker\.onmessage\s*=\s*\(e\)\s*=>\s*\{\s*)(if\s*\(e\.data\.progress\))"
        )
        new_text, count = onmessage_pattern.subn(
            r"\1" + WORKER_ERROR_HANDLER + r"\2",
            text,
            count=1,
        )
        if count:
            text = new_text
            applied.append("worker_error_handler")

    if applied:
        main_js_path.write_text(text)
    return applied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viewer-dir",
        type=Path,
        required=True,
        help="Path to the cloned xiaobiaodu/flux-gs-project repository",
    )
    args = parser.parse_args()
    applied = patch_viewer_main(args.viewer_dir.resolve() / "render_shared" / "main.js")
    if applied:
        print("Applied viewer patches:", ", ".join(applied))
    else:
        print("Viewer patches already applied (no changes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
