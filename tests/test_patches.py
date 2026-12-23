from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_apply_flux_gs_patches_and_idempotency(tmp_path: Path):
    mod = _load_module("apply_flux_gs_patches", REPO_ROOT / "patches" / "apply_flux_gs_patches.py")
    fg = tmp_path / "Flux-GS"
    (fg / "utils").mkdir(parents=True)
    gpcc = fg / "utils" / "gpcc_utils.py"
    gpcc.write_text(
        "enc_cmd = '--positionQuantisationEnabled=1--intra_pred_max_node_size_log2=3 "
        "--inferredDirectCodingMode=3'\n"
    )
    sub = fg / "submodules" / "simple-knn"
    sub.mkdir(parents=True)
    cu_needs = sub / "needs_stdint.cu"
    cu_needs.write_text("void f(uint32_t x) {}\n")
    cu_has = sub / "has_stdint.cu"
    cu_has.write_text("#include <cstdint>\nvoid g(uint32_t x) {}\n")
    cu_plain = sub / "plain.cu"
    cu_plain.write_text("void h(float x) {}\n")

    gpcc_changed, files = mod.apply_patches(fg)
    assert gpcc_changed is True
    assert files == [cu_needs]
    patched_gpcc = gpcc.read_text()
    assert "--positionQuantisationEnabled=1 --intra_pred_max_node_size_log2=3" in patched_gpcc
    assert "--inferredDirectCodingMode=0" in patched_gpcc
    assert cu_needs.read_text().startswith("#include <cstdint>\n")
    assert cu_has.read_text().count("#include <cstdint>") == 1
    assert "#include <cstdint>" not in cu_plain.read_text()

    # Second run is a clean no-op
    gpcc_changed_2, files_2 = mod.apply_patches(fg)
    assert gpcc_changed_2 is False
    assert files_2 == []


def test_apply_viewer_patches_and_idempotency(tmp_path: Path):
    mod = _load_module("apply_viewer_patches", REPO_ROOT / "patches" / "apply_viewer_patches.py")
    main_js = tmp_path / "render_shared" / "main.js"
    main_js.parent.mkdir(parents=True)
    main_js.write_text(
        """
try {
    importScripts(TMC3_URL);
} catch (e) {
    console.error("Failed to load TMC3", e);
}
async function main() {
    const params = new URLSearchParams(location.search);
    const req = await fetch(url, {
        mode: "cors",
        credentials: "omit",
    });
    const tmc3Path = new URL("../tools/tmc3.js", window.location.href).href;
    worker.onmessage = (e) => {
        if (e.data.progress) {
            showProgress(e.data.progress.percent);
        }
    };
}
"""
    )

    applied = mod.patch_viewer_main(main_js)
    assert set(applied) == {
        "script_url_capture",
        "credentials_same_origin",
        "token_forwarding",
        "tmc3_script_relative_url",
        "worker_error_post",
        "worker_error_handler",
    }
    text = main_js.read_text()
    assert "_FLUXGS_SHARED_SCRIPT_URL" in text
    assert 'credentials: "same-origin"' in text
    assert "Authorization: `Bearer ${token}`" in text
    assert 'new URL("../tools/tmc3.js", _FLUXGS_SHARED_SCRIPT_URL).href' in text
    assert "Failed to load TMC3 decoder:" in text
    assert "if (e.data.error)" in text

    # Second run is a clean no-op
    assert mod.patch_viewer_main(main_js) == []


def test_verify_worker_url_node_script():
    node = shutil.which("node")
    assert node is not None, "node is expected for worker URL verification"
    proc = subprocess.run(
        [node, str(REPO_ROOT / "scripts" / "verify_worker_url.mjs")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK:" in proc.stdout
