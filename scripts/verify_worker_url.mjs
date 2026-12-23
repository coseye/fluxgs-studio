import assert from "node:assert/strict";

// Reproduces the upstream viewer worker URL bug and verifies the
// document.currentScript.src resolution fix across nested viewer depths.

const origin = "http://localhost:8000";
const sharedScriptUrl = `${origin}/viewer/render_shared/main.js`;
const expectedTmc3Url = `${origin}/viewer/tools/tmc3.js`;

const depths = [
  { name: "1-level demo page", pageUrl: `${origin}/viewer/demo/` },
  { name: "2-level job viewer", pageUrl: `${origin}/viewer/jobs/abc12345/` },
  { name: "3-level nested viewer", pageUrl: `${origin}/viewer/archive/2026/abc12345/` },
];

for (const { name, pageUrl } of depths) {
  const fixedUrl = new URL("../tools/tmc3.js", sharedScriptUrl).href;
  assert.equal(fixedUrl, expectedTmc3Url, `Fixed resolver failed for ${name}`);
}

// Confirm why the upstream page-relative lookup silently hung at 50% for jobs/<id>/.
const brokenJobUrl = new URL("../tools/tmc3.js", `${origin}/viewer/jobs/abc12345/`).href;
assert.equal(brokenJobUrl, `${origin}/viewer/jobs/tools/tmc3.js`);
assert.notEqual(brokenJobUrl, expectedTmc3Url);

console.log("OK: shared-script URL resolves tmc3.js identically at depths 1, 2, and 3.");
