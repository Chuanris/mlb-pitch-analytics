import { spawnSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const testFiles = [
  "dashboard/tests/mlb-pitch-analysis.test.mjs",
  "dashboard/tests/mlb-draft-board.test.mjs",
  "dashboard/tests/mlb-hitter-analysis.test.mjs",
  "dashboard/tests/dashboard-payload-budget.test.mjs",
  "dashboard/tests/snapshot-integrity.test.mjs",
];

const result = spawnSync(
  process.execPath,
  ["--test", ...testFiles],
  {
    cwd: repoRoot,
    stdio: "inherit",
  },
);

if (result.error) {
  throw result.error;
}

if (result.signal) {
  process.kill(process.pid, result.signal);
}

process.exitCode = result.status ?? 1;
