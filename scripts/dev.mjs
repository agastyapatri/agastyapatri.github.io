// npm run dev: the TikZ watcher and `hugo server` side by side. Ctrl-C stops both.
// Extra arguments go to hugo server, e.g. `npm run dev -- -D` to include drafts.
import { spawn, spawnSync } from "node:child_process";

// Render once before Hugo starts, so the first page load has every diagram. Failures are reported,
// but the server still starts so a broken diagram can be fixed while it runs.
spawnSync(process.execPath, ["scripts/tikz.mjs"], { stdio: "inherit" });

const procs = [
  spawn(process.execPath, ["scripts/tikz.mjs", "--watch"], { stdio: "inherit" }),
  spawn("hugo", ["server", ...process.argv.slice(2)], { stdio: "inherit" }),
];

let stopping = false;
function stop(code = 0) {
  if (stopping) return;
  stopping = true;
  for (const p of procs) if (p.exitCode === null) p.kill("SIGTERM");
  process.exitCode = code;
}
for (const p of procs) p.on("exit", (code) => stop(code ?? 0));
process.on("SIGINT", () => stop(0));
process.on("SIGTERM", () => stop(0));
