import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);

async function text(path) {
  return readFile(new URL(path, root), "utf8");
}

test("native deployment uses Next.js and no Docker runtime", async () => {
  const pkg = JSON.parse(await text("package.json"));
  assert.match(pkg.scripts.start, /next start/);
  assert.doesNotMatch(pkg.scripts.start, /docker|vinext/i);
  const deploy = await text("scripts/start-local.sh");
  assert.match(deploy, /\/mnt\/sda\/yuyue\/project/);
  assert.doesNotMatch(deploy, /docker compose/i);
  assert.match(deploy, /\.next\/BUILD_ID/);
  assert.match(deploy, /Web.*health/si);
  assert.match(deploy, /next\/dist\/bin\/next/);
});

test("startup and status scripts expose an immediately failed web process", async () => {
  const start = await text("scripts/start-local.sh");
  const status = await text("scripts/status-local.sh");
  assert.match(start, /exited during startup/);
  assert.match(start, /tail -n 60/);
  assert.match(status, /web health/);
  assert.match(status, /last log/);
});

test("backend defaults to SQLite and local storage", async () => {
  const config = await text("server/medflow/config.py");
  assert.match(config, /sqlite:\/\/\//);
  assert.match(config, /data\/storage/);
  assert.doesNotMatch(config, /postgresql\+|redis:\/\/|minio:9000/);
});

test("Next.js type checking ignores legacy Cloudflare/D1 template files", async () => {
  const tsconfig = JSON.parse(await text("tsconfig.json"));
  assert.ok(tsconfig.include.includes("app/**/*.tsx"));
  assert.ok(tsconfig.exclude.includes("worker"));
  assert.ok(tsconfig.exclude.includes("db"));
  assert.ok(tsconfig.exclude.includes("examples"));

  const dbIndex = await text("db/index.ts");
  assert.doesNotMatch(dbIndex, /from\s+["']cloudflare:workers["']/);
  assert.doesNotMatch(dbIndex, /drizzle-orm\/d1/);
});
