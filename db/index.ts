/**
 * Legacy frontend database shim.
 *
 * VesselTwin AI local deployment does NOT use Cloudflare D1. Persistent data
 * is owned by the FastAPI backend and stored in SQLite under
 * /mnt/sda/yuyue/project/data/vesseltwin.db.
 *
 * Keep this module Cloudflare-free so tooling can scan the repository without
 * requiring `cloudflare:workers` types. Frontend code should call the backend
 * HTTP API instead of importing this module.
 */
export function getDb(): never {
  throw new Error(
    "Frontend D1 access is disabled in the native local deployment. Use the FastAPI backend API; SQLite is managed by /mnt/sda/yuyue/project/server."
  );
}
