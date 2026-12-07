/* Shared live-telemetry refresh interval.
 * A Settings control will plug into TELEMETRY_POLL_MS in a later build.
 * Cluster and history polls run at 2× because those calls go over the network
 * or return a larger payload.
 */
export const TELEMETRY_POLL_MS = 1000;
export const TELEMETRY_CLUSTER_POLL_MS = TELEMETRY_POLL_MS * 2;
export const TELEMETRY_HISTORY_POLL_MS = TELEMETRY_POLL_MS * 2;
export const RUNTIME_SYNC_ACTIVE_MS = TELEMETRY_POLL_MS;
export const RUNTIME_SYNC_IDLE_MS = TELEMETRY_POLL_MS * 2;
export const SERVER_STATS_POLL_MS = TELEMETRY_POLL_MS * 2;
