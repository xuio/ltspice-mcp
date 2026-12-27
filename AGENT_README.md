# LTspice MCP Agent Playbook

Operational guide for agents using this repository's MCP server on macOS.

This guide is also available through MCP:
- Resource: `docs://agent-readme`
- Tool: `readAgentGuide`

## 1) Fast Path

From repo root:

```bash
./scripts/ltspice_mcp_daemon.sh status
./scripts/ltspice_mcp_daemon.sh restart
./scripts/ltspice_mcp_daemon.sh logs --lines 200
```

Then use MCP endpoint:
- `http://127.0.0.1:8765/mcp`

HTTP compatibility defaults:
- `json_response = true`
- `stateless_http = true`

These defaults avoid sticky-session issues in some MCP clients.

## 2) Required Permission Checks

Run once or whenever captures fail:

```bash
./scripts/ltspice_mcp_daemon.sh trigger-initial-permissions
./scripts/ltspice_mcp_daemon.sh check-accessibility
```

Granular permission helpers:

```bash
./scripts/ltspice_mcp_daemon.sh trigger-screen-recording-permission
./scripts/ltspice_mcp_daemon.sh trigger-accessibility-permission
```

## 3) Core MCP Workflow

1. `getLtspiceStatus` to validate executable/workdir/defaults.
2. Create/load/simulate:
   - `createSchematic*` or `loadCircuit` / `loadNetlistFromFile`
   - `simulateNetlist*` / `simulateSchematicFile`
3. Inspect results:
   - `getPlotNames`, `getVectorsInfo`, `getVectorData`
   - `getBandwidth`, `getGainPhaseMargin`, `getRiseFallTime`, `getSettlingTime`
   - `parseMeasResults`, `runVerificationPlan` (`all_of`/`any_of`, tolerance fields)
   - `runSweepStudy`
4. Render visuals:
   - `renderLtspiceSchematicImage`
   - `renderLtspicePlotImage` or `renderLtspicePlotPresetImage`
5. For long simulations:
   - `queueSimulationJob`, `listJobs`, `jobStatus`, `cancelJob`
   - use `priority` (lower first) and `max_retries` for queue policy
   - use `listJobHistory` for retained terminal jobs across restarts
6. For schematic cleanup:
   - `inspectSchematicVisualQuality`, `autoCleanSchematicLayout`
   - `lintSchematic(strict_style=true, ...)` for style gating
7. For one-shot flows:
   - `generateVerifyAndCleanCircuit`

### Screen many designs and verify one in LTspice

For independent candidate netlists, the optional [FastSpice](https://github.com/xuio/fastspice)
Python package can simulate the batch locally. Use LTspice MCP to check the selected
design in LTspice. This workflow leaves the MCP server and its dependencies unchanged.

1. In a separate environment with the FastSpice wheel, run the
   [filter or converter search](https://github.com/xuio/fastspice/tree/a74f17aae9c8242fa3b1262e1b8ac40d1becbe08/examples/design-search).
   Keep the output directory including `summary.json` and `best.net`.
2. Call `simulateNetlistFile` with `netlist_path` set to the absolute path of
   `best.net` and `show_ui=false`. Check the status, staging warnings and
   `auto_convergence_retry` before comparing measurements.
3. Pass the returned `run_id` to `parseMeasResults`. Report failed measurements
   separately. Compare the same units, models, and time windows. For AC magnitudes
   in dB, convert to linear voltage gain with `10 ** (dB / 20)`.
4. Keep both results. Investigate discrepancies before accepting a circuit.

Example agent request:

> Run the FastSpice buck converter search with two workers. Verify the winning
> netlist in LTspice. Check mean output within 5 V ±50 mV and peak-to-peak
> ripple below 50 mV over 2.8–3.0 ms. Show both sets of measurements and
> identify any changes made by convergence retries.

## 4) Screenshot and Window Behavior

Rendering uses LTspice + ScreenCaptureKit direct-window capture.

Expected successful capture indicators:
- `capture_backend == "screencapturekit"`
- `close_event.closed == true`
- `close_event.post_verify.verified_closed == true` (when verification is available)

If you pass `render_session_id`, window auto-close is skipped until:
- `endLtspiceRenderSession(render_session_id)`

## 5) Recommended Debug Sequence

1. Check daemon:
   - `tailDaemonLog`
   - `getRecentErrors`
   - `daemonDoctor`
2. Check capture health:
   - `getCaptureHealth`
3. Retry permission flow if needed.
4. Re-run one minimal render call.
5. Confirm close verification fields in `close_event`.

## 6) Common Failure Modes

### A) MCP connection failures

Use:

```bash
./scripts/ltspice_mcp_daemon.sh status
./scripts/ltspice_mcp_daemon.sh logs --lines 200
./scripts/ltspice_mcp_daemon.sh restart
```

### B) Permission denials

Run:

```bash
./scripts/ltspice_mcp_daemon.sh trigger-screen-recording-permission
./scripts/ltspice_mcp_daemon.sh trigger-accessibility-permission
./scripts/ltspice_mcp_daemon.sh check-accessibility
```

### C) Convergence failures

Simulation tools now perform one automatic convergence retry with `.options`.
Inspect response field:
- `auto_convergence_retry`

## 7) MCP Tools for Agent Guidance

- `readAgentGuide`: reads this file with:
  - section selection (index/title),
  - optional text search,
  - heading index output.
- `docs://agent-readme`: full markdown resource.

## 8) Client Notes

- URL-capable MCP clients can use `http://127.0.0.1:8765/mcp` directly.
- Claude Desktop typically works best with `mcp-remote`.
- If a client has session-related timeouts, force compatibility mode with:
  - `LTSPICE_MCP_JSON_RESPONSE=1`
  - `LTSPICE_MCP_STATELESS_HTTP=1`

## 9) Helper Binary Identity

macOS permissions are tied to executable path/signature.

Keep helper paths stable:
- `~/Library/Application Support/ltspice-mcp/bin/ltspice-sck-helper`
- `~/Library/Application Support/ltspice-mcp/bin/ltspice-ax-close-helper`
