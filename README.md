# cloudcompare-mcp (cave / 3D survey fork)

Model Context Protocol (MCP) server for [CloudCompare](https://www.cloudcompare.org) — lets Claude (Desktop or Code) inspect and process point clouds and meshes in natural language.

Fork of [yufeioptimal/cloudcompare-mcp](https://github.com/yufeioptimal/cloudcompare-mcp) (MIT), fixed and tuned for enclosed 3D surveys such as caves, tunnels and hypogea.

## What changed from upstream (v0.2.0 → v0.3.0)

**Bugs fixed (CloudCompare command line)** — checked against CloudCompare's own `ccCommandLineCommands.cpp`:

| Tool | Upstream problem | Fix |
|------|------------------|-----|
| all | `mcp` 2.x removed the decorator API, so a fresh `uvx` install crashed at startup | pinned `mcp>=1.3,<2` |
| all | CloudCompare auto-saves after every step by default → stray timestamped files written next to your inputs | `-AUTO_SAVE OFF`, explicit save only |
| all | `-SAVE_CLOUDS FILE` splits on spaces → paths like `C:\Users\Mario Rossi\…` broke | file names are quoted |
| all | no global shift → precision loss with UTM / national-grid coordinates | `-O -GLOBAL_SHIFT AUTO` |
| all | silent mode prints nothing → no feedback | CloudCompare log (`-LOG_FILE`) returned to Claude; success checked on the written file |
| `compute_cloud_to_cloud_distances` | reference and compared clouds swapped (CC: 1st = compared, 2nd = reference); save failed with 2 clouds loaded | correct order, reference dropped before saving, optional `split_xyz` |
| `icp_registration` | model and data swapped (CC: 1st = data that moves, 2nd = fixed model); save failed with 2 clouds loaded | correct order, model dropped before saving, `min_error_diff`, `adjust_scale` |
| `compute_normals` | used `-COMPUTE_NORMALS`, which is only a load-time flag for structured scans — never computed anything | `-OCTREE_NORMALS <radius\|AUTO> -MODEL LS\|QUADRIC\|TRI`, optional orientation and MST re-orientation |
| `filter_by_scalar_field` | always filtered the active field (often none) | `scalar_field` option (`-SET_ACTIVE_SF`) |
| `get_cloudcompare_info` | called a non-existent `--version` flag | reads the log |
| `convert_format` | `.obj` silently written as PLY | unsupported extensions are rejected with a clear message |

**Native tools (no CloudCompare needed):**

- **3D density.** Upstream reported points / XY bounding-box area — meaningless for a cave, a shaft or any enclosed space. Now: median / mean / p95 **nearest-neighbour spacing** and **surface density** (pts/m² of wall, same definition as CloudCompare's), robust to subsampling.
- **Large files.** LAS/LAZ are streamed in chunks with random sampling, so multi-GB scans don't need to fit in memory. Point count and bounding box come from the header (exact).
- **Real intensity colouring** (upstream used Z as a "proxy").
- Plan + two elevations at true scale (equal aspect), CRS shown when the LAS has one.
- Blocking work runs off the MCP event loop; long CloudCompare jobs time out after 2 h (`CLOUDCOMPARE_TIMEOUT` in seconds).

## New in v0.4.0

- **`cut_ceiling`** — floor-relative ceiling cut. The plan is split into cells; each vertical column is split at empty gaps and segments alternate floor / ceiling (works with stacked galleries). Cells whose lowest surface is far above the neighbouring floor (occluded floor) are handled. Writes a `HeightAboveFloor` field. Returns a plan picture plus three check sections (kept / removed).
- **`extract_sections`** — cross-sections looking along the centerline (left side negative), true scale.
- **`register_scans`** — ICP by CloudCompare, but the transform is applied to the original points with laspy, so all LAS attributes survive; `scan_id` tells scans apart.
- **Fix:** multi-file CloudCompare commands (C2C, C2M, ICP, merge) now use one explicit global shift for every file. Before, CloudCompare could re-centre each LAS differently and compute in mismatched frames. ICP matrix is written next to the output, not next to the input.

## New in v0.4.1 — `register_scans` for real-world surveys

- `rotation`: `XYZ` (free ICP), `Z` (only rotation about the vertical, default — levelled TLS/SLAM), `NONE` (translation only). Georeferenced scans that are merely shifted, or scans with little overlap (< 20 %), need `NONE`: a free ICP slides along straight passages.
- `engine`: `cloudcompare` (CloudCompare `-ICP` with `-ROT`) or `native` (robust trimmed translation-only ICP, no CloudCompare needed).
- `mode`: `all_previous` (default — each scan aligned onto everything already aligned, best for networks of galleries), `chain`, `reference`.
- Safety check: a result that moves a scan more than `max_shift` (2 m) or rotates it more than `max_rotation_deg` (5°) is rejected and the scan left in place, with a warning.
- Contact statistics before/after for every scan (points within 15 cm of the model and their median gap).

v0.4.2: the merged file keeps the coordinate system of the reference scan (GeoTIFF keys / WKT copied without pyproj), and `register_scans` also writes `<output>_scansioni.geojson` (footprint of every scan with its correction and contact before/after, ready for QGIS) and `<output>_report.json`.

Note (Leros hospital tunnels): these phone scans had errors of tens of metres and ~90° in heading, so the small translation-only corrections first reported here were not a valid join. Small ICP corrections are only meaningful when the starting positions are already right; otherwise use `coarse` (scans that touch) or known points.

## New in v0.5.0 — automatic search in `register_scans`

`coarse: true` joins scans that physically touch but whose positions are wrong — typical of phone LiDAR (Scaniverse, Polycam) inside tunnels, where GPS and compass fail, or of TLS stations with no common frame. No starting position is needed:

1. every heading (step 5°) is tried; for each one the best XYZ offset comes from a 3D correlation of voxel occupancy (FFT);
2. the best candidates are refined with a trimmed ICP that rotates only about the vertical;
3. the result is accepted only if at least `min_fit` (default 20 %) of the scan lies within 10 cm of the model, and a warning is given when a clearly different position fits almost as well.

Only numpy/scipy are used (no new dependency). Scans must be levelled (Z up), which LiDAR phones and TLS provide.

Tested on three phone scans of an underground shelter (Elafina, Rhodes, 1.6 M points): the scans were 8–15 m (and up to 7.8 m in height) away from where they belong relative to each other. The search placed them with 67 % and 53 % of the points within 10 cm (median gap 4 cm), the same solution found by an independent FPFH/RANSAC registration (Open3D) to within 6–12 cm. About 2 minutes per scan.

When the scans do **not** touch (no overlap at all) no automatic method can join them: use known points (entrances, a verified survey plan) instead.

## Tools

| Tool | CloudCompare needed | Description |
|------|:---:|-------------|
| `read_cloud_metadata` | – | Point count, bbox, extent, 3D spacing & surface density, attributes |
| `visualize_cloud` | – | PNG with plan, two elevations and metadata panel, coloured by height / RGB / intensity |
| `get_cloudcompare_info` | ✓ | Check installation |
| `load_cloud_info` | ✓ | Open any CC-readable file (E57, BIN, PTX…) and return the log |
| `subsample` | ✓ | Random / spatial (min spacing) / octree |
| `compute_cloud_to_cloud_distances` | ✓ | C2C, e.g. survey vs re-survey |
| `compute_cloud_to_mesh_distances` | ✓ | C2M signed distances |
| `icp_registration` | ✓ | Align a cloud onto a fixed reference |
| `compute_normals` | ✓ | Octree normals (LS / quadric / triangulation) |
| `filter_by_scalar_field` | ✓ | Keep points within a value range of a chosen field |
| `statistical_outlier_removal` | ✓ | SOR noise filter |
| `merge_clouds` | ✓ | Merge several clouds |
| `convert_format` | ✓ | LAS/LAZ, PLY, PCD, XYZ/ASC/TXT, E57, BIN, VTK, SBF |
| `run_cloudcompare_command` | ✓ | Any CloudCompare command line (advanced) |
| `cut_ceiling` | – | **Scappellamento**: remove the vault relative to the local floor (sloping passages, multi-level caves), or plan slice at a height band (e.g. 1 m) |
| `extract_sections` | – | Vertical sections along a line or every N m perpendicular to a centerline (list or QGIS GeoJSON); LAS + CSV per section + GeoJSON traces + picture |
| `register_scans` | ✓ (ICP) | Join several scans: automatic search (`coarse`) or ICP chain/reference alignment, transform applied to original LAS points, merged file with `scan_id`, GeoJSON for QGIS |

All CloudCompare tools work on files in batch (CloudCompare's command-line mode). They do not drive an open CloudCompare window.

## Install

Requirements: Python ≥ 3.10, [uv](https://docs.astral.sh/uv/) (recommended), CloudCompare ≥ 2.12 for the CloudCompare tools.

### Claude Desktop

Settings → Developer → Edit config, then add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "cloudcompare": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Stratos915/cloudcompare-mcp", "cloudcompare-mcp"]
    }
  }
}
```

Restart Claude Desktop. If CloudCompare is not in a standard location, add:

```json
      "env": { "CLOUDCOMPARE_PATH": "C:\\Program Files\\CloudCompare\\CloudCompare.exe" }
```

On macOS Claude Desktop may not see `uvx` on its PATH; use the full path (`which uvx`, e.g. `/Users/you/.local/bin/uvx`).

### Claude Code

```bash
claude mcp add cloudcompare -- uvx --from git+https://github.com/Stratos915/cloudcompare-mcp cloudcompare-mcp
```

### CloudCompare search order

1. `CLOUDCOMPARE_PATH`
2. `cloudcompare` / `CloudCompare` on PATH
3. Windows `C:\Program Files\CloudCompare\CloudCompare.exe` · macOS `/Applications/CloudCompare.app/Contents/MacOS/CloudCompare` · Linux `/usr/bin/cloudcompare`, `/snap/bin/cloudcompare`

## Examples

- "Show me `D:\Rilievi\grotta.laz` coloured by intensity and tell me the point spacing."
- "Subsample it to 2 cm and remove noise with SOR, save as `grotta_2cm.laz`."
- "Compare the 2026 survey with the 2024 one (reference) and keep only points that moved more than 5 cm."

## Testing status

Tested on macOS (Apple Silicon) with CloudCompare 2.14 on a real TLS cave survey (555k points, UTM coordinates): SOR, spatial subsampling, global shift, ceiling cut and sections. `register_scans` transform and merge are verified against a known misalignment (error < 0.2 mm); the ICP step uses CloudCompare's own `-ICP`. Native density statistics are checked on synthetic tunnels.

## License

MIT — original work © yufeioptimal; modifications © Stratos915.
