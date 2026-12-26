# Prototype validation and remaining evidence

The local prototype includes failure handling and downloadable session measurements.
This is an implementation milestone, not evidence of reliable independent street navigation.

## What the application now does

- Rejects unmapped straight-line routes and fabricated lateral detours.
- Excludes confirmed blocked edges in every routing mode, including Shortest.
- Pauses directions when no mapped detour can be established. Retry by selecting a
  route mode or starting the destination again after conditions or connectivity improve.
- Marks fallback walking directions as **safety not assessed**. Missing risk scores
  are represented as `null`, not invented percentages.
- Enforces the browser route's 30%/60% distance budget when the baseline has no
  confirmed physical blockage. A blockage can require exceeding that budget.
- Requires a GPS fix no older than 15 seconds and reported accuracy of 30 m or
  better for live guidance. Manual origins require **Simulate walk**. These are
  prototype gating thresholds, not validated sidewalk positioning accuracy.
- Suppresses steering and the AR path during a navigation pause. Obstacle
  perception operates separately and can continue during a GPS pause.
- Prevents uncertain live positions from geotagging camera hazards.
- Disables obstacle AI and clears stale obstacle overlays/taps on an inference
  error (or after a mobile browser low-memory tab reload) while keeping the
  camera, AR route and map active. Toggle **AI off / Obstacle AI** to retry.
- Applies mobile browser memory safeguards automatically on phones: disables the
  background monocular depth worker, uses only the quantized `q8` object detector
  without ONNX CPU arena retention, requests `640×480` camera video (`384 px`
  inference capture) and spaces browser inferences to ~1 second.
- Keeps the dark dashboard visible (`Current guidance` and `Your destination` on
  the left; live `Camera preview` directly above the `Satellite route map` on
  the right) when starting the camera or selecting a destination, without
  switching into a full-screen takeover view.
- Keeps desk-object detection disabled by default.

## Reproduce the software checks

From the project root in PowerShell:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'
Get-ChildItem tests/test_*.cjs | ForEach-Object {
    node $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "Failed: $($_.Name)" }
}
.venv\Scripts\python.exe scripts/evaluate_safe_routing.py --pairs 60 --out runs/prototype_reliability_benchmark.json
```

The default routing benchmark uses a **synthetic grid** and **scripted hazard
injections**. The JSON includes that context. Its risk scores describe the
algorithm's map-attribute scoring, not observed pedestrian safety outcomes.

## Desk demonstration

1. Launch `run_web.bat` and open its local URL.
2. Set a manual origin or use RUPP, then enable **Simulate walk** under location
   and demo settings. Search for a destination within 3 km and select it.
3. Compare Shortest and Safe Balanced. Confirm that the route, distance and
   estimated risk comparison update.
   Starting the camera or selecting a destination opens the split navigation view
   immediately (showing a route-loading state until the walking route resolves):
   the real camera with AR guidance above, and satellite map navigation below.
   Camera access is requested when needed; a clear placeholder is shown if access
   is unavailable. No simulated camera scene is substituted in this view.
   Large turn instructions overlay the camera; the map shows a purple route and an arrival
   panel with Exit. The side buttons recenter, show the entire route, mute only
   navigation speech, switch satellite/street layers, and repeat the instruction.
   The bottom-left arrow returns to the controls while navigation continues;
   **Open navigation map** returns to the map. Exit stops navigation.
   Camera controls let the user start/stop the camera, toggle **AI on/off**
   without closing the camera, or switch the camera. **Stop all** stops
   both camera and navigation. Returning to the dashboard keeps navigation active.
   "Then" appears only when a second maneuver is supplied by the route engine.
4. Start the camera. Use desk-object detection only when demonstrating with
   desktop objects; it does not validate outdoor hazard detection.
5. Test Stop all and Repeat guidance. Confirm that Stop all releases the camera
   and stops route updates and audio.
6. Disconnect the navigation service or revoke GPS access. Confirm that old
   steering cues and the AR path do not remain active after the pause appears.

The satellite layer uses [Esri World Imagery](https://doc.arcgis.com/en/data-appliance/2025/maps/world-imagery.htm)
with provider attribution displayed on the map. It falls back to the street map
if imagery tiles fail repeatedly. This is a north-up 2D map, not a tilted 3D view.

`scripts/review_navigation_ui.cjs` provides an optional browser integration check
against an isolated Edge instance with remote debugging on local port 9223 and
the development server on port 8080. It requests no sensor permissions, uses
fixture navigation responses and an explicitly labeled synthetic test video stream,
and saves portrait, paused and landscape screenshots
under `runs/navigation-review`. It checks layout and interactions, not actual route
feasibility or GPS performance.

## Collect phone measurements

Serve the app over HTTPS using `run_public_https.bat` for phone sensor access.
The Python server version and static browser version use different inference
pipelines; evaluate and report them separately.

Under **Audio & feedback → Technical details**, select **Download session
measurements** after each trial. The report contains frame timing samples,
capture-to-result p50/p95, inference timing, alert/reroute flags and navigation
pause events. It stays in memory until downloaded and contains no camera images,
GPS coordinates or destination names. Reload the page to begin a new report.

Capture-to-result timing includes JPEG encoding, request time, inference and JSON
parsing. It excludes audio playback and must not be reported as camera-to-spoken-
warning latency. Sample retention is capped at 10,000 frames; reports disclose
the total frame count and discarded samples.

Use `docs/field_trial_template.csv` to record observed outcomes alongside reports.
For each target phone, test startup and a sustained session, including sunlight,
shade, motion blur, poor connectivity, denied permissions and interrupted camera
access. Record phone temperature observations and battery change manually.

## Evidence still required

- A labeled, held-out Cambodian street dataset and per-class recall/precision,
  especially for potholes and open drains. Current browser detectors are general
  COCO models and do not establish those capabilities.
- Distance-estimation error against measured distances with the actual camera
  height, tilt and smart-glasses mounting.
- Observed route feasibility, correct blockage-to-street association, detour
  success, missed hazards and false warnings on local routes.
- Measured speech onset delay and Khmer recognition/intelligibility with intended
  users. Automated software checks do not establish usability.
- Sustained target-phone latency, battery and thermal measurements.

Begin controlled walking trials with a sighted observer able to stop the trial.
Do not use prototype directions as the sole basis for entering traffic or
crossing an unverified gap. The proposed LLM scene Q&A remains a separate,
unimplemented research component.
