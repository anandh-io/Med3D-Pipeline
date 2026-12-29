# Med3D Pipeline

Med3D Pipeline is the Slicer module for the CT segmentation and 3D-modeling
pipeline. The Python file in this folder is a small local Slicer loader; the
main UI and processing source are supplied by the configured HTTPS API.

## Architecture

There are two runtime parts:

1. **Local loader (`Med3DPipeline.py`)** creates the Slicer panel, reads the
   selected CT, downloads the current UI, validates returned artifacts, and
   executes the generated script inside the local Slicer process.
2. **Pipeline API** validates configuration and returns the current UI or a
   self-contained processing artifact assembled from `solidbody_pipeline`.

CT volumes, segmentations, TotalSegmentator/MOOSE execution, temporary files,
and the resulting MRML scene remain on the workstation. The API supplies code
and configuration; normal processing does not upload the CT volume.

## Local parallel processing

The pipeline uses up to two local TotalSegmentator workers for the general,
craniofacial, head and neck vessel, and gland tasks. They share the current
run's CT export. Each job has a fresh output folder. Slicer validates geometry
and labels and imports results in the original order. MOOSE and the optional
brainstem task run separately. Final voxel priority and ownership stay serial.

Two workers require CUDA, TotalSegmentator 2.18.0, and enough CPU capacity.
Without CUDA, the pipeline requests CPU inference and runs one model task
at a time. The separate MOOSE process also selects CPU when CUDA is absent.
If a parallel task reports GPU memory exhaustion, the other task can finish.
The pipeline keeps completed results for this run, discards partial outputs
and retries unfinished jobs one at a time. Other model errors remain visible.

On a 24-core workstation, Med3D budgets 20 CPU threads for the work it
schedules. Smaller machines use lower limits. The maximums per stage are
8 for resampling, 4 for file saving, 8 for independent air slices and label
masks, and 6 for independent cleanup operations. A single multilabel output
is a single file. The underlying libraries can use fewer workers or start
their own internal threads. The budget is not a system-wide OS thread limit.

With TotalSegmentator 2.18.0 and nnUNet 2.8.1, each worker can retain up
to 3 GiB of CPU model tensors when memory allows. No CT predictions carry
over to another run. Workers stop on cancellation, Slicer exit or five
minutes of inactivity. Look for the worker process IDs in the Slicer log.

To troubleshoot, set one of these environment variables before starting Slicer.

- `MED3D_GPU_WORKERS=1` runs tasks serially with a persistent worker.
- `MED3D_TS_WORKER=0` uses the original one-process-per-task CLI path.

## What it does

- Selects a CT volume and processing workflow.
- Requests a validated pipeline configuration from the API.
- Runs the generated processing script locally in Slicer.
- Imports the selected body, bone, tissue, air, and other segments.
- Preserves protected/manual results according to the task rules.

Generated segments use a stable high-contrast dark palette grouped by anatomy
(bone, airway, lung, vascular, gland, and craniofacial families). Colors are
display metadata only and do not change training IDs, voxel masks, or model
results. New runs apply the palette to all final segments, including individual
vertebrae, ribs, and costal cartilage.

## Runtime flow

When the module opens, the loader requests `GET /ui` and executes the returned
UI source in Slicer. The UI reads available CT nodes and shows the controls. A
small `GET /version` request supplies the API/build status.

When **Apply** is pressed:

1. The selected workflow, target grid, speed, body mode, and tasks are
   serialized as JSON.
2. The loader posts that JSON to `POST /pipeline`.
3. The API validates the values and returns a configuration-specific artifact
   with a schema version and identity/hash.
4. Slicer verifies and executes that artifact locally against the selected CT.
5. The pipeline creates or updates the selected SolidBody segments and updates
   Slicer's display.

Progress, cancellation, and scene import are local Slicer operations. Closing a
progress dialog requests cancellation; a native model process may finish its
current operation before it can stop safely.

## Main API routes

| Route | Purpose |
| --- | --- |
| `GET /version` | Build/schema fingerprint used by the loader. |
| `GET /ui` | Current Med3D Pipeline panel source. |
| `POST /pipeline` | Validates settings and returns a local artifact. |
| `GET /ct-enhancement` | Optional CT enhancement script. |
| `GET /extension/download` | Password-protected extension ZIP. |
| `GET /module.py`, `GET /install.py` | Dynamic loader and installer sources. |

The API should be deployed over HTTPS. A UI change can be picked up with the
module Reload action. A changed loader, icon, or API base URL requires a new
download/reinstallation.

## Installation

1. Extract the extension ZIP into a permanent folder.
2. Add the folder containing `Med3DPipeline.py` to Slicer's Additional Module
   Paths (`Edit > Application Settings > Modules`).
3. Remove older duplicate Med3D Pipeline paths and restart Slicer.

The parent `extension/README.md` contains full installation and download
authentication instructions. The bundled installer can also be run from the
Slicer Python console with `runpy.run_path(...)`.

## Configuration and security

The server's `MED3DPIPELINE_PUBLIC_URL` controls the HTTPS base URL embedded in
new loaders and installers. `SOLIDBODY_API_TOKEN` protects downloads and
authenticated configuration routes. No API key is stored in this extension.

Keep API keys, MongoDB credentials, patient data, and generated scene files out
of source control. Use Slicer 5.12 or later, internet access to the trusted
API, and the local Slicer/TotalSegmentator dependencies required by the chosen
workflow.

## Troubleshooting

- **Old UI appears:** remove duplicate module paths and check
  `slicer.util.modulePath("Med3DPipeline")`.
- **Download authentication fails:** use the administrator-provided username
  and API key as the browser password.
- **Pipeline unavailable:** check the API `/health`/`/version` response and
  confirm the Render environment variables are configured.
- **Model dependencies missing:** the loader does not install Slicer,
  TotalSegmentator models, or inference dependencies.
