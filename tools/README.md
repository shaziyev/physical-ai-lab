# Tools

Repository commands are grouped by the thing they operate on. Run commands
from the repository root; use dashed option names in new scripts and docs.
Underscored aliases remain accepted where older automation used them.

Generated recordings, renders, metrics, and draft GIFs default to the ignored
`artifacts/` tree. A command writes tracked assets only when its help documents
an explicit acknowledgement such as `--publish`, `--in-place`, or `--write`.

## Runtime tiers

| Runtime | Install or launcher | Commands |
|---|---|---|
| Ordinary Python | `python -m pip install -r requirements-test.txt` | Dataset inspection and inspection-sample extraction. |
| Asset-tool Python | `python -m pip install -r requirements-tools.txt` | GIF composition, CPU previews, and portable OpenUSD checks. |
| OpenUSD / Isaac Sim Python | Isaac Sim `python.bat` | USD authoring, validation, RTX material views, physics views, and schema-sensitive checks. |
| Isaac Lab Python | `isaaclab.bat -p` | PhysX recordings, robot validation, and diagnostics. |

`OPENAI_API_KEY` is needed only for the optional render-analysis command. No
API key is needed to render, validate, record, or compose the published GIFs.

## Command catalog

| Area | Command | Purpose and default output |
|---|---|---|
| Assets / author | `python -m tools.assets.author.build_komatsu_hd785_rig --check` | Read-only verification of the published truck rig. Use `--publish` to rebuild the tracked rig. |
| Assets / author | `python -m tools.assets.author.make_simready --assets-root <staged-assets> --in-place` | Apply deterministic SimReady metadata and bindings to an explicitly selected tree. |
| Assets / author | `isaaclab.bat -p tools/assets/author/repath_usd.py --check` | Check project-relative USD dependencies. `--write` is the explicit mutation mode. |
| Assets / validate | `python -m tools.assets.validate.simready` | Run portable repository asset contracts; use Isaac Sim Python and `--start-isaac --require-isaac-schemas` for the schema tier. |
| Assets / render | `python -m tools.assets.render.previews` | Generate CPU stills and turntables under `artifacts/asset_media/previews/`; `--publish-thumbnails` updates tracked thumbnails. |
| Assets / render | `python.bat tools/assets/render/isaac_material_views.py` | Render RTX authored-material views under `artifacts/asset_media/isaac/`. |
| Assets / render | `python.bat tools/assets/render/isaac_physics_views.py` | Render neutral and rigid-body views under `artifacts/asset_media/isaac/workflow/`. |
| Assets / render | `python -m tools.assets.render.analyze_renders_openai` | Optionally review the render manifest with an OpenAI vision model; reports go to `artifacts/asset_media/isaac/analysis/`. |
| Assets / media | `python -m tools.assets.media.build_simready_gifs` | Compose draft four-panel GIFs under `artifacts/asset_media/gifs/simready/`; `--publish` updates `assets/simready/`. |
| Assets / media | `python -m tools.assets.media.build_behavior_gifs` | Compose draft behavior GIFs under `artifacts/asset_media/gifs/previews/`; `--publish` updates `assets/previews/`. |
| Assets / media | `python -m tools.assets.media.build_collision_gifs` | Compose draft marble-test GIFs; `--publish` updates `assets/simready/`. |
| Datasets | `python -m tools.datasets.inspect <dataset.hdf5>` | Print episode and field schemas without launching Isaac. |
| Datasets | `python -m tools.datasets.create_inspection_samples --publish` | Replace the two tracked inspection samples from their curated full datasets. |
| Simulation / record | `tools/simulation/record/` | Record robot behavior and collision evidence into ignored `artifacts/` subtrees; publication-source recordings use `artifacts/asset_media/isaac/dynamics/`. |
| Simulation / Replicator | `isaaclab.bat -p tools/simulation/record/mathscavator9000/replicator_excavation.py --viz none` | Record successful teacher excavation cycles under golden-hour and overcast appearance presets; drafts go to `artifacts/replicator/`, while `--publish-media` writes curated media. |
| Simulation / validate | `tools/simulation/validate/` | Run task, sensor, articulation, contact, and collision checks. |
| Diagnostics | `tools/diagnostics/komatsu_hd785/ride_vibration.py` | Measure the truck rig's ride vibration under controlled variants. |

Use `python -m <module> --help` for ordinary-Python commands. Isaac commands
must be launched by the indicated runtime because they import simulator APIs
after parsing their command-line arguments.

## Package layout

```text
tools/
  assets/
    author/       USD generation and explicit mutation
    validate/     portable and Isaac schema contracts
    render/       CPU and RTX evidence capture
    media/        deterministic GIF composition
  common/         path, registry, report, tensor, and GIF helpers
  datasets/       dataset inspection and sample publication
  diagnostics/    focused engineering measurements
  simulation/
    record/       behavior and collision recordings by robot
    validate/     headless PhysX checks by robot or mission
```

Robot/model implementation code does not live here. For example, the reusable
truck authoring library is `robots/komatsu_hd785/rig_builder.py`; the tool in
`assets/author/` is its command-line wrapper.
