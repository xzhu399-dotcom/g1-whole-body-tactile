# Whole-body tactile navigation with the Unitree G1

This project studies where tactile sensors may be useful on a humanoid robot when vision is unavailable. A simulated Unitree G1 starts with a rough description of a scene, then uses proprioception and physical contact to navigate. Contact can reveal a boundary, locate an opening, or trigger a change in direction or posture.

The current implementation combines existing learned motion controllers with tactile navigation, uncertain pose estimation, contact logging, and body-surface visualization in **MuJoCo**. It does not train a new end-to-end navigation policy or establish a final hardware sensor layout.

## Release scope

This is a curated release of the current whole-body study, report revision **`20261116T053159Z_5fce68`**. It contains the current implementation, current result summaries and illustrations, selected executed examples, and the latest presentation. Earlier experiments, superseded presentations, development campaigns, and raw unsuccessful attempts are omitted from this release.

**The reported statistics still include unsuccessful and zero-contact attempts.** Removing their raw folders from this distribution does not remove them from the published denominators. The successful example videos illustrate behavior; they do not represent the frequency of success. This release is therefore a runnable implementation and a curated results package, rather than a complete raw benchmark archive. The included examples alone cannot regenerate the published full-cohort contact rates or validate every published contact coordinate.

The current comparison comprises:

- **1,200 nominal attempts:** 6 scene families × 10 variants × 10 seeds (`101`–`110`) × 2 tactile conditions.
- **200 additional W01 attempts** with synthetic navigation drift, reported separately.
- **60 distinct nominal scenes.** W03 stairs is excluded: the earlier stair controller was not qualified to support the current study.

## Start with the results

The current result snapshot is under [`results/`](results/). Download the repository and open [`index.html`](index.html) for the illustrated overview, or serve it from the repository root:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

Then visit `http://127.0.0.1:8000/`. Stop the server with `Ctrl+C`.

| Item | Location |
|---|---|
| Executed example videos, one per family | [`results/videos/`](results/videos/) |
| Actual scene overviews | [`results/scene_overviews/`](results/scene_overviews/) |
| Contact exposure and condition comparison images | [`results/contact_rates/`](results/contact_rates/) |
| Body-part surface maps, grouped by family | [`results/body_surface_heatmaps/`](results/body_surface_heatmaps/) |
| Current aggregate tables | [`results/tables/`](results/tables/) |
| Six selected successful raw examples | [`results/examples/`](results/examples/) |
| Successful-trial contact-coordinate export | [`results/coordinates/`](results/coordinates/) |
| Latest presentation only | [`Whole_Body_Tactile_Navigation_Xingyu_Zhu_Methods_Explained.pptx`](presentation/Whole_Body_Tactile_Navigation_Xingyu_Zhu_Methods_Explained.pptx) |

The presentation has 16 slides and six embedded example videos. For the most reliable playback, download the PPTX and open it in desktop PowerPoint. The separate MP4 files remain available if a presentation viewer does not support embedded video.

`results/` is a portable snapshot, separate from the authoring study directory created by the runners. Coordinate exports and raw examples in this release are explicitly filtered to successful attempts. They must not be used to estimate full-cohort success or contact rates. Aggregate tables and figures retain the original complete-cohort denominators. The six example folders omit the large compiled `model.mjb` files; a hash-checking rebuild helper is provided below for replay.

### Shared coordinate subset

[`successful_trials_first_observed.csv`](results/coordinates/successful_trials_first_observed.csv) contains **8,233 first-observed contact rows from all 491 successful trials**: 399 nominal and 92 drift. Both sensing conditions are included, with their strategy and uncertainty profile retained. Each row is the first recorded point for a combination of trial, link, collision geometry, anatomical region, contacted object, and analysis role. It is neither every contact frame nor one row per independent touch episode.

`successful_trial_inventory.csv` identifies these trials, and `subset_scope.json` records the selection and counts. The six folders in `results/examples/` contain more detailed raw evidence for one successful demonstration per family; they are a smaller selection than the coordinate export. Keep nominal and drift rows separate. Do not treat the successful-only contact summary as the complete-cohort exposure distribution.

## Tasks and motions

Each family has ten geometric variants. Variations change dimensions, obstacle positions, corner geometry, or clearances while preserving the family's broad structural description.

| Family | Task | Executed motion and tactile behavior |
|---|---|---|
| W01 | Follow a wall and negotiate a corner | Compact-arm walking, bounded body translation/yaw probes, boundary following, contact-conditioned turning and release. |
| W02 | Find a room opening and exit | Walk toward an approximate boundary, trace it with body contact, test a possible gap laterally, and pass through the opening. |
| W04 | Reach a goal across an obstructed room | Walking with local contact memory, contact-driven steering, bounded clearance probes, and recovery from blocked motion. |
| C01 | Crawl under a vehicle-shaped enclosure | Learned supported crawling, bounded torso pitch, local obstacle sensing, and limb tucking. Starts prone; standing-to-crawling transitions are outside this task. |
| C02 | Duck under an overhead obstruction | Crouched bipedal walking with compact arms, tactile waist folding and steering, followed by upright recovery after clearance. |
| C03 | Crawl through a tight space with bars | Supported crawling with tactile steering and posture adjustment around low and overhead constraints. Starts prone. |

The scenes include varied-height fixtures so that shoulders, torso, limbs, and other surfaces can acquire information. There is no contact quota in the success criterion: a collision is useful only insofar as it informs the task, and more collisions are not automatically better.

## What the robot knows

**Before motion:** the navigator receives a manually specified coarse structural prior for the family. This can describe approximate boundaries, a goal region or direction, and expected topology. The same prior is shared across all ten variants in that family; it does not contain the hidden variant's exact obstacle layout or a precise route.

**During motion:** the navigator receives joint information, IMU-derived gravity/rotation, permitted local tactile readings, and uncertain odometry derived from support-contact kinematics. It does not receive camera images, the simulator's true world position/yaw, exact scene geometry, hidden obstacle identities, or global contact coordinates.

The initial physical pose is perturbed around the nominal start, with standard deviations of 0.10 m in each horizontal axis and 0.10 rad in heading. The navigator starts from the nominal pose and its uncertainty, rather than receiving the perturbed true pose.

Touch points are transformed into the touched robot link's coordinate frame. Navigation uses local contact location, direction, and normal force; local positions are quantized at 1 cm. Contacts below 1 N are excluded. Contacts build a local geometric sketch. Walking can also correct uncertain pose against plausible coarse wall anchors; unknown obstacles are not automatically treated as localization errors. The low-posture tasks use uncertain odometry and a local tactile sketch rather than the same walking wall-anchor localization mechanism.

Videos and scene pictures use an observer camera for human inspection. That camera is not an input to navigation. The diagnostic head-camera inset is also excluded from navigation, even if collisions cause the simulated cover geometry to reveal pixels.

### The two tactile conditions

| Condition | Environmental contacts available to navigation |
|---|---|
| `whole_body` | All modeled body regions. |
| `distal_only` | Hands, wrists, ankles, and feet. Broader-body environment contacts are masked before pose estimation, map updates, navigation, and posture reflexes. |

Both conditions retain the **same eligible upward hand/wrist/forearm/ankle/foot stance channel** for odometry, and the same low-level balance sensing. Chest, back, and thigh contacts cannot enter through that shared stance channel. Distal-only is a restricted-skin comparison, not tactile-off.

The separate drift experiment perturbs navigation increments only. It does not degrade the balance controller's IMU. Its perturbations are engineering sensitivity settings, not measured G1 hardware calibration.

### How completion is measured

An independent evaluator uses simulator ground truth to judge physical completion, falls, and time limits. It does not feed that ground truth into navigation. Examples include passing the full collision geometry beyond an exit plane, reaching a target region, or clearing an overhead obstacle and recovering upright. A minimum number of contacts is never required.

The evaluator may end a trial after a goal predicate is satisfied. Therefore the reported completion rate measures physical task accomplishment; it does not generally demonstrate that the robot independently recognizes mission completion using tactile sensing alone.

## Current measured outcomes

Each entry below uses **100 attempts per condition per family**, including unsuccessful and zero-contact attempts. These are nominal results; the W01 drift cohort is separate.

| Family | Whole-body skin | Distal-only skin |
|---|---:|---:|
| W01 wall and corner | 85/100 | 4/100 |
| W02 room exit | 96/100 | 7/100 |
| W04 obstacle room | 67/100 | 32/100 |
| C01 crawl under vehicle | 34/100 | 34/100 |
| C02 crouch under obstruction | 11/100 | 9/100 |
| C03 tight crawl | 9/100 | 11/100 |

Walking completion is 248/300 with whole-body skin and 43/300 with distal-only skin. Low-posture completion is 54/300 in each condition. The current implementation shows a substantial walking difference, while low-posture performance remains limited and does not demonstrate an aggregate completion benefit from whole-body skin. The comparison concerns the complete sensing/estimation/control behavior, not the isolated effect of one patch.

### Reading the contact maps

- The main exposure image reports the percentage of recorded 50 Hz robot-steps containing contact at or above 1 N. Left and right are combined as an either-side union where indicated; this is not the sum of two independent percentages.
- Ordinary flat-floor stance is separated from task/body exposure. Raised support, bracing, and broad-body floor loading remain visible. Chest or back contact during a failed trial can therefore contribute strongly to exposure.
- Touch episodes, trial incidence, outcome strata, source-attributed decisions, observed obstacle coverage, and loads complement the frequency image. Many contact frames during one prolonged scrape are not many independent touches.
- Per-part maps use anatomical local coordinates, so chest and back retain their meaning during crawling. Gray means no observed contact in an evaluated region, not proof that the region is useless.
- Yellow video marks show recent measured physical contacts on the articulated robot, including regions hidden from distal-only navigation. Their display footprint is not a real sensor patch or a pressure scale.

The maps identify candidate surfaces for further study. Collision proxies differ from real shells, 1 cm bins are not equal-area patches, and contact frequency does not establish information value. Exact shoulder-cap placement still requires shell CAD, patch dimensions, joint-clearance and wiring constraints, followed by controlled patch-masking and hardware tests.

## Install

Run commands from the repository root. Use **Python 3.11** and a virtual environment. The original runs used Windows; Linux commands below describe the equivalent setup, but renderer availability and exact numerical replay can vary by platform. CPU inference is supported; a CUDA GPU is not required for these runners.

Clone the repository using its GitHub URL, or download and extract its ZIP, then open a terminal in `g1-whole-body-tactile/`. If the repository is private, GitHub access is required to clone it. No GitHub credentials are needed by the simulation itself.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-current.txt
```

Activate the environment if your PowerShell policy permits it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, replace `python` in the commands below with `.\.venv\Scripts\python.exe`; changing your system execution policy is unnecessary.

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-current.txt
```

`requirements-current.txt` pins the release's environment, including MuJoCo 3.3.7, PyTorch 2.6.0, ONNX Runtime, NumPy, SciPy, Matplotlib, OpenCV, Pillow, and PyYAML. It also includes `imageio-ffmpeg` for browser-compatible video conversion and PyArrow for the coordinate-export tools. Presentation editing is not part of the simulation setup; the latest finished PPTX is supplied.

### Model and controller assets

The current code expects the Menagerie model at `assets/unitree_g1/` and the learned-controller assets at `study/tactile_navigation_restart/controller_assets/{duet,homie,g1_crawl}/`. The latter historical directory name is retained because current controller adapters reference it; its assets are still used by the current implementation. It does not mean that earlier experiment datasets are included or pooled.

The required model and targeted controller assets are bundled. Verify them before running:

```bash
python tools/verify_assets.py
```

Preserve the included asset manifests, hashes, and notices. The G1 model comes from the Menagerie source at commit `98a70c569c4c1b6da467a20012f766ee1f8dc521`. Current controllers use DUET walking, HOMIE crouched walking, and the G1 crawl policies. Model transfers explicitly map joint names, action order, default poses, gains, and control timing; a different G1 model or policy is not a drop-in replacement.

Third-party licenses apply separately: DUET is Apache-2.0, the supplied HOMIE license is CC BY-NC 4.0, the crawl project is MIT, and the Menagerie G1 assets retain their supplied Unitree/model redistribution terms. See the corresponding license files and release notices. Inclusion in this repository does not grant unrestricted commercial rights to all models or policies.

## Run one trial first

Start with a single walking trial before scheduling hundreds of attempts. Output folders must be new: the runners preserve previous evidence instead of overwriting it.

The convenience launcher selects the correct runner, marks the attempt as development, and keeps generated files under `outputs/`:

```bash
python tools/run_demo.py --family W01 --strategy whole_body --variant 1 --seed 101 --output outputs/demo_W01_whole_body
```

Its default simulated duration is 110 seconds for walking and 45 seconds for low-posture tasks. Use `--family C01`, `C02`, or `C03` for low-posture tasks, `--strategy distal_only` for the paired restricted-skin condition, or `--uncertainty drift` for the separate sensitivity setting. If `--output` is omitted, it creates a timestamped output folder. The helper uses the unchanged underlying simulation code.

The corresponding direct module command is shown below for readers who want the lower-level interface. Choose either this command or the helper above for this output name; running both with the same output will correctly refuse the duplicate:

```bash
python -m tactile_study.whole_body.walking_run --output outputs/demo_W01_whole_body --family W01 --variant 1 --seed 101 --duration 110 --strategy whole_body --uncertainty-profile nominal
```

Run its matched restricted-skin trial using the same family, variant, seed, and duration:

```bash
python -m tactile_study.whole_body.walking_run --output outputs/demo_W01_distal_only --family W01 --variant 1 --seed 101 --duration 110 --strategy distal_only --uncertainty-profile nominal
```

Walking family choices are `W01`, `W02`, and `W04`; measured variants are `1`–`10`. The single-run defaults are development runs. Task failure is a legitimate recorded outcome: inspect `metrics.json` for `success` and `termination_reason`, separately from the software/data audit in `audit.json`.

The direct module commands also create a local model cache under `study/tactile_navigation_whole_body/`. The convenience launcher instead puts its cache beside the output under `_runtime/`. These generated directories are separate from the published `results/` snapshot.

For a low-posture trial:

```bash
python -m tactile_study.whole_body.low_run --output outputs/demo_C01_whole_body --family C01 --variant 1 --seed 101 --duration 45 --strategy whole_body --navigation-uncertainty nominal
```

Low-posture family choices are `C01`, `C02`, and `C03`. A short trial can check installation, but reducing the duration changes the experiment and does not reproduce the reported completion rates.

### Check the permitted-input replay

Each trial automatically writes its native-data `audit.json`. The separate `permitted_input_replay_audit.json` is created only when you explicitly run the replay audit (or a qualifying campaign workflow runs it). For the new example runs above:

```bash
python -m tactile_study.whole_body.walking_replay --run outputs/demo_W01_whole_body --seed 101 --strategy whole_body --uncertainty-profile nominal
python -m tactile_study.whole_body.low_replay outputs/demo_C01_whole_body
```

Use the actual seed, strategy, and uncertainty profile of the walking trial. These audits reconstruct navigation decisions from permitted inputs and compare them with the recorded outputs. They do not rerun the physical task or show that hardware sensors have the same properties.

### Render the actual recorded motion

After a trial has a passed native-data audit:

```bash
python -m tactile_study.whole_body.media --run outputs/demo_W01_whole_body --output outputs/demo_W01_video --fps 20
python -m tactile_study.restart.browser_video outputs/demo_W01_video
```

Open `outputs/demo_W01_video/contact_body_browser.mp4`. The first command restores recorded joint states and contacts to render synchronized scene and body views; it does not rerun physics. The second converts the video codec without changing framing, timing, or contact overlays. Keep the accompanying QA JSON files.

Non-rendering simulation does not require a desktop viewer. Rendering needs a working MuJoCo OpenGL backend. On a headless Linux system with EGL support, set `MUJOCO_GL=egl` before launching Python, for example `export MUJOCO_GL=egl`. Software rendering may use `osmesa` if its system libraries are available. Windows generally uses the available desktop OpenGL context. First verify one rendered trial on the target machine rather than launching a full video batch.

### Rebuild a bundled example for replay

The published MP4s are ready to view. To render a selected raw example yourself, first reconstruct its omitted compiled model:

```bash
python tools/rebuild_example_model.py --run results/examples/W01
python -m tactile_study.whole_body.media --run results/examples/W01 --output outputs/W01_example_video --fps 20
python -m tactile_study.restart.browser_video outputs/W01_example_video
```

Replace `W01` with any of the other five family IDs. The helper regenerates the model from the current scene/controller code and writes `model.mjb` only if its SHA-256 matches the original recorded model. Matching reconstruction was checked for all six bundled examples with MuJoCo 3.3.7. This is a model-reconstruction check, not a new task trial. A mismatch on another environment stops the rebuild; do not bypass the check or substitute a different model. Generated model binaries are excluded from Git.

### What a new trial writes

| File | Purpose |
|---|---|
| `metrics.json` | Outcome, timing, controller/sensing condition, provenance, and task metrics. |
| `prior_map.json`, `sensor_contract.json`, `controller.json` | Public prior, allowed information, and controller configuration. |
| `trajectory.npz` | Recorded articulated state and control information for replay. |
| `native_contacts.jsonl.gz` | Native physical contact evidence. |
| `sensor_surface_contacts.jsonl.gz` | Contact locations mapped onto robot body surfaces. |
| `permitted_inputs.jsonl.gz` | Inputs actually available to navigation after masking. |
| `navigation.jsonl.gz`, `navigation_events.json` | Belief, selected actions, and contact-attributed decisions. |
| `evaluator.jsonl.gz`, `evaluator_truth.json` | Separate evaluator evidence; not navigation inputs. |
| `audit.json` | Native-data check, written automatically after the trial. |
| `permitted_input_replay_audit.json` | Separate information-boundary replay check, written by the explicit replay audit. |
| `model.mjb`, `source_snapshot/` | Executed model and source provenance. |

Recorded world-coordinate contacts are evaluation/export data. Body-link coordinates identify a location relative to an articulated link, and geometry-local coordinates identify a point on a collision shape. They are not interchangeable. Keep the link/geometry name, model hash, units, trial ID, and frame/time when analyzing coordinates.

To export all sampled contact points from a newly executed trial:

```bash
python tools/export_run_contacts.py --run outputs/demo_W01_whole_body --output outputs/demo_W01_contacts.csv
```

This writes a CSV and a provenance sidecar. Coordinates are in metres and normal force is in newtons. The per-run export retains all logged positive-force contact rows, with explicit support/environment and 1 N threshold flags; unlike the bundled first-observed subset, it does not select only first contacts or successful trials. An empty-contact trial produces a valid empty export. Repeated sampled points are not independent touch events. Exporting a new trial does not replace the published aggregate figures.

## Run paired campaigns

Use a new study root and revision name. A small paired pilot runs both conditions automatically:

```bash
python -m tactile_study.whole_body.walking_campaign --root outputs/pilot_study --revision W01_pilot_v01 --families W01 --variants 1 --seeds 101 --duration 110 --workers 1 --cohort development --no-refresh
python -m tactile_study.whole_body.low_campaign --root outputs/pilot_study --revision C01_pilot_v01 --families C01 --variants 1 --seeds 101 --duration 45 --workers 1 --development --no-refresh
```

For a new execution of the complete nominal matrix, the default variants and seeds supply ten of each, and both conditions are automatic:

```bash
python -m tactile_study.whole_body.walking_campaign --root outputs/reproduction_study --revision walking_nominal_v01 --families W01 W02 W04 --duration 110 --workers 2 --uncertainty-profile nominal --no-refresh
python -m tactile_study.whole_body.low_campaign --root outputs/reproduction_study --revision low_nominal_v01 --families C01 C02 C03 --duration 45 --workers 2 --navigation-uncertainty nominal --no-refresh
```

These create 600 walking and 600 low-posture attempts. Wall-clock duration depends on the machine and early termination; `--duration` is simulated time per attempt, not a promise about runtime. Begin with one or two workers and monitor CPU, memory, and storage.

To execute the separate 200-attempt navigation-drift sensitivity cohort:

```bash
python -m tactile_study.whole_body.walking_campaign --root outputs/reproduction_study --revision W01_drift_v01 --families W01 --duration 110 --workers 2 --uncertainty-profile drift --no-refresh
```

Keep drift separate from nominal results. Preserve every failed and contact-free new attempt. Reuse a campaign directory only when its frozen source, protocol, and completed attempts match; the launcher rejects changed or partial evidence rather than silently overwriting it.

### Publishing new measurements

`--no-refresh` executes and audits trials while deferring study-wide registration and publication. It is useful for coordinated batches and for this curated release, whose original full raw cohort is not bundled. It does not qualify a changed controller or complete a scientific release by itself.

The full authoring workflow requires the declared experiment plan, all raw attempts, source-matched physical qualification, campaign registration, and replay checks. Once these requirements are met, the native finalizer is:

```bash
python -m tactile_study.whole_body.finalize --root PATH_TO_COMPLETE_STUDY
```

It refreshes reports, scene pictures, body maps, videos, and independent delivery checks. Do not run it against a success-only subset and present the result as the original 1,200-attempt study. The published snapshot in this release is for viewing; reproducing that snapshot from scratch requires a newly complete campaign and its qualification/registration records. Historical room, restart, and uncertain-map reporting commands do not process this whole-body dataset.

## Verification and development

The test suite checks behavior that affects interpretation, including sensor masking, shared support sensing, anatomical frames during crawling, contact-conditioned navigation, campaign integrity, and outcome handling. A focused unit check is:

```bash
python -m unittest discover -s tests -p "test_whole_body_common.py" -v
python -m unittest discover -s tests -p "test_whole_body_walking.py" -v
```

Passing unit tests is a software check, not a task trajectory or proof of physical success. Follow it with the single-run simulation and audit checks above. A controller, scene, or sensor-interpretation change requires a fresh campaign and matching physical qualification before publishing new measurements.

Release checks passed 14 focused unit tests. Fresh W01, C01, and C02 examples matched the recorded success outcome, duration, model hash, and source hashes; their permitted-input replay audits also passed. The six bundled example models reproduced their original hashes. W01 saved-state video rendering and browser conversion were checked with fully decoded output. These checks cover the tested examples and do not constitute a new full-matrix experiment.

Current implementation entry points are in `tactile_study/whole_body/`: `walking_run.py`, `low_run.py`, the paired campaign launchers, navigation logic, native analysis/reporting, media generation, and `finalize.py`. Some imported helpers remain in `tactile_study/restart/` and `tactile_study/uncertain_map/`; they are active implementation dependencies, not permission to pool older datasets.

The package layout is:

```text
tactile_study/          Current implementation and required shared helpers
assets/unitree_g1/     Bundled G1 model, meshes, and source/license metadata
study/tactile_navigation_restart/controller_assets/
                      Current reused DUET, HOMIE, and crawl assets only
results/               Curated current figures, tables, videos, and examples
presentation/          Latest presentation only
tools/                 Release verification and convenience tools
tests/                 Focused information-boundary/navigation checks
requirements-current.txt
outputs/               Your new trial/campaign outputs; not published evidence
```

## Limits and next steps

The experiment is simulation-only. Contact sensing is idealized compared with real tactile hardware, the map prior is manually supplied, and current motion controllers constrain what each task can achieve. Low-posture success is especially limited. Failure-associated loads and prolonged contact must be considered when interpreting hotspots.

The next useful sensor-placement experiment is to compare equal-area candidate patches while keeping the same controller, scenes, and paired initial conditions. Candidate shoulder, forearm, shin, chest, and back regions can then be evaluated for early useful contact, successful recovery, completion, and loading—not only frequency. Real mounting recommendations require shell geometry, patch specifications, and hardware validation.
