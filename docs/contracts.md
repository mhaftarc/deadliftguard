# Data contracts

Status: **v2**, needs a thumbs up from both of us (A and B). Accepted on: ____

The point of this file: so that A (video, pose, barbell, app) and B (features, models, evaluation) can work in parallel without guessing each other's formats. If we change something here, we change it here first.

Changes in v2: portrait recordings, any resolution, rotation handling, `stiff_legs` label, rep segmentation file (`reps.csv`), pixel conversion done by B.

## 1. Recording protocol

- Camera at the side of the lifter (90 degrees to the direction of the movement), static, on a tripod or something stable.
- Camera roughly at hip/knee height, whole body **and the whole bar with plates** in the frame for the entire lift.
- **Portrait** orientation (the target is a phone app), 30 fps. Resolution may differ between recordings (720p, 1080p), the real size is always in `meta.json`.
- Plain background if possible, good light, fitted clothes (baggy clothes hide the joints).
- Record whole sets, 3-5 reps each. The bar is put down on the floor after every rep. Reps are split later (see section 6).
- Bad form on purpose: **light weight only**, safety first.
- Note the side of the lifter facing the camera (left/right) in the metadata.

## 2. File naming and folders

Raw recording of a set:

```
<person>_s<session>_set<nn>.mp4        e.g. p1_s01_set02.mp4
```

Single rep from a set (this is the unit we label and train on):

```
<person>_s<session>_set<nn>_r<nn>      e.g. p1_s01_set02_r03
```

Everything derived from a recording uses the same stem:

```
p1_s01_set02.mp4
p1_s01_set02.keypoints.npy
p1_s01_set02.bar.npy
p1_s01_set02.meta.json
```

Folders:

```
data/
  raw/          videos (original files, never modified)
  processed/    keypoints, bar tracks, meta
  reps.csv      rep boundaries
  labels.csv    labels
```

`data/` is in `.gitignore`. Videos are shared through a shared drive folder, not git.

## 3. Pose keypoints (A produces, B consumes)

One file per recording (whole set, not single reps): `<stem>.keypoints.npy`

- NumPy array, shape `(n_frames, 33, 4)`, dtype `float32`.
- Last axis: `x, y, z, visibility`, exactly as the pose tool returns them (MediaPipe Pose, 33 landmarks, same indices).
- `x`, `y` are **normalized** (0-1, relative to frame width/height **after rotation**), `y` grows downward.
- Frame where nobody was detected: the whole `(33, 4)` slice is `NaN`.
- A saves the raw normalized values. **B converts to pixels** using width/height from `meta.json`, so angles are not distorted on a non-square frame.
- Phone videos are often stored sideways with a rotation flag. Frames must be processed **upright** (portrait). A checks that frames are really rotated when reading them.

Landmarks we care about (MediaPipe indices): nose 0, ears 7/8, shoulders 11/12, hips 23/24, knees 25/26, ankles 27/28, heels 29/30, foot index 31/32 (left/right). In a side view we use the side facing the camera.

## 4. Barbell track (A produces, B consumes)

One file per recording: `<stem>.bar.npy` (draft, will change once the barbell detector exists)

- Shape `(n_frames, 4)`, dtype `float32`: `x, y, radius, confidence`.
- In **pixels** of the upright frame, `y` grows downward.
- Frame where the bar was not found: `NaN` in all four columns.

Any distance in pixels used as a feature (bar distance from the body, bar drift, speed) is **divided by a body length** (e.g. trunk length shoulder-hip), so resolution and distance to the camera don't matter.

## 5. Metadata

`<stem>.meta.json`:

```json
{
  "video": "p1_s01_set02.mp4",
  "width": 1080,
  "height": 1920,
  "rotation": -90,
  "fps": 29.97,
  "n_frames": 1126,
  "person": "p1",
  "side": "left"
}
```

- `width`, `height`: size of the **upright** frame (portrait: `width < height`).
- `rotation`: rotation flag from the original file, for information only.
- `fps`: read from the file, not hardcoded.
- `n_frames`: must match the first dimension of `keypoints.npy` and `bar.npy`.

## 6. Rep segmentation (B produces)

One file: `data/reps.csv`, one row per rep.

```
rep_id,stem,start_frame,end_frame
p1_s01_set02_r01,p1_s01_set02,35,148
p1_s01_set02_r02,p1_s01_set02,148,262
```

- Frame indices refer to `<stem>.keypoints.npy` (0-based, `end_frame` exclusive).
- A rep goes from the bar resting on the floor to the next time it rests on the floor.
- Videos are not cut, only the frame ranges are stored.

## 7. Labels

One file: `data/labels.csv`, one row per rep.

```
rep_id,person,session,rounded_back,hips_rise_early,stiff_legs,no_lockout,bar_away_from_body,good
p1_s01_set02_r01,p1,1,0,0,0,0,0,1
p1_s01_set02_r02,p1,1,1,0,1,0,0,0
```

- `rep_id` is the same as in `reps.csv`.
- Error columns are 0/1 (multi-label, a rep can have more than one error).
- `good` is 1 only when all error columns are 0.
- Add more labels only if we have enough examples of them.

We do a **conventional deadlift** (from the floor), not an RDL, so straight legs count as an error.

Working definitions (to be refined, ideally checked by someone who actually lifts a lot):

| Label | Meaning |
|---|---|
| `rounded_back` | back visibly rounded during the pull |
| `hips_rise_early` | hips shoot up faster than the shoulders at the start of the pull |
| `stiff_legs` | knees almost straight already at the start position, hips high |
| `no_lockout` | hips and knees not fully extended at the top |
| `bar_away_from_body` | bar drifts away from the legs during the pull |

Both of us label the same ~20 reps at the start and compare, to check that we mean the same thing.

Train/test split is done **by person** (or at least by set), never by random reps.

## 8. Known limits

Single 2D camera from the side: depth is lost, so a rounded back is the hardest thing to judge. We write this honestly in the report.

## Open questions

- [x] Who converts normalized keypoints to pixels: **B**.
- [x] Recording orientation: **portrait**.
- [ ] Final list of error labels (5 for now, `no_lockout` has no recordings yet).
- [ ] Barbell track format once the detector exists.
- [ ] Format of the rep feature files (B defines when `build_dataset` exists).
