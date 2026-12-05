"""Folder layout for the unified pipeline. Local and Colab use the same layout.

    data_unified/<video>/<stage>/                  every result-affecting setting at its default
    data_unified/<video>/runs/<label>/<stage>/     a run name is set, or a setting differs from its default
    data_unified/_quick_test/<video>/...           the same rules, for QUICK_TEST runs
    data_unified/_handoff/manifest.json            stages handed off to Colab (or another machine)

<label> is the run name (if any) followed by one token per stage whose settings differ, for example
"frames-n100_mesh-depth8". A stage's label covers its own settings and those of every stage it
reads from, so changing an early stage gives every later stage a new folder, while changing only
the mesh settings creates a new mesh folder and reuses the frames and SfM folders.

Inputs: none (pure path logic; reads settings.json records only).
Outputs: none.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

STAGES = ("frames", "sfm", "dense", "mesh", "splat")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
DATA_DIRNAME = "data_unified"
QUICK_DIRNAME = "_quick_test"
HANDOFF_DIRNAME = "_handoff"
RUNS_DIRNAME = "runs"
RECORD_NAME = "settings.json"

# Reference values for folder labels. Only settings that change results are listed; settings that
# only affect speed or memory (cache sizes, checkpoint interval, previews) never create new folders.
DEFAULTS = {
    "frames": {"n_windows": 200, "max_side": 1920, "jpg_quality": 95, "work_width": 960},
    "sfm": {"n_frames": None, "camera_model": "OPENCV", "overlap": 20},
    "dense": {"max_image_size": 1000, "geom_consistency": True},
    "mesh": {
        "source": "sparse",
        "sparse": {"roi_scale": 1.0, "voxel": 0.0, "nb_neighbors": 20, "std_ratio": 2.0,
                   "normal_knn": 30, "depth": 6, "density_quantile": 0.05,
                   "min_cluster_frac": 0.01},
        "dense": {"roi_scale": 1.0, "voxel": 0.005, "nb_neighbors": 20, "std_ratio": 3.0,
                  "normal_knn": 30, "depth": 10, "density_quantile": 0.1,
                  "min_cluster_frac": 0.01},
    },
    "splat": {"max_steps": 30000, "factor": 2, "bg": "white", "ssim_lambda": 0.2, "seed": 42,
              "test_every": 8},
}

# QUICK_TEST changes these values. Quick-test folders are labelled relative to these, not DEFAULTS.
QUICK_TEST_OVERRIDES = {
    "frames": {"max_side": 960},
    "sfm": {"n_frames": 30},
    "dense": {"max_image_size": 400},
    "splat": {"max_steps": 1000},
}

# Short names used in folder labels.
ABBREV = {
    "frames": {"n_windows": "n", "max_side": "side", "jpg_quality": "jpg", "work_width": "sharpw"},
    "sfm": {"n_frames": "nf", "camera_model": "cam", "overlap": "overlap"},
    "dense": {"max_image_size": "size", "geom_consistency": "geom"},
    "mesh": {"roi_scale": "roi", "voxel": "voxel", "nb_neighbors": "nb", "std_ratio": "std",
             "normal_knn": "knn", "depth": "depth", "density_quantile": "q",
             "min_cluster_frac": "minclus"},
    "splat": {"max_steps": "steps", "factor": "f", "bg": "bg", "ssim_lambda": "ssim",
              "seed": "seed", "test_every": "test"},
}


# Files each stage reads from its input folders (glob patterns, relative to the input folder).
# A folder marked complete but missing these cannot be used: for example, the sfm folder copied
# for a handoff holds only undistorted/, which is enough for dense and splat but not for the mesh.
_MODEL_FILES = ("cameras.bin", "frames.bin", "images.bin", "points3D.bin", "rigs.bin")
_UNDISTORTED = ["undistorted/images/*.jpg"] + [f"undistorted/sparse/{f}" for f in _MODEL_FILES]
REQUIRED_INPUT_FILES = {
    "sfm": {"frames": ["*.jpg"]},
    "dense": {"sfm": _UNDISTORTED},
    "mesh": {"sfm": [f"sparse_best/{f}" for f in _MODEL_FILES], "dense": ["fused.ply"]},
    "splat": {"sfm": _UNDISTORTED},
}


def missing_input_files(stage, input_stage, input_dir):
    """Patterns from REQUIRED_INPUT_FILES that match nothing in input_dir."""
    return [pat for pat in REQUIRED_INPUT_FILES.get(stage, {}).get(input_stage, [])
            if not any(Path(input_dir).glob(pat))]


def deep_merge(base, over):
    """Return a copy of base with over applied (nested dicts are merged, not replaced)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def reference_defaults(quick_test):
    """The values folder labels are compared against."""
    return deep_merge(DEFAULTS, QUICK_TEST_OVERRIDES) if quick_test else copy.deepcopy(DEFAULTS)


def find_project_root():
    """Project root = the folder that contains scripts_unified/ (this file's parent's parent)."""
    root = Path(__file__).resolve().parents[1]
    if not (root / "scripts_unified").is_dir():
        raise FileNotFoundError(f"Could not locate the project root from {__file__}")
    return root


def list_videos(root):
    """Video names (file stems) in source/videos/. Raises if two files share a stem."""
    vdir = Path(root) / "source" / "videos"
    if not vdir.is_dir():
        return {}
    found = {}
    for f in sorted(vdir.iterdir()):
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
            if f.stem in found:
                raise ValueError(f"Two videos share the name {f.stem!r}: {found[f.stem].name}, "
                                 f"{f.name}. Rename one; output folders are named after the stem.")
            found[f.stem] = f
    return found


def select_videos(selection, available):
    """selection: "all", one name, or a list of names (file stems, extension optional)."""
    if selection == "all":
        names = sorted(available)
    else:
        names = [selection] if isinstance(selection, str) else list(selection)
        names = [Path(n).stem if Path(n).suffix.lower() in VIDEO_EXTS else n for n in names]
        unknown = [n for n in names if n not in available]
        if unknown:
            raise ValueError(f"Not found in source/videos/: {unknown}. Available: {sorted(available)}")
    return names


def lineage(stage, mesh_source):
    """Stages whose settings determine where `stage` is saved (itself and everything it reads)."""
    return {
        "frames": ["frames"],
        "sfm": ["frames", "sfm"],
        "dense": ["frames", "sfm", "dense"],
        "mesh": ["frames", "sfm"] + (["dense"] if mesh_source == "dense" else []) + ["mesh"],
        "splat": ["frames", "sfm", "splat"],
    }[stage]


def direct_inputs(stage, mesh_source):
    """Stages whose outputs `stage` reads directly."""
    return {
        "frames": [],
        "sfm": ["frames"],
        "dense": ["sfm"],
        "mesh": ["sfm"] + (["dense"] if mesh_source == "dense" else []),
        "splat": ["sfm"],
    }[stage]


def _fmt(v):
    if v is None:
        return "all"
    if isinstance(v, bool):
        return "on" if v else "off"
    return re.sub(r"[^A-Za-z0-9.]+", "", str(v))


def _diffs(values, ref, abbrev):
    return [f"{abbrev[k]}{_fmt(values.get(k))}" for k in ref if values.get(k) != ref[k]]


def stage_token(stage, settings, ref):
    """Label token for one stage, or "" if all of its result-affecting settings are at the reference."""
    if stage == "mesh":
        src = settings["source"]
        parts = ([src] if src != ref["mesh"]["source"] else [])
        parts += _diffs(settings[src], ref["mesh"][src], ABBREV["mesh"])
    else:
        parts = _diffs(settings, ref[stage], ABBREV[stage])
    return f"{stage}-" + "-".join(parts) if parts else ""


def read_record(stage_dir):
    """settings.json of a stage folder, or None."""
    p = Path(stage_dir) / RECORD_NAME
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def is_complete(stage_dir):
    rec = read_record(stage_dir)
    return bool(rec) and rec.get("status") == "complete"


class Layout:
    """Maps (video, stage) to folders for one pipeline run.

    settings: effective settings per stage (after QUICK_TEST overrides).
    run_names: optional {video: run name} for "save as a new named run".
    parent_run: run name to read disabled upstream stages from (None = the unnamed run).
    """

    def __init__(self, root, settings, quick_test=False, run_names=None, parent_run=None):
        self.root = Path(root)
        self.settings = settings
        self.quick_test = bool(quick_test)
        self.ref = reference_defaults(self.quick_test)
        self.run_names = dict(run_names or {})
        self.parent_run = parent_run

    @property
    def data_dir(self):
        d = self.root / DATA_DIRNAME
        return d / QUICK_DIRNAME if self.quick_test else d

    @property
    def handoff_dir(self):
        return self.data_dir / HANDOFF_DIRNAME

    def video_dir(self, video):
        return self.data_dir / video

    @property
    def mesh_source(self):
        return self.settings["mesh"]["source"]

    def label(self, stage, run_name=None):
        tokens = [stage_token(s, self.settings[s], self.ref)
                  for s in lineage(stage, self.mesh_source)]
        parts = ([run_name] if run_name else []) + [t for t in tokens if t]
        return "_".join(parts)

    def stage_dir(self, video, stage, run_name="__own__"):
        """Folder for `stage`. run_name defaults to this video's run name (if any)."""
        if run_name == "__own__":
            run_name = self.run_names.get(video)
        label = self.label(stage, run_name)
        vdir = self.video_dir(video)
        return vdir / stage if not label else vdir / RUNS_DIRNAME / label / stage

    def input_dir(self, video, needed, enabled):
        """Where to read stage `needed` from. If it runs in this session, its own folder.
        Otherwise this run's folder if complete, else the parent run's folder."""
        own = self.stage_dir(video, needed)
        if enabled.get(needed) or is_complete(own) or not self.run_names.get(video):
            return own
        return self.stage_dir(video, needed, run_name=self.parent_run)

    def rel(self, path):
        """Path relative to data_unified/ (the same on every machine)."""
        return Path(path).resolve().relative_to((self.root / DATA_DIRNAME).resolve()).as_posix()

    def from_rel(self, rel):
        return self.root / DATA_DIRNAME / rel

    def existing_outputs(self, video):
        """Every stage folder with content for this video, in this mode (quick test or not)."""
        vdir = self.video_dir(video)
        rows = []
        if not vdir.is_dir():
            return rows
        candidates = [(None, vdir / s) for s in STAGES]
        runs = vdir / RUNS_DIRNAME
        if runs.is_dir():
            for r in sorted(runs.iterdir()):
                candidates += [(r.name, r / s) for s in STAGES]
        for run, d in candidates:
            if d.is_dir() and any(d.iterdir()):
                rec = read_record(d)
                rows.append(dict(run=run or "(default)", stage=d.name, path=d,
                                 status=(rec or {}).get("status", "no record"),
                                 finished=(rec or {}).get("finished_at", "")))
        return rows
