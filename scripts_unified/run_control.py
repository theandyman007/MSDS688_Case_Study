"""Run control shared by both pipeline notebooks.

- build_settings: validates the notebook CONFIG and applies QUICK_TEST overrides
- ask: prompts that can be preset in CONFIG
- existing-data check: reuse / overwrite / new named run / stop, per video
- settings.json records next to every stage output, with fingerprints of the inputs used
- out-of-date detection, the run plan, stage execution, and the external handoff/resume

Inputs: the CONFIG dict from a notebook, stage functions supplied by the notebook.
Outputs: settings.json in each stage folder; data_unified/[_quick_test/]_handoff/manifest.json.
Deletes only folders inside data_unified/, and only after the user's reuse/overwrite choice.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import re
import shutil
import traceback
from pathlib import Path

import paths
from paths import RECORD_NAME, STAGES, deep_merge, is_complete, read_record

HEAVY_STAGES = ("dense", "splat")
EXISTING_CHOICES = {
    "reuse": "keep complete outputs; run only stages that are missing or incomplete "
             "(incomplete folders are cleared first)",
    "overwrite": "delete this video's outputs for the enabled stages and run them again",
    "new_run": "keep everything and save this run under a new name (runs/<name>.../)",
    "stop": "stop without changing anything",
}


class PipelineStop(Exception):
    """A deliberate stop. Notebooks show only the message, not a traceback."""

    def _render_traceback_(self):
        return ["", "=" * 70, "PIPELINE STOPPED", "=" * 70, *str(self).splitlines(), ""]


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- prompts

def ask(question, options, preset="ask"):
    """Ask the user to pick one key of `options` (dict key -> description).

    preset: "ask" prompts; any key of `options` answers without prompting.
    """
    if preset != "ask":
        if preset not in options:
            raise PipelineStop(f"Config value {preset!r} is not one of {list(options)} "
                               f"for: {question}")
        print(f"{question}\n  -> {preset} (preset in the config cell)")
        return preset
    print(question)
    for k, d in options.items():
        print(f"  {k:10s} {d}")
    while True:
        try:
            answer = input(f"Type one of: {', '.join(options)} > ").strip().lower()
        except Exception as e:   # no interactive input available (e.g. a batch run)
            raise PipelineStop(f"Cannot prompt here ({type(e).__name__}). "
                               f"Preset the answer in the config cell instead.") from None
        if answer in options:
            return answer
        print(f"  {answer!r} is not an option.")


def ask_text(question, preset=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9.\-]*$"):
    """Free-text answer (used for run names). preset skips the prompt."""
    while True:
        if preset is not None:
            value = str(preset)
        else:
            try:
                value = input(f"{question} > ").strip()
            except Exception as e:
                raise PipelineStop(f"Cannot prompt here ({type(e).__name__}). "
                                   f"Preset the answer in the config cell instead.") from None
        if re.match(pattern, value):
            return value
        msg = f"{value!r} is not allowed: use letters, digits, '.' and '-' (no spaces or '_')."
        if preset is not None:
            raise PipelineStop(msg)
        print(" ", msg)


# --------------------------------------------------------------------------- config

def build_settings(config):
    """Validate CONFIG and return effective per-stage settings (QUICK_TEST overrides applied)."""
    missing = [s for s in STAGES if s not in config]
    if missing:
        raise PipelineStop(f"CONFIG is missing stage sections: {missing}")
    settings = {s: dict(config[s]) for s in STAGES}
    if config.get("QUICK_TEST"):
        settings = deep_merge(settings, config.get("QUICK_TEST_OVERRIDES",
                                                   paths.QUICK_TEST_OVERRIDES))
    src = settings["mesh"].get("source")
    if src not in ("sparse", "dense"):
        raise PipelineStop(f"mesh source must be 'sparse' or 'dense', not {src!r}")
    for s in HEAVY_STAGES:
        if settings[s].get("where", "local") not in ("ask", "local", "external"):
            raise PipelineStop(f"{s} 'where' must be 'ask', 'local' or 'external'")
    if config.get("EXISTING_DATA", "ask") not in ("ask", *EXISTING_CHOICES):
        raise PipelineStop(f"EXISTING_DATA must be 'ask' or one of {list(EXISTING_CHOICES)}")
    for s in STAGES:
        ref = paths.DEFAULTS[s]["sparse"] if s == "mesh" else paths.DEFAULTS[s]
        block = settings[s][src] if s == "mesh" else settings[s]
        absent = [k for k in ref if k not in block]
        if absent:
            raise PipelineStop(f"CONFIG[{s!r}] is missing settings: {absent}")
    return settings


def result_settings(stage, settings):
    """The settings that affect results (these are compared when validating returned outputs)."""
    s = settings[stage]
    if stage == "mesh":
        return {"source": s["source"], **{k: s[s["source"]][k] for k in paths.DEFAULTS["mesh"]["sparse"]}}
    return {k: s[k] for k in paths.DEFAULTS[stage]}


# --------------------------------------------------------------------------- records

def fingerprint(stage_dir):
    """Short hash of a stage's settings.json. Changes whenever that stage is re-run."""
    p = Path(stage_dir) / RECORD_NAME
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None


def write_record(layout, stage_dir, stage, video, settings, inputs, status,
                 versions=None, results=None, started=None):
    """Write settings.json. inputs: {stage name: folder}. Written as 'running' at the start and
    'complete' at the end, so an interrupted stage is recognisable as incomplete."""
    rec = {
        "stage": stage,
        "video": video,
        "status": status,
        "quick_test": layout.quick_test,
        "settings": settings[stage],
        "result_settings": result_settings(stage, settings),
        "inputs": {n: {"path": layout.rel(d), "fingerprint": fingerprint(d)}
                   for n, d in inputs.items()},
        "versions": versions or {},
        "platform": platform.platform(),
        "started_at": started or now(),
        "finished_at": now() if status == "complete" else None,
        "results": results or {},
    }
    Path(stage_dir).mkdir(parents=True, exist_ok=True)
    (Path(stage_dir) / RECORD_NAME).write_text(json.dumps(rec, indent=2, default=str))
    return rec


def stale_reasons(layout, stage_dir):
    """Why a complete output is out of date: an input was re-run or removed since it was made."""
    rec = read_record(stage_dir)
    if not rec:
        return []
    reasons = []
    for name, info in rec.get("inputs", {}).items():
        current = fingerprint(layout.from_rel(info["path"]))
        if current is None:
            reasons.append(f"input {name} ({info['path']}) no longer exists")
        elif current != info["fingerprint"]:
            reasons.append(f"input {name} ({info['path']}) was re-run after this output was made")
    return reasons


def dependents(layout, video, stage_dir):
    """Complete outputs (any run of this video) that were made from stage_dir."""
    rel = layout.rel(stage_dir)
    found = []
    for row in layout.existing_outputs(video):
        rec = read_record(row["path"])
        if rec and any(i["path"] == rel for i in rec.get("inputs", {}).values()):
            found.append(row["path"])
    return found


def safe_clear(layout, folder):
    """Delete a stage folder, refusing anything outside data_unified/."""
    folder = Path(folder).resolve()
    data_root = (layout.root / paths.DATA_DIRNAME).resolve()
    if data_root not in folder.parents or folder.name not in STAGES:
        raise PipelineStop(f"Refusing to delete {folder}: not a stage folder inside {data_root}")
    if folder.exists():
        shutil.rmtree(folder)


# --------------------------------------------------------------------------- existing data

def _print_existing(layout, video, rows):
    print(f"\nExisting outputs for {video} ({'quick test' if layout.quick_test else 'real'} data):")
    for r in rows:
        stale = stale_reasons(layout, r["path"]) if r["status"] == "complete" else []
        flag = "  OUT OF DATE" if stale else ""
        print(f"  {r['run']:28s} {r['stage']:7s} {r['status']:10s} {r['finished']}{flag}")


def decide_existing(layout, videos, enabled, preset="ask", new_run_name=None):
    """For each video with outputs, show them; if an enabled stage's folder already has content,
    ask reuse / overwrite / new_run / stop. Returns {video: choice}. Sets layout.run_names."""
    choices = {}
    for video in videos:
        rows = layout.existing_outputs(video)
        if rows:
            _print_existing(layout, video, rows)
        if not rows:
            choices[video] = "new"
            continue
        targets = [s for s in STAGES if enabled[s]
                   and (d := layout.stage_dir(video, s)).is_dir() and any(d.iterdir())]
        if targets:
            print(f"  This run would write to existing folders for: {', '.join(targets)}")
        else:
            print("  This run would not write to any of these folders.")
        choice = ask(f"What should happen to {video}'s existing outputs?", EXISTING_CHOICES,
                     preset)
        if choice == "stop":
            raise PipelineStop(f"Stopped at the existing-data check for {video}. "
                               f"Nothing was changed.")
        if choice == "new_run":
            name = ask_text(f"Name for the new run of {video}", new_run_name)
            layout.run_names[video] = name
            clash = [s for s in STAGES if enabled[s] and layout.stage_dir(video, s).exists()]
            if clash:
                raise PipelineStop(f"Run name {name!r} is already used for {video} "
                                   f"({', '.join(clash)}). Choose another name.")
            print(f"  {video}: saving to runs/{layout.label('frames', name)}... "
                  f"(disabled stages are read from "
                  f"{'the default run' if not layout.parent_run else layout.parent_run})")
        choices[video] = choice
    return choices


def decide_where(stage, preset, explanation):
    """Local or external (Colab/other) for a heavy stage, for all videos in this run."""
    print(f"\n{stage.upper()}: run it here or elsewhere?\n{explanation}")
    return ask(f"Where should the {stage} stage run?",
               {"local": "run on this machine now",
                "external": "stop before this stage and hand it off (Colab or another machine)"},
               preset)


# --------------------------------------------------------------------------- plan

def _incomplete_inputs(layout, stage, inputs, plan, video):
    """Problems for input folders that are not produced in this session, are marked complete,
    but lack the files `stage` reads (e.g. an sfm folder copied for a handoff)."""
    out = []
    for n, d in inputs.items():
        if plan.get((n, video), {}).get("action") in ("run", "resume", "external", "returned"):
            continue
        if not is_complete(d):
            continue
        lacking = paths.missing_input_files(stage, n, d)
        if lacking:
            hint = (" (a copy made for a handoff contains only undistorted/)"
                    if n == "sfm" and (Path(d) / "undistorted").is_dir()
                    and not (Path(d) / "sparse_best").is_dir() else "")
            out.append(f"{video} {stage}: the {n} folder {layout.rel(d)} is marked complete but "
                       f"is missing {', '.join(lacking)}{hint}. Enable {n} and choose 'overwrite' "
                       f"to run it again, or copy the complete {n} folder here.")
    return out


def build_plan(layout, videos, enabled, where, choices, video_paths, resumable=None,
               validators=None):
    """Decide, for every (stage, video), what happens. Returns (plan, problems).

    Actions: run, resume, reuse, keep-stale, external, returned, blocked, off.
    `returned` means an external result is present and will be validated before use.
    `resume`: an incomplete folder of a resumable stage is continued, not cleared
    (resumable = {stage: fn(out_dir) -> True if it holds a usable checkpoint}).
    Inputs that are not produced in this session must contain the files the stage reads, and
    a reused output must pass its validator (validators = {stage: fn(out_dir, settings)});
    otherwise the stage is blocked with the reason.
    """
    resumable = resumable or {}
    validators = validators or {}
    plan, problems = {}, []
    for stage in STAGES:
        for video in videos:
            key = (stage, video)
            if not enabled[stage]:
                plan[key] = dict(action="off")
                continue
            out = layout.stage_dir(video, stage)
            inputs = {n: layout.input_dir(video, n, enabled)
                      for n in paths.direct_inputs(stage, layout.mesh_source)}
            item = dict(out=out, inputs=inputs, notes=[])
            upstream = [plan.get((n, video), {}).get("action") for n in inputs]
            missing = [n for n, d in inputs.items()
                       if plan.get((n, video), {}).get("action") not in ("run", "resume", "external", "returned")
                       and not is_complete(d)]
            if stage == "frames" and video not in video_paths:
                missing.append("video file")
            incomplete = _incomplete_inputs(layout, stage, inputs, plan, video)
            if any(a == "external" for a in upstream):
                item["action"] = "blocked"
                item["notes"].append("waits for a handed-off stage")
            elif any(a == "blocked" for a in upstream):
                item["action"] = "blocked"
                item["notes"].append("an input stage is blocked (see above)")
            elif missing:
                item["action"] = "blocked"
                problems.append(f"{video} {stage}: missing input "
                                f"{', '.join(f'{n} ({inputs[n]})' if n in inputs else n for n in missing)}")
            elif incomplete:
                item["action"] = "blocked"
                problems += incomplete
            elif where.get(stage) == "external":
                if is_complete(out) and choices.get(video) != "overwrite":
                    item["action"] = "returned"
                else:
                    item["action"] = "external"
                    if is_complete(out):
                        item["notes"].append("existing output is kept here until you copy the "
                                             "new result over it")
            elif (is_complete(out) and choices.get(video) == "reuse"
                  and (read_record(out) or {}).get("result_settings")
                  != result_settings(stage, layout.settings)):
                item["action"] = "blocked"
                rec_s = read_record(out).get("result_settings")
                diff = {k: (rec_s.get(k), v) for k, v in result_settings(stage, layout.settings).items()
                        if rec_s.get(k) != v}
                problems.append(f"{video} {stage}: the existing output in {layout.rel(out)} was made "
                                f"with different settings (recorded, now): {diff}. Choose "
                                f"'overwrite' or 'new_run' to make a new one.")
            elif (is_complete(out) and choices.get(video) == "reuse" and stage in validators
                  and validators[stage](out, layout.settings[stage])):
                item["action"] = "blocked"
                problems.append(f"{video} {stage}: the existing output in {layout.rel(out)} is "
                                f"marked complete but fails its check: "
                                f"{'; '.join(validators[stage](out, layout.settings[stage]))}. "
                                f"Choose 'overwrite' to run it again.")
            elif is_complete(out) and choices.get(video) == "reuse":
                if any(a == "run" for a in upstream):
                    item["action"] = "keep-stale"
                    item["notes"].append("an input is re-run in this session; kept as you chose "
                                         "'reuse', so it will be out of date")
                else:
                    item["action"] = "reuse"
                    item["notes"] += stale_reasons(layout, out)
            elif (choices.get(video) == "reuse" and not is_complete(out)
                  and stage in resumable and resumable[stage](out)
                  and not any(a == "run" for a in upstream)):
                item["action"] = "resume"
                item["notes"].append("incomplete run with a checkpoint: training continues from it")
            else:
                item["action"] = "run"
                if out.exists() and any(out.iterdir()):
                    item["notes"].append("existing folder will be cleared"
                                         + ("" if is_complete(out) else " (incomplete)"))
                    deps = [layout.rel(d) for d in dependents(layout, video, out)]
                    if deps:
                        item["notes"].append("these outputs will be OUT OF DATE: " + ", ".join(deps))
            plan[key] = item
    return plan, problems


def print_plan(layout, plan, videos):
    print("\nRun plan:")
    for stage in STAGES:
        for video in videos:
            item = plan[(stage, video)]
            if item["action"] == "off":
                continue
            print(f"  {stage:7s} {video:16s} {item['action']:10s} {layout.rel(item['out'])}")
            for n in item.get("notes", []):
                print(f"  {'':7s} {'':16s} {'':10s} ! {n}")
    off = [s for s in STAGES if all(plan[(s, v)]["action"] == "off" for v in videos)]
    if off:
        print(f"  (turned off: {', '.join(off)})")


# --------------------------------------------------------------------------- execution

def execute(layout, plan, videos, settings, stage_fns, validators, versions, video_paths,
            stages=STAGES, status=None):
    """Run the plan for `stages` across all videos. A failure blocks that video's later stages
    but the other videos continue. Returns {(stage, video): status} (updated in place)."""
    status = {} if status is None else status
    for stage in stages:
        for video in videos:
            item = plan[(stage, video)]
            act = item["action"]
            failed_input = [n for n in item.get("inputs", {}) if status.get((n, video)) == "failed"]
            if act in ("run", "resume", "returned", "reuse", "keep-stale") and failed_input:
                status[(stage, video)] = "failed"
                print(f"\n[{stage} | {video}] skipped: input {failed_input} failed")
                continue
            if act == "returned":
                problems = validate_returned(layout, stage, item, settings, validators.get(stage))
                if problems:
                    raise PipelineStop(f"Returned {stage} output for {video} is not usable:\n  - "
                                       + "\n  - ".join(problems)
                                       + f"\nFolder: {item['out']}")
                print(f"\n[{stage} | {video}] returned output validated: {layout.rel(item['out'])}")
                status[(stage, video)] = "done"
            elif act in ("reuse", "keep-stale"):
                print(f"\n[{stage} | {video}] reusing {layout.rel(item['out'])}")
                status[(stage, video)] = "done"
            elif act in ("run", "resume"):
                status[(stage, video)] = _run_one(layout, stage, video, item, settings,
                                                  stage_fns[stage], versions, video_paths,
                                                  clear=(act == "run"))
            else:
                if act in ("external", "blocked"):
                    why = ("handed off; see the instructions at the end" if act == "external"
                           else "waits for a handed-off or missing input")
                    print(f"\n[{stage} | {video}] {act}: {why}")
                status[(stage, video)] = act
    return status


def _run_one(layout, stage, video, item, settings, fn, versions, video_paths, clear=True):
    out = item["out"]
    print(f"\n[{stage} | {video}] {'->' if clear else 'resuming in'} {layout.rel(out)}")
    if clear and out.exists():
        safe_clear(layout, out)
    started = now()
    write_record(layout, out, stage, video, settings, item["inputs"], "running",
                 versions, started=started)
    ctx = dict(video=video, out_dir=out, inputs=item["inputs"], settings=settings[stage],
               all_settings=settings, layout=layout, video_path=video_paths.get(video))
    try:
        results = fn(ctx) or {}
    except PipelineStop:
        raise
    except Exception as e:
        traceback.print_exc()
        print(f"[{stage} | {video}] FAILED: {type(e).__name__}: {e}")
        return "failed"
    write_record(layout, out, stage, video, settings, item["inputs"], "complete",
                 versions, results=results, started=started)
    return "done"


# --------------------------------------------------------------------------- handoff

def validate_returned(layout, stage, item, settings, validator=None):
    """Checks a stage output that was produced elsewhere and copied back."""
    out = item["out"]
    rec = read_record(out)
    if not rec:
        return [f"no {RECORD_NAME} in the returned folder"]
    problems = []
    if rec.get("status") != "complete":
        problems.append(f"status is {rec.get('status')!r}, not 'complete' (the run did not finish)")
    expected = result_settings(stage, settings)
    if rec.get("result_settings") != expected:
        problems.append(f"settings differ: returned {rec.get('result_settings')}, "
                        f"expected {expected}")
    for name, d in item["inputs"].items():
        got = rec.get("inputs", {}).get(name, {}).get("fingerprint")
        if got != fingerprint(d):
            problems.append(f"it was made from a different {name} output than the one here "
                            f"(fingerprint {got} vs {fingerprint(d)})")
    if validator:
        problems += validator(out, settings[stage])
    return problems


def write_handoff(layout, plan, videos, settings, take_files):
    """Write the manifest for every 'external' item and return printable instructions.

    take_files: {stage: fn(input_dirs) -> list of paths the external run needs}.
    """
    items = []
    for stage in STAGES:
        for video in videos:
            it = plan[(stage, video)]
            if it["action"] != "external":
                continue
            needed = take_files[stage](it["inputs"])
            items.append(dict(
                stage=stage, video=video, out=layout.rel(it["out"]),
                inputs={n: layout.rel(d) for n, d in it["inputs"].items()},
                take=[layout.rel(p) for p in needed],
                settings=settings[stage],
                all_settings=settings,
                quick_test=layout.quick_test))
    manifest = dict(created_at=now(), quick_test=layout.quick_test, items=items)
    layout.handoff_dir.mkdir(parents=True, exist_ok=True)
    mpath = layout.handoff_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, default=str))

    take = sorted({p for it in items for p in it["take"]} | {layout.rel(mpath)})
    named = sorted({layout.run_names[i["video"]] for i in items if layout.run_names.get(i["video"])})
    lines = [
        f"{len(items)} stage run(s) were handed off: "
        + ", ".join(f"{i['stage']} ({i['video']})" for i in items),
        "",
        "1. Copy these into <your Drive project root>/data_unified/, keeping the same paths:",
        *[f"     data_unified/{p}" for p in take],
        "2. Open scripts_unified/full_pipeline_colab.ipynb in Colab, set HANDOFF_ONLY = True in",
        "   its config cell, set PROJECT_ROOT, and run all cells. It runs only these stages.",
        "3. Copy each result folder back to the same place on this machine:",
        *[f"     data_unified/{i['out']}/   (whole folder)" for i in items],
        "4. Re-run this notebook with the same config. Choose 'reuse' at the existing-data prompt;",
        "   the returned files are validated before the pipeline continues.",
    ]
    if named:
        lines.append(f"   This was a named run: set RUN_NAME = {named[0]!r} in the config cell "
                     f"before re-running." if len(named) == 1 else
                     f"   Named runs per video: {', '.join(named)}; resume one video at a time "
                     f"with RUN_NAME set and VIDEOS = that video.")
    return "\n".join(lines)


def read_handoff(layout):
    p = layout.handoff_dir / "manifest.json"
    return json.loads(p.read_text()) if p.is_file() else None


def handoff_stages(root, quick_test):
    """Stages listed in the manifest (empty if there is none)."""
    p = paths.Layout(root, {"mesh": {"source": "sparse"}}, quick_test).handoff_dir / "manifest.json"
    return sorted({i["stage"] for i in json.loads(p.read_text())["items"]}) if p.is_file() else []


def run_handoff(root, quick_test, stage_fns, versions=None, existing_preset="ask",
                skip_stages=()):
    """External side of a handoff: run exactly the stages listed in the manifest.

    Reads data_unified/[_quick_test/]_handoff/manifest.json under root, checks the copied inputs,
    runs each item into the same relative folder, and prints what to copy back.
    skip_stages: stages this machine cannot run (e.g. no GPU); they are reported, not run.
    """
    probe = paths.Layout(root, {"mesh": {"source": "sparse"}}, quick_test)
    mpath = probe.handoff_dir / "manifest.json"
    if not mpath.is_file():
        other = paths.Layout(root, {"mesh": {"source": "sparse"}}, not quick_test).handoff_dir
        hint = (f"\nThere is one at {other / 'manifest.json'}: set QUICK_TEST = {not quick_test}."
                if (other / "manifest.json").is_file() else "")
        raise PipelineStop(f"No handoff manifest at {mpath}.\nCopy data_unified/ files as the "
                           f"local notebook listed, including the manifest.{hint}")
    manifest = json.loads(mpath.read_text())
    print(f"Handoff from {manifest['created_at']}: "
          + ", ".join(f"{i['stage']} ({i['video']})" for i in manifest["items"]))
    done, skipped, failed = [], [], []
    for it in manifest["items"]:
        stage, video = it["stage"], it["video"]
        if stage in skip_stages:
            skipped.append(it)
            print(f"\n[{stage} | {video}] skipped: this runtime cannot run it (see above)")
            continue
        layout = paths.Layout(root, it["all_settings"], it["quick_test"])
        out = layout.from_rel(it["out"])
        inputs = {n: layout.from_rel(r) for n, r in it["inputs"].items()}
        missing = [f"data_unified/{t}" for t in it["take"] if not layout.from_rel(t).exists()]
        if missing:
            raise PipelineStop(f"{stage} ({video}): these copied inputs are missing here:\n  "
                               + "\n  ".join(missing))
        if out.exists() and any(out.iterdir()):
            state = "complete" if is_complete(out) else "incomplete"
            choice = ask(f"{stage} ({video}) already has a {state} output at {out}. "
                         f"What should happen?",
                         {"reuse": "keep it (skip this item)",
                          "overwrite": "delete it and run again",
                          "stop": "stop without changing anything"}, existing_preset)
            if choice == "stop":
                raise PipelineStop("Stopped; nothing was changed.")
            if choice == "reuse":
                done.append(it)
                continue
        item = dict(out=out, inputs=inputs)
        st = _run_one(layout, stage, video, item, it["all_settings"], stage_fns[stage],
                      versions or {}, {})
        (done if st == "done" else failed).append(it)
    print("\nCopy these folders back to the same place on the local machine:")
    for it in done:
        print(f"  data_unified/{it['out']}/")
    if skipped or failed:
        raise PipelineStop("Not run: " + ", ".join(f"{i['stage']} ({i['video']})"
                                                     for i in skipped + failed))
    return done


# --------------------------------------------------------------------------- session

class Session:
    """One pipeline run, driven from a notebook: prepare() once, run_stage() per stage, finish().

    stage_fns:  {stage: fn(ctx) -> results dict}
    validators: {stage: fn(out_dir, stage_settings) -> list of problems}
    take_files: {stage: fn(input_dirs) -> paths an external run needs} (heavy stages)
    where_help: {stage: text explaining local vs external} (heavy stages)
    is_external_runner: True in the Colab notebook (it never hands stages off itself)
    """

    def __init__(self, config, root, stage_fns, validators=None, take_files=None,
                 where_help=None, versions=None, is_external_runner=False, resumable=None):
        self.config = config
        self.root = Path(root)
        self.stage_fns = stage_fns
        self.validators = validators or {}
        self.take_files = take_files or {}
        self.where_help = where_help or {}
        self.versions = versions or {}
        self.is_external_runner = is_external_runner
        self.resumable = resumable or {}
        self.status = {}

    def prepare(self):
        cfg = self.config
        self.settings = build_settings(cfg)
        available = paths.list_videos(self.root)
        if not available:
            raise PipelineStop(f"No videos found in {self.root / 'source' / 'videos'}. "
                               f"Add your videos there ({', '.join(sorted(paths.VIDEO_EXTS))}).")
        try:
            self.videos = paths.select_videos(cfg.get("VIDEOS", "all"), available)
        except ValueError as e:
            raise PipelineStop(str(e)) from None
        self.video_paths = {v: available[v] for v in self.videos}
        self.enabled = {s: bool(self.settings[s].get("enabled", True)) for s in STAGES}
        run_name = cfg.get("RUN_NAME")
        if run_name is not None:
            run_name = ask_text("RUN_NAME", run_name)          # validates the characters
        self.layout = paths.Layout(self.root, self.settings, cfg.get("QUICK_TEST", False),
                                   run_names={v: run_name for v in self.videos} if run_name else None,
                                   parent_run=cfg.get("PARENT_RUN"))
        if run_name:
            print(f"Run:     {run_name} (stages not run in this session are read from "
                  f"{cfg.get('PARENT_RUN') or 'the default run'} if this run lacks them)")
        mode = "QUICK TEST (outputs kept separate)" if self.layout.quick_test else "full run"
        print(f"Mode:    {mode}\nVideos:  {', '.join(self.videos)}\n"
              f"Outputs: {self.layout.data_dir}\n"
              f"Stages:  {', '.join(s for s in STAGES if self.enabled[s]) or '(none)'}")

        manifest = read_handoff(self.layout)
        waiting = [i for i in (manifest or {}).get("items", [])
                   if not is_complete(self.layout.from_rel(i["out"]))]
        if waiting and not self.is_external_runner:
            print(f"\nA handoff from {manifest['created_at']} is still waiting for: "
                  + ", ".join(f"{i['stage']} ({i['video']}) -> data_unified/{i['out']}"
                              for i in waiting))

        self.where = {s: "local" for s in STAGES}
        if not self.is_external_runner:
            for s in HEAVY_STAGES:
                if self.enabled[s]:
                    self.where[s] = decide_where(s, self.settings[s].get("where", "ask"),
                                                 self.where_help.get(s, ""))

        self.choices = decide_existing(self.layout, self.videos, self.enabled,
                                       cfg.get("EXISTING_DATA", "ask"), cfg.get("NEW_RUN_NAME"))
        self.plan, problems = build_plan(self.layout, self.videos, self.enabled, self.where,
                                         self.choices, self.video_paths, self.resumable,
                                         self.validators)
        print_plan(self.layout, self.plan, self.videos)
        if problems:
            raise PipelineStop("Missing inputs for enabled stages:\n  - " + "\n  - ".join(problems)
                               + "\nTurn those stages on, or produce the inputs first.")
        return self

    def stages_to_run(self):
        """Stages with at least one 'run' item (these need their packages installed here)."""
        return [s for s in STAGES
                if any(self.plan[(s, v)]["action"] in ("run", "resume") for v in self.videos)]

    def run_stage(self, stage):
        if all(self.plan[(stage, v)]["action"] == "off" for v in self.videos):
            print(f"{stage}: turned off in the config cell.")
            return
        execute(self.layout, self.plan, self.videos, self.settings, self.stage_fns,
                self.validators, self.versions, self.video_paths, stages=[stage],
                status=self.status)

    def finish(self):
        print("\nSummary:")
        for v in self.videos:
            row = [f"{s}={self.status.get((s, v), self.plan[(s, v)]['action'])}" for s in STAGES]
            print(f"  {v:16s} " + "  ".join(row))
        failed = [k for k, st in self.status.items() if st == "failed"]
        if any(self.plan[k]["action"] == "external" for k in self.plan):
            text = write_handoff(self.layout, self.plan, self.videos, self.settings,
                                 self.take_files)
            raise PipelineStop(text)
        if failed:
            raise PipelineStop("These stages failed (details above): "
                               + ", ".join(f"{s} ({v})" for s, v in failed))
        print("\nAll enabled stages finished.")
