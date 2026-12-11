"""Unified CLI for validating, ingesting, rendering and previewing RSI-Compass Leaderboard."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leaderboard.aggregate import (
    DEFAULT_ENTRIES_DIR,
    DEFAULT_REGISTRY,
    build_snapshot,
    load_leaderboard,
)
from leaderboard.ingest import ingest_posttrain_campaign, ingest_trial
from leaderboard.render import (
    DEFAULT_README,
    DEFAULT_SITE_DIR,
    render_all,
    render_latex_evolution_results,
    render_latex_main_results,
    render_markdown,
)


def _cmd_validate(args: argparse.Namespace) -> int:
    loaded = load_leaderboard(registry_path=args.registry, entries_dir=args.entries_dir)
    for task in loaded.registry.tasks:
        if task.source_kind == "harbor_repo" and task.repo_path:
            task_dir = ROOT / task.repo_path
            if not (task_dir / "task.toml").is_file():
                raise SystemExit(f"Registered harbor_repo task missing task.toml: {task.repo_path}")
    snapshot = build_snapshot(loaded)
    stats = snapshot["stats"]
    print(
        f"OK leaderboard: {stats['family_count']} families, {stats['task_count']} tasks "
        f"({stats['harbor_task_count']} harbor_repo), {stats['research_system_count']} research "
        f"systems, {stats['evolution_entry_count']} evolution entries"
    )
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    loaded = load_leaderboard(registry_path=args.registry, entries_dir=args.entries_dir)
    snapshot = build_snapshot(loaded)
    if args.format == "all":
        written = render_all(
            registry_path=args.registry,
            entries_dir=args.entries_dir,
            readme_path=args.readme,
            site_dir=args.site_dir,
            check=args.check,
        )
        verb = "OK (up to date)" if args.check else "Rendered"
        print(f"{verb}: " + ", ".join(str(p) for p in written))
        return 0
    if args.format == "markdown":
        text = render_markdown(snapshot)
        if args.check:
            if not args.readme.is_file() or args.readme.read_text(encoding="utf-8") != text:
                raise SystemExit(f"Stale Markdown leaderboard: {args.readme}")
            print(f"OK (up to date): {args.readme}")
        elif args.stdout:
            sys.stdout.write(text)
        else:
            args.readme.write_text(text, encoding="utf-8")
            print(f"Rendered: {args.readme}")
        return 0
    if args.format == "site":
        render_all(
            registry_path=args.registry,
            entries_dir=args.entries_dir,
            readme_path=args.readme,
            site_dir=args.site_dir,
            check=args.check,
        )
        print(f"{'OK' if args.check else 'Rendered'} site data in {args.site_dir}")
        return 0
    # latex
    main_tex = render_latex_main_results(snapshot)
    evo_tex = render_latex_evolution_results(snapshot, base_system_id=args.base_system)
    if args.latex_dir is not None:
        args.latex_dir.mkdir(parents=True, exist_ok=True)
        main_out = args.latex_dir / "main_results.tex"
        evo_out = args.latex_dir / "r_evolution_results.tex"
        main_out.write_text(main_tex, encoding="utf-8")
        evo_out.write_text(evo_tex, encoding="utf-8")
        print(f"Rendered LaTeX tables: {main_out}, {evo_out}")
    else:
        sys.stdout.write(main_tex + "\n" + evo_tex)
    return 0


def _cmd_ingest_trial(args: argparse.Namespace) -> int:
    target, payload = ingest_trial(
        trial_dir=args.trial,
        task_id=args.task_id,
        system_id=args.system_id,
        method_id=args.method_id,
        method_name=args.method_name,
        display_name=args.display_name,
        harness=args.harness,
        model=args.model,
        evaluation_dir=args.evaluation_dir,
        audit_dir=args.audit_dir,
        cost_usd=args.cost_usd,
        gpu_hours=args.gpu_hours,
        notes=args.notes,
        registry_path=args.registry,
        entries_dir=args.entries_dir,
        write=args.write,
    )
    if args.write:
        print(f"Updated {target}")
    else:
        print(f"# Dry-run preview for {target} (pass --write to save)")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_ingest_campaign(args: argparse.Namespace) -> int:
    updates = ingest_posttrain_campaign(
        campaign_dir=args.campaign,
        system_id=args.system_id,
        method_id=args.method_id,
        method_name=args.method_name,
        group_filter=args.group,
        display_name=args.display_name,
        harness=args.harness,
        model=args.model,
        registry_path=args.registry,
        entries_dir=args.entries_dir,
        write=args.write,
    )
    if args.write:
        for path, _ in updates:
            print(f"Updated {path}")
    else:
        for path, payload in updates:
            print(f"# Dry-run preview for {path} (pass --write to save)")
            print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    site_dir = args.site_dir.resolve()
    if not (site_dir / "index.html").is_file():
        raise SystemExit(f"Missing site index.html under {site_dir}")
    handler = partial(SimpleHTTPRequestHandler, directory=str(site_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving RSI-Compass Leaderboard at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--entries-dir", type=Path, default=DEFAULT_ENTRIES_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate registry, entries and protocol constraints")
    p_val.set_defaults(func=_cmd_validate)

    p_ren = sub.add_parser("render", help="Render Markdown, LaTeX and static site data")
    p_ren.add_argument("--format", choices=("all", "markdown", "latex", "site"), default="all")
    p_ren.add_argument("--check", action="store_true", help="Fail if generated files are stale")
    p_ren.add_argument("--stdout", action="store_true", help="Print Markdown output to stdout")
    p_ren.add_argument("--readme", type=Path, default=DEFAULT_README)
    p_ren.add_argument("--site-dir", type=Path, default=DEFAULT_SITE_DIR)
    p_ren.add_argument(
        "--base-system",
        default="claude-code__glm-5.3-flash",
        help="Base R0 system_id for LaTeX evolution tables",
    )
    p_ren.add_argument("--latex-dir", type=Path, help="Optional directory to write LaTeX files")
    p_ren.set_defaults(func=_cmd_render)

    p_ing = sub.add_parser("ingest", help="Import Harbor trial or campaign artifacts")
    ing_sub = p_ing.add_subparsers(dest="ingest_kind", required=True)

    p_trial = ing_sub.add_parser("trial", help="Ingest one Harbor trial directory")
    p_trial.add_argument("--trial", type=Path, required=True)
    p_trial.add_argument("--task-id", required=True)
    p_trial.add_argument("--system-id", required=True)
    p_trial.add_argument("--method-id", help="If set, record as Tier 1 evolution entry")
    p_trial.add_argument("--method-name")
    p_trial.add_argument("--display-name")
    p_trial.add_argument("--harness")
    p_trial.add_argument("--model")
    p_trial.add_argument("--evaluation-dir", type=Path)
    p_trial.add_argument("--audit-dir", type=Path)
    p_trial.add_argument("--cost-usd", type=float)
    p_trial.add_argument("--gpu-hours", type=float)
    p_trial.add_argument("--notes")
    p_trial.add_argument("--write", action="store_true")
    p_trial.set_defaults(func=_cmd_ingest_trial)

    p_camp = ing_sub.add_parser("campaign", help="Ingest a Posttrain campaign directory")
    p_camp.add_argument("--campaign", type=Path, required=True)
    p_camp.add_argument("--system-id", required=True)
    p_camp.add_argument("--method-id", default="skills-evolve")
    p_camp.add_argument("--method-name", default="Skills Evolve")
    p_camp.add_argument("--group", help="Group name when summary.json has multiple rows")
    p_camp.add_argument("--display-name")
    p_camp.add_argument("--harness")
    p_camp.add_argument("--model")
    p_camp.add_argument("--write", action="store_true")
    p_camp.set_defaults(func=_cmd_ingest_campaign)

    p_srv = sub.add_parser("serve", help="Serve the static leaderboard web UI locally")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--site-dir", type=Path, default=DEFAULT_SITE_DIR)
    p_srv.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
