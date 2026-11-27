"""Command-line interface.

    python -m policy_rag.cli ingest [--force]
    python -m policy_rag.cli ask "How many WFH days do I get?" --user emp_in
    python -m policy_rag.cli chat --user emp_in
    python -m policy_rag.cli report                # governance lifecycle report
    python -m policy_rag.cli audit [--verify]
    python -m policy_rag.cli eval [--set holdout] [--judge claude]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from datetime import date
from pathlib import Path

from policy_rag.config import PROJECT_ROOT, load_settings


def _print_response(resp, verbose: bool = False) -> None:
    print(f"\n[{resp.status.value} | {resp.intent.value} | {resp.latency_ms} ms]")
    print(resp.answer)
    for c in resp.citations:
        print(f"  [{c.index}] {c.title} ({c.doc_id} v{c.version}) > {c.section} | effective {c.effective_date} | {c.url}")
    for n in resp.conflicts:
        print(f"  conflict on '{n.topic}': {n.winner} applies over {', '.join(n.overridden)} - {n.reason}")
    for w in resp.warnings:
        print(f"  warning: {w}")
    if verbose:
        print(f"  standalone: {resp.standalone_query}\n  sub-queries: {resp.sub_queries}")
        for r in resp.retrieved:
            print(f"  - {r['chunk_id']:<26} {r['scores']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="policy-rag", description="Enterprise Policy Intelligence platform")
    parser.add_argument("--config", help="path to settings.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="build or incrementally update the index")
    p.add_argument("--force", action="store_true", help="full rebuild")

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("--user", default="emp_in")
    p.add_argument("--as-of", help="YYYY-MM-DD for point-in-time answers")

    p = sub.add_parser("chat", help="interactive multi-turn chat")
    p.add_argument("--user", default="emp_in")

    p = sub.add_parser("report", help="governance lifecycle report")
    p.add_argument("--as-of")

    p = sub.add_parser("audit", help="show / verify the audit log")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--event")
    p.add_argument("--limit", type=int, default=20)

    p = sub.add_parser("eval", help="run the evaluation suite")
    p.add_argument("--set", default="golden", choices=["golden", "holdout"])
    p.add_argument("--judge", choices=["claude"], help="add Claude-as-judge metrics")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings(args.config)

    if args.cmd == "ingest":
        from policy_rag.ingestion.indexer import Indexer

        _, rep = Indexer(settings).build(force=args.force)
        print(json.dumps({"documents": rep.n_documents, "chunks": rep.n_chunks, "embedder": rep.embedder,
                          "added": rep.diff.added, "updated": rep.diff.updated, "removed": rep.diff.removed,
                          "unchanged": len(rep.diff.unchanged), "rejected": rep.rejected,
                          "pii_documents": rep.pii_documents}, indent=2))
        return 0

    if args.cmd == "report":
        from policy_rag.governance.registry import DocumentRegistry
        from policy_rag.ingestion.indexer import Indexer

        Indexer(settings).load_or_build()
        reg = DocumentRegistry.load(settings.path("index_dir") / "registry.json")
        as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
        rep = reg.governance_report(as_of, int(settings.get("governance", "expiry_warning_days", 45)))
        for section in ("active", "expiring_soon", "expired", "superseded", "pending_approval", "not_yet_effective"):
            print(f"\n{section.upper().replace('_', ' ')} ({len(rep[section])})")
            for r in rep[section]:
                print(f"  {r['key']:<22} {r['title']:<40} exp {r['expiry_date']}  owner {r['owner']}"
                      + (f"  PII:{','.join(r['pii'])}" if r["pii"] else ""))
        return 0

    if args.cmd == "audit":
        from policy_rag.governance.audit import AuditLog

        log = AuditLog(settings.path("audit_log"))
        if args.verify:
            ok, bad = log.verify()
            print("audit chain OK" if ok else f"audit chain BROKEN at line {bad}")
            return 0 if ok else 1
        for row in log.read(args.event, args.limit):
            print(json.dumps({k: row[k] for k in ("ts", "event", "actor", "details")}, default=str))
        return 0

    from policy_rag.pipeline import PolicyAssistant

    assistant = PolicyAssistant(settings)

    if args.cmd == "ask":
        as_of = date.fromisoformat(args.as_of) if args.as_of else None
        _print_response(assistant.ask(args.question, args.user, as_of=as_of), args.verbose)
        return 0

    if args.cmd == "chat":
        session = str(uuid.uuid4())
        user = assistant.get_user(args.user)
        print(f"Chatting as {user.name} ({', '.join(user.roles)}, {user.department}, {user.region}). Ctrl-D to exit.")
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if q:
                _print_response(assistant.ask(q, args.user, session_id=session), args.verbose)

    if args.cmd == "eval":
        from policy_rag.evaluation.metrics import LLMJudge
        from policy_rag.evaluation.runner import run_eval

        judge = None
        if args.judge == "claude":
            from policy_rag.generation.llm import ClaudeClient

            judge = LLMJudge(ClaudeClient(settings.get("llm", "model")), settings.get("llm", "fast_model"))
        out = PROJECT_ROOT / "eval" / "results" / ("" if args.set == "golden" else args.set)
        summary = run_eval(assistant, PROJECT_ROOT / "eval" / f"{args.set}_set.jsonl", out, judge)
        print((out / "report.md").read_text())
        failed = [m for m, g in summary["gates"].items() if g["pass"] is False]
        if failed:
            print("FAILED GATES: " + ", ".join(failed), file=sys.stderr)
            return 1
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
