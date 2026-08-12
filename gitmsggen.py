#!/usr/bin/env python3
"""
gitmsggen.py -- generate concise commit messages or PR summaries from local git diffs.

Usage examples:
  # Generate a one-line commit message for staged changes:
  ./gitmsggen.py --staged

  # Generate a PR summary for the diff between two branches:
  ./gitmsggen.py --range main..feature-branch --pr

  # Use conventional commits:
  ./gitmsggen.py --staged --conventional

  # Limit how many hunks per file are included in the LLM prompt
  ./gitmsggen.py --staged --max-hunks 2

Config:
  - By default the script uses the OpenAI API. Set OPENAI_API_KEY in your environment.
  - Optionally set OPENAI_MODEL (default: gpt-3.5-turbo).
  - You can adapt the send_to_model() function to call another local or remote LLM.

Install:
  pip install -r requirements.txt
  (requirements: openai (optional), requests)

Pre-commit hook example:
  Put this in .git/hooks/commit-msg or run the example in the README below.
"""

from __future__ import annotations
import argparse
import os
import shlex
import subprocess
import sys
import textwrap
import json
import re
from typing import List, Tuple, Dict, Optional

# Try to import openai; fall back to HTTP calls if not available
try:
    import openai
    OPENAI_PY_AVAILABLE = True
except Exception:
    OPENAI_PY_AVAILABLE = False

# Default model if using OpenAI
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

# Limits for abridging diffs to avoid sending massive payloads
MAX_TOTAL_DIFF_LINES = 3000        # total lines included in the prompt
MAX_FILE_HUNKS = 3                 # default max hunks per file
MAX_HUNK_LINES = 40                # truncate each hunk
MAX_FILES = 10                     # include only top changed files if many

CONTEXT_SIZE = 3  # context lines kept around hunks


def run_git_diff(staged: bool, range_spec: Optional[str], commit: Optional[str]) -> str:
    cmd = ["git", "diff", "--no-color"]
    if staged:
        cmd = ["git", "diff", "--staged", "--no-color"]
    elif range_spec:
        cmd = ["git", "diff", "--no-color", range_spec]
    elif commit:
        cmd = ["git", "show", "--no-color", commit]
    # else: default local unstaged diff
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        return out.decode("utf-8", errors="replace")
    except subprocess.CalledProcessError as e:
        print("git command failed:", e.output.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(2)


def split_diff_by_file(diff_text: str) -> List[Tuple[str, List[str]]]:
    """
    Split a unified diff text into a list of (file_header, lines[]).
    Each file header begins with 'diff --git'.
    """
    lines = diff_text.splitlines()
    files = []
    current_header = []
    current_lines = []
    in_diff = False
    for ln in lines:
        if ln.startswith("diff --git"):
            if in_diff:
                files.append(("\n".join(current_header), current_lines))
                current_header = []
                current_lines = []
            in_diff = True
            current_header.append(ln)
        else:
            if in_diff:
                current_lines.append(ln)
            else:
                # global header lines before first diff
                current_header.append(ln)
    if in_diff:
        files.append(("\n".join(current_header), current_lines))
    return files


def summarize_file_changes(header: str, lines: List[str]) -> Dict:
    """
    Produce a summary: filename, added, removed, hunks (each as list of lines)
    """
    # Attempt to extract filename from header lines (the 'a/...' 'b/...' patterns)
    m = re.search(r" a/([^\s]+) b/([^\s]+)", header)
    if m:
        filename = m.group(2)
    else:
        # fallback: look for '+++ b/...' pattern in lines
        filename = None
        for ln in lines[:10]:
            if ln.startswith("+++ "):
                filename = ln.split(" ", 1)[1].lstrip("b/")
                break
        if not filename:
            filename = "<unknown>"

    added = 0
    removed = 0
    hunks = []
    current_hunk = []
    in_hunk = False
    hunk_header = None
    for ln in lines:
        if ln.startswith("@@"):
            # start new hunk
            if in_hunk and current_hunk:
                hunks.append((hunk_header, current_hunk))
            hunk_header = ln
            current_hunk = [ln]
            in_hunk = True
            continue
        if in_hunk:
            current_hunk.append(ln)
        if ln.startswith("+") and not ln.startswith("+++"):
            added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            removed += 1

    if in_hunk and current_hunk:
        hunks.append((hunk_header, current_hunk))

    return {
        "filename": filename,
        "added": added,
        "removed": removed,
        "hunks": hunks,
        "header": header
    }


def abridge_diffs(file_summaries: List[Dict], max_files: int = MAX_FILES, max_hunks: int = MAX_FILE_HUNKS,
                  max_total_lines: int = MAX_TOTAL_DIFF_LINES) -> Tuple[str, List[Dict]]:
    """
    Build an abridged text representation to include in the prompt, and return the selected summaries.
    Strategy:
      - rank files by total changed lines (added+removed)
      - include up to max_files
      - per-file include up to max_hunks; per-hunk truncate to MAX_HUNK_LINES
      - stop when total lines exceed max_total_lines
    Returns (abridged_text, selected_file_summaries)
    """
    ranked = sorted(file_summaries, key=lambda s: s["added"] + s["removed"], reverse=True)
    selected = []
    lines_used = 0
    pieces = []
    for s in ranked:
        if len(selected) >= max_files:
            break
        file_changed = s["added"] + s["removed"]
        if file_changed == 0:
            # could be a mode or rename metadata, include with small note
            pieces.append(f"File: {s['filename']} (metadata change)")
            selected.append(s)
            continue
        # header summary
        pieces.append(f"File: {s['filename']} (+{s['added']} / -{s['removed']})")
        lines_used += 1
        # include hunks
        count = 0
        for hheader, hlines in s["hunks"]:
            if count >= max_hunks:
                break
            # prepare truncated hunk
            truncated = []
            # keep the hunk header
            truncated.append(hheader)
            # include max lines but keep context lines
            body_lines = hlines[1:]  # excluding header
            kept = body_lines[:MAX_HUNK_LINES]
            if len(body_lines) > MAX_HUNK_LINES:
                kept.append("... (hunk truncated)")
            # add with context size to improve readability
            truncated.extend(kept)
            piece_text = "\n".join(truncated)
            pieces.append("---")
            pieces.append(piece_text)
            lines_used += len(truncated) + 1
            count += 1
            if lines_used >= max_total_lines:
                break
        selected.append(s)
        if lines_used >= max_total_lines:
            break

    abridged = "\n".join(pieces)
    return abridged, selected


def build_prompt(abridged_diff: str, mode_pr: bool, conventional: bool, user_instructions: Optional[str] = None) -> str:
    """
    Build the LLM prompt instructing to produce a commit message or PR summary.
    Keep it concise and provide examples.
    """
    if mode_pr:
        instruction = (
            "You are an expert developer assistant. Given the abridged git diff below, produce a concise Pull Request"
            " summary in plain English. Include:\n"
            "- A short title (one line, ~50 characters) summarizing the primary change.\n"
            "- A brief description (2-4 bullet points or short paragraphs) explaining what changed and why,\n"
            "  including any important notes for reviewers (breaking changes, migration steps, risk).\n"
            "- If applicable, mark which files or components were most affected.\n"
        )
    else:
        instruction = (
            "You are an expert developer assistant. Given the abridged git diff below, produce a concise commit message.\n"
            "Requirements:\n"
            "- Provide a single-line subject (<= 72 characters). If --conventional was requested, output a conventional commit header like 'feat(parser): add support for X'.\n"
            "- Optionally add a short body (1-2 sentences) explaining the reasoning or important details.\n"
            "- Keep it concise and action-oriented.\n        "
        )

    if conventional:
        instruction += "\nUse Conventional Commits format (type(scope): subject). Choose an appropriate type: feat, fix, docs, chore, refactor, test, perf.\n"

    # Add heuristics about noise
    instruction += (
        "\nNotes:\n"
        "- Ignore unrelated whitespace changes and auto-formatter reflows when possible; focus on semantic changes.\n"
        "- If a single change is obviously a bugfix, suggest 'fix'. If it adds new behavior, suggest 'feat'.\n"
        "- If many tests changed or files only under tests/, consider 'test' or 'chore'.\n"
        "- If there are multiple independent changes, summarize the primary change and then mention others briefly.\n"
    )

    if user_instructions:
        instruction += "\nUser: " + user_instructions.strip() + "\n"

    prompt = f"{instruction}\n\nAbridged diff:\n{abridged_diff}\n\nOutput:"
    return prompt


def send_to_model_openai(prompt: str, model: str = DEFAULT_OPENAI_MODEL, temperature: float = 0.2, max_tokens: int = 512) -> str:
    """
    Send the prompt to OpenAI ChatCompletion API (chat-based). Falls back to HTTP if openai lib not installed.
    Requires OPENAI_API_KEY env var.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not set. Set it in your environment or adapt the script to another model.", file=sys.stderr)
        sys.exit(3)

    system_msg = {"role": "system", "content": "You are a concise commit message and PR summary generator."}
    user_msg = {"role": "user", "content": prompt}

    if OPENAI_PY_AVAILABLE:
        openai.api_key = api_key
        try:
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[system_msg, user_msg],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print("OpenAI API error:", e, file=sys.stderr)
            sys.exit(4)
    else:
        # fallback: call HTTP endpoint directly (simple)
        import requests
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        data = {
            "model": model,
            "messages": [system_msg, user_msg],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        try:
            r = requests.post(url, headers=headers, json=data, timeout=60)
            r.raise_for_status()
            j = r.json()
            return j["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print("OpenAI HTTP request failed:", e, file=sys.stderr)
            if r is not None:
                print("Response:", r.text, file=sys.stderr)
            sys.exit(5)


def basic_type_guess(file_summaries: List[Dict]) -> str:
    """
    Heuristic to pick a conventional commit type:
      - If only docs files changed -> docs
      - If tests changed -> test
      - If src code and additions -> feat (if adds) or fix (if removals dominate)
      - default: chore
    """
    total_added = sum(s["added"] for s in file_summaries)
    total_removed = sum(s["removed"] for s in file_summaries)
    filenames = [s["filename"] for s in file_summaries]
    if all(f.endswith((".md", ".rst")) or "docs/" in f for f in filenames):
        return "docs"
    if any("test" in f or f.endswith("_test.py") or f.endswith("Test.java") for f in filenames):
        return "test"
    # heuristics
    if total_added >= total_removed and total_added > 10:
        return "feat"
    if total_removed > total_added and total_removed > 5:
        return "refactor"
    if "CHANGELOG" in " ".join(filenames).upper():
        return "chore"
    # default
    return "chore"


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Generate commit messages or PR summaries from local git diffs.")
    parser.add_argument("--staged", action="store_true", help="Use staged changes (git diff --staged).")
    parser.add_argument("--range", dest="range_spec", help="Diff range (e.g., main..feature).")
    parser.add_argument("--commit", help="Show a single commit (git show COMMIT).")
    parser.add_argument("--pr", action="store_true", help="Generate a Pull Request summary instead of a commit message.")
    parser.add_argument("--conventional", action="store_true", help="Output a conventional commit header if generating commit message.")
    parser.add_argument("--max-hunks", type=int, default=MAX_FILE_HUNKS, help="Max hunks per file to include in prompt.")
    parser.add_argument("--max-files", type=int, default=MAX_FILES, help="Max files to include in prompt.")
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL, help="LLM model to use (OpenAI model name by default).")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--user-instructions", type=str, help="Additional instructions to include in the prompt.")
    parser.add_argument("--print-prompt", action="store_true", help="Print the final prompt (for debugging).")
    args = parser.parse_args(argv)

    diff_text = run_git_diff(args.staged, args.range_spec, args.commit)
    if not diff_text.strip():
        print("No differences found (empty diff).")
        sys.exit(0)

    files = split_diff_by_file(diff_text)
    if not files:
        print("Could not parse diff or diff contains no file-level changes.")
        print("Raw diff length:", len(diff_text))
        sys.exit(1)

    file_summaries = [summarize_file_changes(h, l) for (h, l) in files]
    abridged, selected = abridge_diffs(file_summaries, max_files=args.max_files, max_hunks=args.max_hunks)

    prompt = build_prompt(abridged, mode_pr=args.pr, conventional=args.conventional, user_instructions=args.user_instructions)
    if args.print_prompt:
        print("=== PROMPT ===")
        print(prompt)
        print("=== END PROMPT ===")

    # Auto-fill conventional type if requested and not specified by user
    if args.conventional:
        suggested_type = basic_type_guess(selected)
        # If the user didn't specify a scope, the model will choose; we can guide by adding a short prefix to the prompt
        prompt = f"(Prefer commit type: {suggested_type})\n\n" + prompt

    # Call LLM
    output = send_to_model_openai(prompt, model=args.model, temperature=args.temperature, max_tokens=args.max_tokens)

    # Post-process: trim and if conventional requested but no conventional found, try to nudge model
    if args.conventional:
        # if the output doesn't look like a conventional commit, warn and optionally re-run with stronger instruction
        if not re.match(r"^(feat|fix|docs|chore|refactor|test|perf)(\([^)]+\))?:", output, re.IGNORECASE):
            # attempt a quick re-call with stronger instruction
            nudged_prompt = "Format the commit as Conventional Commit: type(scope): subject\n\n" + prompt
            try:
                output2 = send_to_model_openai(nudged_prompt, model=args.model, temperature=0.0, max_tokens=args.max_tokens)
                if re.match(r"^(feat|fix|docs|chore|refactor|test|perf)(\([^)]+\))?:", output2, re.IGNORECASE):
                    output = output2
            except Exception:
                pass

    # Final output
    print(output)


if __name__ == "__main__":
    main()
