Git Commit / PR Agent

This repository contains a small CLI tool that generates concise commit messages or Pull Request summaries
from local git diffs using an LLM (OpenAI by default).

Files added:
- gitmsggen.py: Main Python CLI tool.
- requirements.txt: Optional dependencies (openai, requests).

Quick start
-----------
1. Install requirements (optional if you use the HTTP fallback):

   pip install -r requirements.txt

2. Set your OpenAI API key in the environment:

   export OPENAI_API_KEY=your_key_here

3. Run against staged changes:

   ./gitmsggen.py --staged

4. Generate a PR summary for a range:

   ./gitmsggen.py --range main..feature-branch --pr

Pre-commit example
------------------
Place this at .git/hooks/prepare-commit-msg (make executable):

#!/usr/bin/env bash
MSG_FILE="$1"
COMMIT_SOURCE="$2"
COMMIT_SHA="$3"

if [[ "$COMMIT_SOURCE" == "" ]]; then
  SUGGESTION=$(python3 gitmsggen.py --staged --conventional 2>/dev/null)
  if [[ -n "$SUGGESTION" ]]; then
    echo "$SUGGESTION" > "$MSG_FILE"
  fi
fi

Notes
-----
- The script abridges diffs to avoid sending huge payloads. Adjust MAX_TOTAL_DIFF_LINES / MAX_HUNK_LINES in gitmsggen.py if you want more context.
- To use local models (llama.cpp, etc.) adapt the send_to_model_openai() function or add a backend switch.

Next steps I can do for you
---------------------------
- Open a pull request from the new branch to your default branch.
- Add GitHub Action to auto-fill PR descriptions.
- Add support for local LLM backends.

