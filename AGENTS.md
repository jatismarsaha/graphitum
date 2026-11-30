# Rules for AI coding agents (Claude Code, Antigravity, and others)

Read `CLAUDE.md`, `ARCHITECTURE.md` and `CONTRIBUTING.md` first. The rules below are binding for every agent.

## Clean-room rule (most important)
- Graphitum is public and released under the maintainer's name. **Never decompile, disassemble or reverse
  engineer OriginPro or any other commercial program, and never put anything derived from doing so into
  this repository**: no code, names, file-format details, icons, strings or "evidence" files.
- Build features only from public documentation, papers, textbooks and first principles.
- Local tooling folders (`.rea/`, `.mcp.json`, `.claude/`) are git-ignored and must stay out of commits.

## Working together
- Never push directly to `main`. Work on a branch named `agent/<agent-name>/<topic>` and open a pull request.
- Keep one topic per branch, so two agents never edit the same files at once.
- Before committing, run the tests that cover your change. CI on GitHub runs the full suite on macOS and
  Windows; don't push again while a run for your branch is still going (a new push cancels the old run).
- Never commit secrets, personal data or anything from outside this repository.
