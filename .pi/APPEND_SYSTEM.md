# Fork working agreement

This repository is a fork of `ilkersigirci/langgraph-openai-serve`. Upstream is
the source of truth for shared code; this fork keeps a small, documented set of
changes so upstream merges stay cheap.

## Fork-only surface

- `docs/fork/` documents every behaviour this fork changes relative to upstream.
- `.pi/` holds fork-local agent configuration and skills.
- Prefer new files for fork code. Touch an upstream file only when the change
  cannot live elsewhere, and keep the diff minimal.

## Working rules

- Before editing, decide whether the change belongs upstream. If it does, shape
  it so upstream could accept it and record the deviation in `docs/fork/`.
- Preserve the upstream public contract: OpenAI client compatibility, error
  shapes, and the `lgos` extension fields. Any deliberate deviation must be
  documented under `docs/fork/`.
- Follow `.agents/CODE_STYLE.md` and the test guidance in `tests/README.md`.
- Keep internal notes out of tracked paths: they live under `temp/`
  (gitignored) and never enter git.

## Merging upstream

- Use the `merge-upstream` skill for upstream merges. Resolve conflicts by
  discussing them with the user before editing, and do not commit or push
  unless asked.

## Security

This repository is public. Anything committed is world-readable forever,
including git history.

- Never commit credentials, API keys, tokens, private hostnames, personal
  absolute paths, production logs, or internal project names.
- Never commit downstream business logic, requirement documents, or
  internal workflow descriptions.
- Never write to `.env*`, `.git/config`, `.git/hooks`, or `.vscode/`.
- Do not add internal requirement or handover notes to tracked paths; keep them
  under `temp/`.
- Do not force-push shared branches or rewrite published history without an
  explicit request.
- Ask before adding or changing `docs/explanation/design-choices.md`.
- Prefer generic examples (for example `support handbook`) over real downstream
  names, model IDs, or infrastructure details.
