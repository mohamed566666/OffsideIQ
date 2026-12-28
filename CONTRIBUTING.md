# Contributing to OffsideIQ

Thanks for considering a contribution. OffsideIQ is a small, local-first computer-vision project, and clean
history is part of the product. Please follow the workflow below so every change is easy to review, test and release.

## 1. Set up the development environment

```bash
# Python 3.11 or 3.12
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-test.txt   # fast tests, no heavy ML runtimes
pip install -r requirements.txt        # full app; installs PyTorch and Ultralytics
python scripts/fetch_models.py         # one-time model download (~720 MB)
python -m pytest                       # 34 fast tests, no inference required
python app.py                          # run locally on http://127.0.0.1:8000
```

The fast test suite only needs `requirements-test.txt`. The full app additionally needs the model weights.

## 2. Branching model

`main` is always releasable and protected. Every change lands through a short-lived branch and a pull request.

| Branch prefix | Use for | Example |
| --- | --- | --- |
| `feat/<slug>` | New user-facing capability | `feat/batch-photo-review` |
| `fix/<slug>` | Bug fix | `fix/empty-ball-line-crash` |
| `perf/<slug>` | Performance improvement | `perf/cache-homography` |
| `docs/<slug>` | Documentation only | `docs/api-examples` |
| `test/<slug>` | Test coverage only | `test/manual-calibration` |
| `refactor/<slug>` | Internal restructuring | `refactor/calibration-context` |
| `chore/<slug>` | Tooling, dependencies, config | `chore/update-actions` |

Rules:

- Branch from an up-to-date `main`: `git switch main && git pull --ff-only && git switch -c feat/my-feature`.
- Keep branches focused and short-lived; one logical change per branch and pull request.
- Rebase on `main` rather than merging `main` into your branch: `git fetch origin && git rebase origin/main`.
- Squash-merge pull requests so `main` keeps a single, meaningful commit per change.
- Never rewrite `main`, never force-push `main`, never commit directly to `main`.

## 3. Commit messages — Conventional Commits

Every commit follows [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <subject>

<body: what changed and why>

<footer: BREAKING CHANGE / Refs / Closes>
```

- **Subject:** imperative mood, lowercase, no trailing period, 72 characters or fewer.
- **Body:** wrap at 72 characters; explain *why*, not just *what*. Use bullet points when helpful.
- **Scope:** optional but preferred. Use `engine`, `api`, `ui`, `demos`, `cli`, `docs`, `ci`, `release`, `deps`, `test`.
- **Breaking changes:** add `!` after the type/scope and a `BREAKING CHANGE:` footer.
- **Issues:** reference with `Closes #123` or `Refs #123` in the footer.

### Allowed types

| Type | When to use |
| --- | --- |
| `feat` | A new capability |
| `fix` | A bug fix |
| `docs` | Documentation only |
| `test` | Adding or improving tests |
| `refactor` | Production code change that neither fixes a bug nor adds a feature |
| `perf` | Performance improvement |
| `ci` | CI configuration and automation |
| `build` | Build system, packaging or dependency manifests |
| `chore` | Maintenance that does not touch production logic |
| `revert` | Reverting a previous commit |

### Examples

```text
feat(engine): apply manual offside line nudge to Monte Carlo replays

Propagate the manual line offset through the 200-replay uncertainty loop so
confidence and leaning stay consistent with the adjusted decision margin.

Refs #42
```

```text
fix(ui): keep line nudge when switching attacker on the same team

Negate the depth shift only when the new attacker changes the attack
direction, preserving the visual correction in the photo.
```

Avoid messages such as `update`, `fix bug`, `final`, `commit`, `changes` or `WIP`.

## 4. Pull request checklist

Use the pull request template. Before requesting review, confirm:

- [ ] The branch is rebased on `main` and contains one logical change.
- [ ] `python -m pytest` passes locally.
- [ ] `python -m compileall -q backend tests app.py scripts` passes.
- [ ] `node --check static/app.js` passes when JavaScript changed.
- [ ] Screenshots or a short recording are attached for UI changes.
- [ ] `README.md` and `CHANGELOG.md` are updated when behaviour changes.
- [ ] No model weights, virtual environments, uploaded photos or secrets are committed.
- [ ] Commit messages follow Conventional Commits.

CI must be green before merging. Pull requests are squash-merged; the PR title must also follow the
Conventional Commit format because it becomes the squash commit subject.

## 5. Release process

OffsideIQ follows [Semantic Versioning](https://semver.org/):

- **MAJOR** — incompatible API or workflow changes.
- **MINOR** — new backward-compatible capabilities.
- **PATCH** — backward-compatible fixes.

When preparing a release:

1. Update `VERSION` (for example `1.1.0`) and `CHANGELOG.md`; move items from `[Unreleased]` into a new version section.
2. Open a `chore/release-vX.Y.Z` pull request; merge after CI passes.
3. On `main`, create an annotated tag: `git tag -a vX.Y.Z -m "OffsideIQ vX.Y.Z"`.
4. Push the tag: `git push origin vX.Y.Z`.
5. Publish a GitHub Release from the tag using the matching changelog section as release notes.

## 6. Code style

- **Python:** 4 spaces, type hints where they clarify interfaces, small pure functions in `backend/engine/`.
- **JavaScript:** vanilla ES2020, no build step, 2 spaces, keep rendering logic in `static/app.js`.
- **CSS:** custom properties from `:root` in `static/styles.css`; no global framework.
- **Tests:** fast, deterministic and independent of downloaded model weights whenever possible.
- **Docs:** keep the tone precise and honest about limitations; never overstate accuracy.

## 7. Reporting issues and security

- Use the issue forms for bugs and feature requests; include OS, Python version, browser and reproduction steps.
- For security-sensitive reports, avoid posting exploit details publicly; contact the maintainer through the GitHub profile.
