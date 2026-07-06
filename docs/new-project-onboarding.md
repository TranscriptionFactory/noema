# New Project Onboarding Guide

## Scope

Use this guide when creating and populating a new project repo. Goal: make the project understandable, runnable, testable, and ready for focused development.

## 1. Define the project

Answer before writing much code:

- What problem does this project solve?
- Who is the intended user?
- What is the expected outcome?
- What is explicitly out of scope?
- How will success be measured?
- Who owns decisions, review, and deployment?

Example:

> This project builds a lightweight internal dashboard for tracking support-ticket volume by team. It is intended for support managers. Success means managers can view daily ticket volume without requesting manual reports.

## 2. Create the repo baseline

Recommended first steps:

1. Create a Git repository.
2. Add `README.md`.
3. Add `AGENTS.md` or contributor instructions if coding agents will work in the repo.
4. Add a license if needed.
5. Add `.gitignore`.
6. Add stack-specific dependency and config files.
7. Add `.env.example` if the project uses environment variables.
8. Make an initial commit.

Suggested structure:

```text
project-name/
├── README.md
├── AGENTS.md
├── docs/
├── src/
├── tests/
├── scripts/
├── config/
├── .env.example
└── .gitignore
```

## 3. Populate `README.md`

The README should orient a new contributor in minutes.

Include:

````markdown
# Project Name

## Overview

Brief description of what this project does.

## Goals

- Goal 1
- Goal 2
- Goal 3

## Tech Stack

- Language:
- Framework:
- Database:
- Deployment:
- Testing:

## Local Setup

```bash
git clone <repo-url>
cd <project-name>
<install command>
<run command>
```

## Common Commands

```bash
<test command>
<lint command>
<format command>
<build command>
```

## Project Structure

Brief explanation of main folders.

## Contributing

How to branch, commit, test, and open PRs.
````

## 4. Add contributor instructions

Create `AGENTS.md` or equivalent instructions for humans and AI agents.

Include:

- Setup command.
- Local development command.
- Test command.
- Lint/format/type-check commands.
- Coding style.
- File organization.
- Branch and commit conventions.
- Required checks before commit or PR.
- Architectural constraints.
- Areas that require approval before editing.

Example:

````markdown
# Contributor Instructions

## Setup

Run:

```bash
<install command>
```

## Development

Run locally:

```bash
<dev command>
```

## Tests

Run:

```bash
<test command>
```

## Rules

- Keep changes small.
- Add tests for behavior changes.
- Do not commit secrets.
- Follow existing style.
- Update docs when behavior changes.
````

## 5. Create core docs

Create a `docs/` directory.

Suggested docs:

```text
docs/
├── architecture.md
├── decisions.md
├── setup.md
├── deployment.md
├── testing.md
└── roadmap.md
```

### `architecture.md`

Explain:

- Main components.
- Data flow.
- External services.
- Important boundaries.
- Known tradeoffs.

### `decisions.md`

Record major choices:

```markdown
# Architecture Decisions

## YYYY-MM-DD: Chose PostgreSQL

Reason:
Alternatives considered:
Tradeoffs:
```

### `roadmap.md`

Track planned work:

```markdown
# Roadmap

## Now

- Initial setup
- Core feature

## Next

- Authentication
- Deployment

## Later

- Analytics
- Admin tools
```

## 6. Define development workflow

Recommended workflow:

1. Create a branch from `main`.
2. Make small focused changes.
3. Run tests locally.
4. Update docs if behavior changes.
5. Open a PR.
6. Review.
7. Merge after checks pass.

Branch examples:

```text
feat/user-login
fix/api-timeout
docs/setup-guide
refactor/config-loading
```

Commit format:

```text
Short description of change

Why the change was made
Follow-up or blocker if any
```

## 7. Populate the initial codebase

Start minimal.

Recommended order:

1. App entry point.
2. Config loading.
3. Logging.
4. Health check or smoke test.
5. First meaningful feature.
6. Tests.
7. Basic CI.

Avoid:

- Premature abstractions.
- Large speculative frameworks.
- Unused folders.
- Copy-pasted boilerplate.
- Secrets in code.

## 8. Add tests

Create a clear testing baseline.

Include:

- Unit tests.
- Integration tests where needed.
- Smoke test for app startup.
- CI test command.

Document:

````markdown
# Testing

Run all tests:

```bash
<test command>
```

Run one test:

```bash
<single-test command>
```
````

## 9. Add automation

Recommended automation:

- Formatting.
- Linting.
- Tests.
- Type checking if applicable.
- CI pipeline.

Merge checklist:

```markdown
Before merging:

- [ ] Tests pass
- [ ] Lint passes
- [ ] Docs updated
- [ ] No secrets committed
- [ ] Change is scoped
```

## 10. Manage environments and secrets

Create `.env.example`:

```bash
DATABASE_URL=
API_KEY=
LOG_LEVEL=info
```

Rules:

- Commit `.env.example`.
- Do not commit `.env`.
- Store secrets in a secure manager.
- Document where production secrets live.

## 11. Add deployment notes

Even early projects should explain deployment assumptions.

Include:

- Where it deploys.
- How to deploy.
- Required secrets.
- Rollback process.
- Monitoring/logging links.

Example:

````markdown
# Deployment

## Environment

- Staging:
- Production:

## Deploy

```bash
<deploy command>
```

## Rollback

```bash
<rollback command>
```
````

## 12. First milestone checklist

Before calling the project ready for development:

- [ ] Repository created
- [ ] README added
- [ ] Contributor instructions added
- [ ] Project structure created
- [ ] Local setup documented
- [ ] Test command works
- [ ] CI configured
- [ ] `.gitignore` added
- [ ] `.env.example` added
- [ ] Initial commit made
- [ ] Roadmap documented
- [ ] Ownership clarified

## 13. Recommended first commit

```bash
git add .
git commit -m "Initialize project structure

Add baseline docs, config, and development workflow

Next step: implement first project feature"
```

## Companion artifact

Use the interactive companion at [`new-project-onboarding.html`](new-project-onboarding.html) to track setup progress and generate a starter project brief.
