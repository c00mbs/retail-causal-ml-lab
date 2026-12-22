# Security Policy

## Scope and posture

- **No third-party runtime dependencies.** The lab runs on the Python
  standard library only, which removes the dependency supply-chain surface
  entirely. `requirements.lock` documents this; adding any dependency
  requires an exact pin and a note here.
- **No real data.** All data is synthetic and generated in-process from a
  seed. No personal, customer, or store data is read, stored, or transmitted.
  There is no network access anywhere in the codebase.
- **No secrets.** The project needs no API keys or credentials. Never commit
  a `.env` file (it is gitignored); `config.example.json` contains only
  non-sensitive modeling hyperparameters.
- **Input validation.** Configuration is validated at the boundary
  (`LabConfig.validate`): unknown keys and out-of-range values fail loudly
  at startup rather than silently corrupting a run.
- **Container.** The Dockerfile runs as a non-root user with a healthcheck.

## Reporting a vulnerability

Open a private security advisory on the repository, or contact the
maintainer directly. Please do not file public issues for security reports.
Expect an acknowledgement within a few days; fixes land with a regression
test and a CHANGELOG entry.

## Supported versions

The latest release on the default branch is supported.
