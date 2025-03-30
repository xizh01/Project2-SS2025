# Projekt 2 SS25

### Planning

```mermaid

gantt
    title Project plan
    dateFormat  YYYY-MM-DD
    section exercises
    Label test data           :active,   des1, 2025-03-27, 2025-04-11
    Test models               :active,   des1, 2025-04-11, 2025-04-25
    section Milestones
    Familiarization with topic: milestone, 2025-04-11

```

## Use UV (Python package and project manager)

<p>Documentation: <a>https://docs.astral.sh/uv/</a></p>
<p>How to install: <a>https://docs.astral.sh/uv/getting-started/installation/</a></p>

- **Download project dependencys**:
  Go into project folder and type

```bash
uv sync
```

- **Add new dependency to project:**

```bash
uv add dependency_name
```
