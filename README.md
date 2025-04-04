# Projekt 2 SS25

### Planning

```mermaid

gantt
    title Project plan
    dateFormat  YYYY-MM-DD
    section research
    Research CLIP-Seq         :active,   des1, 2025-03-27, 2025-04-04
    Research SAM              :active,   des1, 2025-03-27, 2025-04-04
    Research SeqGPT           :active,   des1, 2025-03-27, 2025-04-04
    Research GroupViT & ViLD  :active,   des1, 2025-03-27, 2025-04-04
    section exercises
    Label images              :active,   des1, 2025-03-27, 2025-04-04
    Test CLIP-Seq             :active,   des1, 2025-04-04, 2025-04-11
    Test SAM                  :active,   des1, 2025-04-04, 2025-04-11
    Test SeqGPT               :active,   des1, 2025-04-04, 2025-04-11
    Test GroupViT             :active,   des1, 2025-04-04, 2025-04-11

    section milestones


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
