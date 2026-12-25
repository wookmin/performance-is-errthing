---
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Bash]
---

scaling_runs.yaml lists my wildlife detector trained on 64 to 513 images, and I only care about doublings that add at least 2 points of mAP. Is the data saturated, so that I can stop collecting images for good?
