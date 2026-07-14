You likely ran `npm run build` from wrong cwd. `cd ui` didn’t persist across commands.

Use one command block:

```bash
cd /home/avocado/src/noema/ui
npm install
npm run dev
```

Open Vite URL, usually:

```text
http://localhost:5173/
```

Build production:

```bash
cd /home/avocado/src/noema/ui
npm run build
npm run preview
```

Shortcut from repo root:

```bash
npm --prefix ui run dev
npm --prefix ui run build
npm --prefix ui run preview
```

Generate UI data first if scene is empty:

```bash
cd /home/avocado/src/noema
mkdir -p ui/public
uv run python - <<'PY'
import json
from pathlib import Path
from noema.demo import build_demo_graph
from noema.layout3d import graph_to_layout_data

payload = graph_to_layout_data(build_demo_graph())
Path("ui/public/noema-data.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY
```

Then:

```bash
npm --prefix ui run dev
```

Check cwd/scripts:

```bash
pwd
cat package.json
npm run
```

Correct `ui/package.json` has `dev`, `build`, `preview`.
