# Agent instructions

## Project overview

Forge Neo is a Python 3.13 application with a Gradio-based web UI and a GPU-dependent image-generation runtime.

- `launch.py`, `webui.py`, and `modules/` contain startup, application, and UI integration code.
- `backend/` and `modules_forge/` contain model execution, memory management, and Forge-specific backend code.
- `javascript/`, `html/`, `style.css`, and `script.js` implement the browser UI.
- `extensions-builtin/` contains built-in extensions; check local conventions and licenses before changing bundled or third-party code.
- `requirements.txt` lists runtime dependencies. `pyproject.toml` sets the supported Python version and Ruff rules.
- See [docs/architecture.md](docs/architecture.md) for the startup flow, generation path, and code navigation map.

## Working rules

- Keep changes focused and preserve existing behavior unless the task explicitly asks to change it.
- Follow the surrounding code's conventions; avoid unrelated formatting or cleanup.
- Do not add model weights, generated output, local configuration, or virtual environments to Git.
- Do not assume the application can start in a CPU-only or dependency-free environment. Model loading and inference require platform-specific dependencies and supported hardware.
- Focused unit tests live in `tests/`; there is no automated full-runtime test suite. Add focused tests for new behavior when it can be isolated from the GPU runtime.
- If a check cannot be run, state that clearly and explain why; do not report an unrun check as passing.

## Validation

For a Python change, run Ruff on the changed Python file(s):

```bash
uvx --from ruff==0.17.4 ruff check path/to/file.py
```

The repository currently has existing Ruff findings, so the CI workflow checks changed Python files rather than requiring the entire legacy codebase to be clean. When working in a file with existing findings, distinguish pre-existing issues from findings introduced by the change.

For UI or runtime changes, run an appropriate manual smoke test when the required environment is available, and report any GPU or model requirements.

## Upstream project reference

Stable Diffusion WebUI Forge - Neo (branch `neo`). An A1111 WebUI fork with a Comfy-derived inference backend and support for newer models. Python 3.13, Gradio 4.40.

## Run

- Windows: `webui-user.bat`; Unix: `./webui-user.sh`; (optionally) edit `COMMANDLINE_ARGS`
- Direct: `venv\Scripts\python.exe launch.py` / `venv/bin/python launch.py`
    - `webui.py` is imported by `launch.py`; running it directly raises `SystemError`
- First launch installs PyTorch and other dependencies from `requirements.txt` via `modules/launch_utils.py`

## Layout

- `modules/` inherited A1111 layer: UI (`ui.py`), pipeline (`processing.py`, `txt2img.py`, `img2img.py`), samplers, scripts, extensions, API (`modules/api`)
- `modules_forge/` Forge glue: `initialization.py` (startup), `main_entry.py` (preset/checkpoint/modules UI, called from `modules/ui.py`), `presets.py` (per-architecture defaults), `shared.py`, `supported_controlnet.py`, `supported_preprocessor.py`, `forge_canvas/`, `uv_hook.py`
- `backend/` Comfy-derived engine: `loader.py` (state_dict to engine), `memory_management.py`, `operations.py`, `attention.py`, `patcher/`, `diffusion_engine/`, `nn/`, `sampling/`, `text_processing/`, `args.py`
- `backend/huggingface/` committed model configs (`model_index.json` plus component configs)
    - refresh with `python download_configs.py` after editing `PIPELINE_PATHS`
- `modules_forge/packages/` vendored code: `comfy` (lora adapters), `huggingface_guess` (model detection), `k_diffusion` (samplers), `gguf`
- `extensions-builtin/` built-in extensions; `scripts/` built-in scripts

## Model Loading

1. `modules_forge/packages/huggingface_guess/` detects the architecture from the state_dict (`detection.py`, `model_list.py`, `latent.py`)
2. `backend/loader.py:forge_loader` builds the components and picks a `backend/diffusion_engine/*` class
3. `modules/sd_models.py:forge_model_reload` calls it and caches by `model_data.forge_loading_parameters`

## Conventions

- Lazy-import heavy or optional modules inside functions to keep startup fast and avoid circular imports
- Use `logging.getLogger(...)` with `backend.logging.setup_logger` for user-facing information; `print` is legacy
- Keep behavior in the layer that owns it
    - inference in `backend/`
    - pipeline in `modules/`
    - UI glue in `modules_forge/`
- Do not add dependencies; `requirements.txt` is pinned
- Do **NOT** commit or push unless explicitly instructed

## Check

- Run the focused tests with `venv/bin/python -B -m unittest discover -s tests`
- Lint only the files you changed: `ruff check <paths>`
- Config lives in `pyproject.toml`
- The project has pre-existing errors inherited from legacy A1111 code
    - Do **NOT** mass-fix
