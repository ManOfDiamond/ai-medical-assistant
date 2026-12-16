# Contributing to ai-medical-assistant

Thanks for your interest in contributing! This is a Python/Streamlit app that provides an AI-powered medical Q&A and PDF report analysis assistant, built on Google's Gemini API, with modular prompt templates, an LLM router, and lightweight local storage.

## A note on this project's domain

This app gives health-related information to real users. Features that touch symptom handling, disclaimers, or anything that could be read as medical advice deserve extra care and a second pair of eyes before merging. When in doubt, flag it in your PR description and ask for a careful review rather than assuming it's fine.

## Code of Conduct

Be respectful, be patient with beginners, and keep discussion focused on the work. Harassment or personal attacks will get you removed from the project.

## Labels

Issues are tagged along three axes:

- **Difficulty:** `easy`, `medium`, or `hard`. Pick based on your comfort level, not just to grab something quick.
- **Type:** `enhancement`, `bug`, or `security`. A `security` label means it's a known, scoped piece of hardening work and safe to discuss and work on in the open, unlike an undisclosed vulnerability (see "Reporting bugs" below).
- **Program:** issues tagged `osdc-woc` are part of Winter of Code; issues with no such tag are open to anyone, any time, not tied to the program.

## Before you start

- Check the Issues tab for something labeled `easy` if you're new.
- If you want to work on something not yet filed, open an issue first describing the scope so a maintainer can weigh in before you invest time.
- A few starter issues if you're looking for where to begin:
  - `[chore] Pin dependencies, fix the GEMINI_API_KEY mismatch, and add startup validation` [#1]
  - `[feature] Add a deterministic red-flag symptom detector with a high-visibility emergency alert` [#2]
  - `[feature] Add structured symptom intake form for richer context` [#3]

## Local setup

You'll need a [Gemini API key](https://aistudio.google.com/apikey).

1. **Fork** this repository to your own GitHub account (the "Fork" button, top right of the repo page). You don't have push access to `ManOfDiamond/ai-medical-assistant` directly, so all work happens on your fork.
2. Clone **your fork**, not the original:

```bash
git clone https://github.com/<your-username>/ai-medical-assistant
cd ai-medical-assistant

# optional but recommended: track the original repo as "upstream" so you can pull in new changes later
git remote add upstream https://github.com/ManOfDiamond/ai-medical-assistant
```

3. Set up and run the app:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # add your GEMINI_API_KEY inside .env

python -m streamlit run app.py
```

Streamlit will print a local URL to open in your browser.

## Project layout

- `app.py`, a lightweight entrypoint that loads environment configuration, configures the Streamlit page, initializes application state, and delegates rendering to `views/` and `controllers/`.
- `views/`, modular UI components:
  - `sidebar.py` — navigation, New Chat, Clear All Data controls, and disclaimer.
  - `chat_view.py` — Medical Consultant Chat interface, including message history, image uploads, and retry.
  - `dashboard_view.py` — Health Analysis Dashboard and symptom trend visualization.
  - `pdf_view.py` — Medical Report Explainer interface and follow-up chat.
- `controllers/`, application orchestration and logic:
  - `app_controller.py` — application session-state initialization and data clearing.
  - `chat_controller.py` — chat orchestration, LLM calls, symptom extraction, and persistence.
  - `pdf_controller.py` — PDF text extraction, report explanation, and follow-up processing.
- `llm/`, `router.py` (provider routing, currently Gemini-only), `gemini_llm.py` (the actual API call).
- `prompts/`, `system_prompt.py`, `pdf_prompt.py`, `pdf_chat_prompt.py`.
- `utils/`, `env_manager.py` (API key handling), `storage.py` (local persistence, currently only the dashboard's severity-trend data, not chat history), `symptoms.py` (keyword extraction).

## Making changes

- **Adding a new LLM provider?** Follow the pattern in `llm/gemini_llm.py` and wire it through `llm/router.py` rather than special-casing it in `app.py`.
- **Touching symptom/safety logic?** Keep anything safety-critical (e.g. red-flag detection) deterministic and rule-based in `utils/symptoms.py`; don't rely solely on the LLM's judgment for things that could matter in an emergency.
- **Touching PDF handling?** PDF processing and LLM orchestration are handled in `controllers/pdf_controller.py`, while the upload and explanation interface lives in `views/pdf_view.py`. If you're improving PDF text limits or extraction, make any truncation/limit visible to the user rather than silent.
- **Adding or changing UI?** Put presentation and Streamlit widget rendering in the appropriate module under `views/`. Keep application orchestration and business logic in `controllers/`, and avoid Streamlit UI calls in controllers where possible.
- Branch names: `feature/red-flag-detector`, `fix/gemini-key-mismatch`, `chore/pin-requirements`. Create the branch on your fork, not on the original repo.

## Submitting a pull request

1. Push your branch to **your fork** (`git push origin <branch-name>`), then open a PR from your fork's branch against `ManOfDiamond/ai-medical-assistant`'s `main` branch, referencing the issue with `Fixes #N`. GitHub's "Compare & pull request" button after a push sets this up correctly by default.
2. Confirm you ran the app locally with a real (or test) Gemini key and describe what you tested (chat, PDF upload, dashboard, and sidebar).
3. Screenshots for any UI change are appreciated.
4. Run the existing pytest suite and describe the results in your PR. Also be explicit about any manual verification still required, especially for anything touching symptom detection or the medical disclaimer.

## Reporting bugs

Open an issue with your Python version, steps to reproduce, and the exact error message (including anything printed to the terminal; Streamlit often swallows exceptions into a generic UI message, so the terminal output is usually more useful). If a gap is already covered by an open issue (including ones labeled `security`), it's fine to discuss and work on it in the open. If you find a **new**, undisclosed way for the assistant to present something as a diagnosis rather than general information, bypass the disclaimer, or otherwise compromise the app, don't open a public issue for it; contact a maintainer directly so it can be fixed before the details are visible.

---

## Winter of Code contributors

This project participates in **Winter of Code** by **OSDC**. A few extra rules apply when contributing under that program:

- You must claim an issue on [woc.osdc.dev](https://woc.osdc.dev) before you start working on it. A claim made only in a GitHub comment doesn't count.
- Wait for your claim to be approved by a mentor before you begin; starting work before approval risks it being rejected or given to someone else.
- Every PR must mention **"Fixes #x"** (with the real issue number) in its description, so it links correctly and closes the issue automatically on merge.