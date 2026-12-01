# Deploying to Vercel

The app is deployed as **one Vercel project**:

- The Vite/React site is built into `public/` and served as static files.
- `ml/api.py` (the Flask API, model and explainer) runs unchanged as a Vercel Python function.
- `/api/predict` is rewritten to the function's `/predict` route, so the frontend keeps calling the same endpoint.
- `index.py` also serves the SPA from `public/` as a fallback, so the site works even if Vercel's static routing does not pick up the generated build.

## Files added for deployment

| File | Purpose |
| --- | --- |
| `index.py` | Vercel entrypoint. Imports the existing Flask `app`, aliases `/api/*`, and serves the built SPA from `public/`. |
| `public/` | Built Vite frontend, committed so the function bundle always has the site files. |
| `requirements.txt` | Runtime Python dependencies (no `matplotlib`). |
| `.python-version` | Pins Python 3.12 for the Vercel Python runtime. |
| `vercel.json` | Flask framework preset, Vite build, SPA rewrites and function bundle settings. |
| `vite.deploy.config.js` | Deployment build config that keeps Vite from copying `public/` back into `dist`. |

No existing application code was changed.

## Before you deploy

Commit these files (Vercel deploys committed files when using Git):

- `index.py`
- `requirements.txt`
- `.python-version`
- `vercel.json`
- `ml/explain.py` (currently untracked, but `ml/api.py` imports it)
- `ml/model.joblib`
- `ml/metrics.json`
- `public/` (the built frontend)

## Deploy

1. Push the repository to GitHub/GitLab/Bitbucket.
2. In Vercel, **Add New → Project** and import the repository.
3. Keep the root directory as the project root. `vercel.json` already sets:
   - framework: `flask`
   - build command: installs npm deps, runs `vite build`, copies `dist` to `public`
   - Python dependencies from the root `requirements.txt`
4. Deploy.

The first request after a period of inactivity may take a few seconds while the Python function cold-starts and loads scikit-learn.

## Local development (unchanged)

```bash
# terminal 1 - model API
python ml/api.py

# terminal 2 - frontend
npm run dev
```

Vite's dev proxy forwards `/api/*` to `http://127.0.0.1:5000`, exactly as before.

## If you retrain the model

Run `python ml/train.py` locally, then commit the updated `ml/model.joblib` and `ml/metrics.json` and redeploy. The API loads those same files at runtime.
