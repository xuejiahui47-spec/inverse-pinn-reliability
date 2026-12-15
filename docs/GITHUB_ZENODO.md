# Publish the code on GitHub and obtain a Zenodo DOI

## 0. What is already prepared

- `code_release/` — clean release tree (about 20 MB, no `.venv`, no `.pyc`, no checkpoints);
- `code_release.zip` — compressed copy for upload;
- `code_release/README.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `CITATION.cff`;
- `code_release/docs/REPRODUCING.md`.

## 1. Create the GitHub repository

Create a new public repository on GitHub, for example:

```text
inverse-pinn-reliability
```

Do not add a README on GitHub if you want to push the prepared one directly.

## 2. Push the prepared tree

From `code_release/`:

```powershell
git init
git add .
git commit -m "Initial code release for inverse PINN reliability experiments"
git branch -M main
git remote add origin https://github.com/xuejiahui47-spec/inverse-pinn-reliability.git
git push -u origin main
```

If GitHub asks for credentials, use GitHub Desktop or a Personal Access Token;
never put the token in the repository.

## 3. Create a release

On the GitHub repository page:

1. **Releases → Draft a new release**;
2. Tag: `v1.0.0`;
3. Title: `Code release v1.0.0`;
4. Publish release.

## 4. Connect Zenodo

1. Sign in to <https://zenodo.org> with the GitHub account;
2. Open **Settings → GitHub**;
3. Enable `inverse-pinn-reliability`;
4. Publish a new GitHub release (or create a new release after enabling);
5. Zenodo archives the release and assigns a DOI, for example
   `10.5281/zenodo.1234567`.

Use the **version DOI** for `v1.0.0` in the paper; the concept DOI refers to all
versions.

## 5. Fill the DOI

Replace in the manuscript and `code_release/CITATION.cff`:

```text
https://github.com/<user>/inverse-pinn-reliability
https://doi.org/10.5281/zenodo.<id>
```

Then rebuild the paper and the cover letter.

## 6. Before publishing the repository

- Confirm the license (the prepared default is MIT);
- Confirm author names in `CITATION.cff`;
- Do not add `.pt`, `.venv`, `PINNacle`, or private data;
- Keep the JSON logs in `runs/`; they are already included.
