# Publication checklist

Everything needed to release `v1.0.0` publicly and archive it. Nothing here
requires credentials to be committed; secrets stay in a local `.env`.

## 0. Pre-flight (repo hygiene)

- [ ] `make test` → all tests pass (currently **95 passed**).
- [ ] `make lint` → clean (`ruff check src tests`).
- [ ] `python -m orb_capacity.cli run-all --seed 42` regenerates `results/`,
      `charts/`, and `docs/assets/` without error.
- [ ] No secrets committed: confirm `.env` is git-ignored and `git grep -i
      "api_key\|secret\|password"` only matches `.env.example`/docs.
- [ ] No restricted vendor data committed: the source `.7z`, `data/raw/`, the
      processed Parquet, and real per-trade logs (which carry vendor prices) are
      git-ignored; only aggregate results, charts, manifests, and a SYNTHETIC
      sample are tracked.
- [ ] README, `report/paper.md`, and `docs/index.html` numbers match the current
      `results/final/report_tables.md`.

## 1. GitHub release `v1.0.0`

- [ ] Update `CITATION.cff` `date-released` and `version` if needed.
- [ ] Tag and push:
      ```bash
      git tag -a v1.0.0 -m "ORB capacity study v1.0.0"
      git push origin v1.0.0
      ```
- [ ] Draft a GitHub Release from the tag; paste the README "Main results" and
      "Limitations" sections; attach the paper PDF if built.
- [ ] Set repository **topics**: `quantitative-finance`, `backtesting`,
      `market-impact`, `strategy-capacity`, `monte-carlo`, `opening-range-breakout`,
      `transaction-costs`, `reproducible-research`, `python`.
- [ ] Enable **GitHub Pages** → source: `docs/` folder → verify the site renders
      (surface, heatmap, interactive HTML).
- [ ] Confirm the **License** shows as MIT in the GitHub sidebar.

## 2. Zenodo archiving (DOI)

- [ ] Log in to Zenodo with GitHub and enable archiving for the repository.
- [ ] Re-publish the `v1.0.0` release (Zenodo mints a DOI on release).
- [ ] Copy the minted DOI into `CITATION.cff` (`doi:`) and the README/paper,
      replacing the `10.5281/zenodo.0000000` placeholder; commit as `v1.0.1` docs
      update if desired.
- [ ] Verify the Zenodo record metadata (title, authors, license, description)
      matches `CITATION.cff`.

## 3. Research-paper PDF

- [ ] Build a PDF from `report/paper.md` (e.g.
      `pandoc report/paper.md -o report/paper.pdf --bibliography report/references.bib`).
- [ ] Attach `report/paper.pdf` to the GitHub Release and (optionally) the Zenodo
      record.

## 4. Optional SSRN submission package

- [ ] Title: *Strategy Crowding, Market Impact, and Capacity: A Simulation Study of
      the New York Opening-Range Breakout.*
- [ ] Abstract: use the paper's abstract (§ Abstract).
- [ ] Keywords: opening-range breakout, strategy capacity, market impact, Monte
      Carlo, transaction costs, alpha decay.
- [ ] JEL codes (suggested): G11, G12, G14, C15, C63.
- [ ] Upload `report/paper.pdf`; link the GitHub repo and Zenodo DOI in the
      "Additional resources" field.
- [ ] Clearly mark as a **working paper / simulation study, not peer reviewed**.

## 5. Honesty guardrails (do NOT skip)

- [ ] Do **not** describe the work as peer reviewed.
- [ ] Keep synthetic results labeled as synthetic everywhere they appear.
- [ ] Do **not** claim crowding caused historical decay; keep the regime
      alternative explanation visible.
- [ ] Keep the "not investment advice" disclaimer on the site, README, and license.

## 6. License recommendation

- **Code:** MIT (permissive, already applied).
- **Text/figures:** consider CC-BY-4.0 if you want the paper/figures reusable with
  attribution; note this in the release if adopted.
