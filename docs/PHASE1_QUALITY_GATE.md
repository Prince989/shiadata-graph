# Phase 1 Pre-Graph Quality Gate

Zero-memory verification and cleanup runbook required **before** running Phase 2 (`run-phase2`, `resolve-nodes`) or importing any book into Neo4j (`export-neo4j`).

Do **not** run mutating patch scripts against a book while its Phase 1 writer (Docker or MCP loop) is actively writing to `data/output/phase1/<book>/`.

---

## Quick Gate Check (Read-Only)

Run the deterministic read-only auditor (`0` LLM calls) on one book or all books:

```powershell
# Audit a single book and write JSON manifests under data/reports/audit_gate/<book>/
.\.venv\Scripts\python.exe scripts/audit_phase1_gate.py --book bihar-al-anvar

# Audit all books under data/output/phase1/
.\.venv\Scripts\python.exe scripts/audit_phase1_gate.py --all-books

# CI / Pre-import strict mode (exits non-zero on any blocking or warning issue)
.\.venv\Scripts\python.exe scripts/audit_phase1_gate.py --book vasael-o-shia --strict

# Export 20 stratified (raw page + extracted JSON) pairs for adversarial LLM spot-checking
.\.venv\Scripts\python.exe scripts/audit_phase1_gate.py --book bihar-al-anvar --sample-pack 20
```

Exit codes:
- `0`: zero blocking issues (and in `--strict` mode, zero warnings as well).
- `1`: blocking issues found (`pre_qala_missed_opening`, `missing_or_bad_headers`, `dangling_cutoff`, `translation_anomaly`), or warnings found under `--strict` (`sparse_mentions_or_ravis`, `bihar_secondary_sources_missing`). `structural_link_candidates` is informational and never fails the gate.

---

## Known Phase 1 Issues & Remediation Checklist

### 1. Header Repair (`kitab` / `bab`)
- **Symptom:** Empty `kitab` or `bab`, prose sentences leaked into `kitab` (`len(kitab) > 70`, or containing `قال` / `نقلا`, e.g. Wasa'il Vol 10 prose citations), or wrapped `bab` titles truncated on dangling connectors (`في`, `من`, `على`, `عن`, `لا`, `و`).
- **Audit manifest:** `data/reports/audit_gate/<book>/missing_or_bad_headers.json`
- **Fix (deterministic, 0 LLM calls):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/patch_hadith_headers.py --book <book> --dry-run
  .\.venv\Scripts\python.exe scripts/patch_hadith_headers.py --book <book>
  ```

### 2. Pre-`قال` Opening-Matn Mention Refill
- **Symptom:** Narrations extracted before the `src/pipelines/grounding.py` `_is_isnad_prefix` fix where substantive opening matn precedes a later `قال` / `ثم قال` (e.g., Bihar Vol 1–2 narrations opening with `ومن كلامه`, `وعنه`, `وقال ... ثم قال`, `يا بني ما العقل؟ قال`), causing opening-segment mentions to have stripped `evidence` or be omitted entirely.
- **Audit manifest:** `data/reports/audit_gate/<book>/pre_qala_missed_opening.json`
- **Fix:** Re-run extraction / targeted mention refill on the listed files using the updated `_is_isnad_prefix` grounding in `src/pipelines/grounding.py`, then re-verify with `audit_phase1_gate.py`.

### 3. Bihar Secondary Inline `source_books` Enrichment (Bihar Only)
- **Symptom:** Multi-source narrations in `bihar-al-anvar` where the opening siglum/book is recorded in `source_books`, but subsequent paragraphs introduce additional parallel sources (e.g., `ع ، ن : ...`, `سن : ...`, `كنز الكراجكي : ...`, `روى في مقاتل الطالبيين`) that are missing from `source_books`.
- **Audit manifest:** `data/reports/audit_gate/bihar-al-anvar/bihar_secondary_sources_missing.json`
- **Fix:** Run an enrichment pass using `src/extractors/bihar_sources.py` (`extract_bihar_sources`) over subsequent paragraphs (`hadith.split("\n\n")[1:]`) to union all canonical source titles into `source_books` while preserving the primary `source_book`.

### 4. Mid-Sentence Page-Boundary Cutoffs & Raw-vs-Output Drops
- **Symptom:**
  - `hadith` ends mid-sentence on a dangling particle/conjunction (`و`, `في`, `من`, `على`, `عن`, `إلى`, `أن`, `لا`, `ثم`) without terminal punctuation (often caused by old boundary or footnote split bugs).
  - `arabic_pages` count is smaller than the `page_start`..`page_end` span.
  - Sudden volume-level file count drops in the auditor's volume summary table compared to adjacent volumes or raw page counts.
- **Audit manifest:** `data/reports/audit_gate/<book>/dangling_cutoff.json` + terminal volume file counts.
- **Fix:** Inspect raw `.txt` page boundaries around the affected locator, fix boundary/chunker rules if needed (`src/extractors/chunkers.py`, `src/pipelines/hadith_accumulator.py`), and re-extract affected pages.

### 5. Translation Truncation / Looping / Script Leakage
- **Symptom:** Empty `hadith_fa` or `hadith_en`, translations starting with `...` or matching `translation_incomplete` (`ادامه روایت`, `Continuation of`), severe length-ratio mismatch (`< 0.25x` or `> 5.5x` Arabic length on narrations ≥ 80 chars), repetitive looping phrases, leaked Markdown (`**`, `##`, ```` ``` ````), or leaked non-target scripts.
- **Audit manifest:** `data/reports/audit_gate/<book>/translation_anomaly.json`
- **Fix:** Re-translate / re-unify the listed narrations and re-run the gate.

### 6. Under-Extracted Mentions & Missing `ravis`
- **Symptom:** Long narrations (`> 800` Arabic chars with `< 4` mentions), `is_encyclopedic=true` narrations with `< 6` mentions, or narrations containing `>= 2` `عن` chain connectors with empty `ravis`.
- **Audit manifest:** `data/reports/audit_gate/<book>/sparse_mentions_or_ravis.json`
- **Deep mention audit (optional high-precision semantic check):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/audit_mentions.py --json-out data/reports/audit_gate/mention-audit.json
  ```
- **Fix:** Run `mentions_fill` / re-extraction on sparse files and backfill `ravis` before resolving nodes.

### 7. Structural Cross-Hadith Edges for Neo4j Import
- **Purpose:** Phase 3 / Neo4j edge builder must materialize structural sequence and inheritance edges across adjacent narrations within a `bab`:
  - `NEXT_IN_BAB`: ordered sequence edge linking consecutive narrations in the same `(kitab, bab)`.
  - `INHERITS_ISNAD_FROM`: narrations opening with `وبإسناده` / `وبهذا الإسناد` (and `وعنه` continuations) inherit the preceding narration's `ravis` chain.
  - `VARIANT_OF` / `ANNOTATES`: narrations opening with `قال : وروي` or `وفي رواية` with empty `ravis` link to the preceding base narration.
  - Speaker inheritance: narrations opening with `ومن كلامه` inherit the speaker from the preceding narration.
- **Audit manifest:** `data/reports/audit_gate/<book>/structural_link_candidates.json`

---

## Pre-Phase-2 / Neo4j Go-Live Sequence

1. Confirm `audit_phase1_gate.py --book <book> --strict` exits `0` (or all remaining warnings are explicitly triaged).
2. Spot-check `--sample-pack 20` (`data/reports/audit_gate/<book>/sample_pack.json`) against raw `.txt` pages.
3. Run ontology resolution & Phase 2 / Neo4j export:
   ```powershell
   .\.venv\Scripts\python.exe main.py resolve-nodes
   .\.venv\Scripts\python.exe main.py run-phase2 --book <book>
   .\.venv\Scripts\python.exe main.py export-neo4j
   ```
