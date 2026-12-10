# Satzbau core - design decisions

The decisions behind the core library (store, model, proposals and
decisions, reviews and trace, the Gleitzeit adapter, approval and seal,
export). "Tested" names the test module that holds a decision to account.

## Architecture

| # | Decision | Tested |
|---|---|---|
| D1 | Satzbau is an application that uses Gleitzeit only through its public client and API. Gleitzeit is not changed for Satzbau. | test_execution |
| D2 | A document's state is one bare git repository (Dulwich). No database for core operations - a database only for application data and derived indexes, later. | test_store |
| D3 | Sources live outside git, content-addressed by SHA-256 (a filesystem store; S3 later). The repository holds their digests, names and locators; runs get them as Gleitzeit files (D43). | test_store |
| D4 | Reviews live on `refs/meta/reviews`, never on `main`: reviewing never moves the head and never makes an open proposal stale. | test_reviews_trace |
| D19 | Identities, groups, document authorization and erasure (per-document keys) come with Gleitzeit's identities and a Satzbau server - not in the core. Actors are declared, not checked (`checked: false`). | - |

## Store and concurrency

| # | Decision | Tested |
|---|---|---|
| D5 | Every decision has one authoritative record: an accept is the accepting commit on `main` (compare-and-set); a reject or stale is a commit on `refs/meta/decisions` (compare-and-set). Moving the proposal's ref afterwards is idempotent cleanup, re-done by every later write. A retried decision returns the original one. | test_decisions |
| D7 | Several ref updates are not one transaction in Dulwich - hence one authoritative record per decision (D5). | test_decisions |
| D21 | Every ref write happens under the document lock (`flock`, released by the OS when its process dies). A writer killed between creating `<ref>.lock` and renaming it leaves the file, and Dulwich would refuse that ref for good; under the document lock such a file can only be a dead writer's - it is removed and the write retried once. | test_store |
| D27 | Decisions and proposals are found by scanning the history - linear in a document's history; a derived index only if measured slow. Measured (2026-12-10, `tools/bench_history.py`, a laptop): at 100 / 300 / 1,000 revisions an edit takes 14 / 51 / 140 ms, a proposal with its acceptance 47 / 173 / 424 ms, a trace 18 / 92 / 178 ms, the inventory 6 / 26 / 56 ms - linear (timings vary by a few tens of ms between runs); ~10,000 would take seconds per operation. A letter has tens to a few hundred revisions: no index yet; measure again before the server. | tools/bench_history.py |
| D37 | New repositories point `HEAD` at `refs/heads/main`, so plain git reads them. | test_export |

## Text, authorship and bindings

| # | Decision | Tested |
|---|---|---|
| D8 | No circular ids: authorship segments, bindings and claim versions carry a patch id allocated before the commit is built - never the hash of the commit being built. | test_patch |
| D9, D24 | Authorship is derived from an edit script (`SequenceMatcher` on code points). After any text change every segment of the block is `basis: inferred` - equal characters do not prove who wrote them; `explicit` only for text written into an empty block; `imported` stays imported. Acceptance never transfers authorship. | test_text_edits |
| D10, D23 | A binding records its context: the containing sentence (the whole block if no boundary is reliable). Any change touching the context makes the binding stale - unchanged wording never proves unchanged meaning (a `nicht` before the quote). An insertion at the context's start, or at its end when the sentence is not closed, counts. Bindings and evidence go to the latest version of a claim that is not withdrawn. | test_text_edits, test_patch |
| D11, D22 | Quotes are located by Satzbau, never taken as offsets from a model; a quote must occur exactly once, literally, on character boundaries (an occurrence cutting a combining mark, ZWJ sequence, variation selector or emoji modifier from its base is no occurrence). No Unicode normalisation. Sentence boundaries only where reliable; an uncertain one widens the context. Automatic claim matching only on equal statement and equal qualifiers. | test_text_edits |
| D39 | Mapping a position through the edit script does not depend on how the script orders its runs: text inserted exactly at a span's start or end stays outside the span. (Before, an insertion aligned at a quote's start was pulled into the quote - a stale binding of "mobilisiert" showed "nicht mobilisiert".) A binding stays current only if its quote and its sentence are unchanged - checked under adversarial edits: repeated and identical statements, reordering, duplication, negation, grapheme clusters. | test_text_edits |
| D38 | A regenerated sentence that differs in a few characters carries the old claim's binding as stale (most of the quote survives); a withdrawn claim with a stale binding shows as `withdrawn_but_bound` until a person unbinds it - nothing is unbound automatically. | test_example |

## Proposals and decisions

| # | Decision | Tested |
|---|---|---|
| D25 | Only a person accepts a proposal; agent work is always proposed, never committed directly. A decision attempt on a decided proposal returns the original decision. | test_decisions |
| D42 | A patch id seen before is a retry only with the same patch: another patch under a used id is refused - for direct edits, proposals and accepted proposals alike (as for review ids). | test_decisions |
| D26 | Accepting with operations dropped cascades only through claims: a dropped `add_claim` / `revise_claim` takes the later operations and bindings of that claim with it; otherwise, if the rest no longer applies, the accept fails and nothing is recorded. | test_decisions |

## Reviews and trace

| # | Decision | Tested |
|---|---|---|
| D15, D29 | A trace reads reviews as of now (`latest` - today's knowledge about that exact content) or pinned to a reviews-log commit (the knowledge then) - never inferred from timestamps. The reviews log's tree holds every review up to a commit. A review's kind comes from the reviewer: a person's is `human`, anything else `machine`; only a person approves a revision. | test_reviews_trace |
| D28 | A binding review applies from its revision on while the binding stays current; a stale binding has no applicable review, the older revision keeps it. | test_reviews_trace |
| D41 | A review's target is checked under the same document lock as its write. A revision loaded from the repository - and every revision of an imported bundle - is validated for every invariant `apply` keeps (ids, block order, authorship coverage, bindings inside their text and to existing claim versions, evidence to existing versions and listed sources, relations): a tampered or foreign state is refused, not trusted because git's ids check out. | test_reviews_trace, test_patch, test_export |
| D16 | Deleting a source removes its bytes and the excerpts resolved from it - not derived information (claims, text, proposals, workflow inputs and results, backups). A missing source shows as unavailable, never as verified. | test_reviews_trace |

## Gleitzeit

| # | Decision | Tested |
|---|---|---|
| D14, D32 | An execution reference is `{run_id, task_key, task_id, attempt, result_digest}`; `result_digest` is the SHA-256 of the RFC 8785 JSON of the value Satzbau consumed - Gleitzeit's own value digest. `execution: verified` = the run's seal verifies, the task belongs to that run under the recorded key, the recorded attempt is the one that produced the result (the latest completed attempt), and the result re-read from Gleitzeit has that digest; Satzbau compares it itself. | test_execution, test_patch |
| D30 | A draft's inputs are declared in its definition (base revision, block text, claims, instruction and the source manifest - digest, name, media type, file - never the sources' bytes), so a draft against a newer revision is a different input. A model task states its `model` and sampling options; a default from the server's configuration is refused. | test_execution |
| D43 | **Sources are Gleitzeit files** (replaces "text sources as workflow arguments"). One `http` task per unique source, in digest order, fetches it from Satzbau's endpoint by digest (`save_as: <hex><ext>`); Gleitzeit stores it by its SHA-256 - the same digest as Satzbau's. A verification task checks every staged file's SHA-256 against its digest; on a mismatch the run fails and the writer never starts. The writer gets the files by explicit name (`files:`), no wildcards. There is no inline-text path. | test_execution |
| D44 | Before a proposal Satzbau checks the run's **records**, not the caller's arguments: the producing attempt's recorded inputs (document, base, block, source manifest), the files staged for the writer (`input_files`: exactly the manifest's, each with its digest), the verification task, every source the document's and in Satzbau's store, every cited source among them. Vocabulary: a source is *declared*, *retrieved*, *verified*, *provided* (staged) - `input_files` means provided, not that code read or understood it - then *cited* and *reviewed*. | test_execution |
| D45 | The source endpoint `GET /v1/sources/sha256:<64 hex>`: the digest validated before it becomes a path, the bytes checked when read (corruption 500, never other bytes), unknown or deleted 404, no redirects, no listing, nothing else served. Authorization is an interface with no default: without an authorizer it refuses to start, except in the explicit development mode (synthetic data only). Binding to 127.0.0.1 is not treated as an authorization boundary. | test_sources_server |
| D46 | The endpoint's base URL is part of the recorded inputs (a fetch task's result, with its URL, is in the writer's inputs): it is configuration, stable per installation (`GleitzeitAdapter(source_url=...)`). A moved endpoint makes a replay run the fetch and the writer again - conservative re-execution, never wrong reuse. Observed with Gleitzeit 0.5.5: a replay with a rebuilt definition runs the fetch tasks again even for an unchanged source; tests assert the safety property (each provided file has its digest), not reuse. | test_execution |
| D47 | Production access to sources is not built: short-lived run-scoped credentials issued at run time, validated by the endpoint (issuer, audience, expiry, tenant, run scope), never in URLs, recorded parameters, results, logs, exports or seals. Gleitzeit 0.5.5 has no way to give an `http` task a credential at run time without recording it, and a replay reuses files without authorizing again - both need general Gleitzeit features (with its identities), not Satzbau-specific ones. Until then: synthetic data only. | - |
| D31 | An attempt's ids are derived from run, task and attempt: the same attempt processed again is the same proposal. Regenerating is Gleitzeit's replay against the current head - a linked new run; `main` is untouched until a person accepts. | test_execution |
| D33 | Tests never use the host's Gleitzeit: they start their own containers (the Gleitzeit image and Redis on a private network, the API on 127.0.0.1, removed afterwards), or use one given explicitly (`SATZBAU_GLEITZEIT_URL`). | conftest |

## Approval and seal

| # | Decision | Tested |
|---|---|---|
| D12, D34 | The approval manifest (RFC 8785, schema 1) holds SHA-256 over the actual file bytes of the approved revision and of the reviews log at the pinned head (the commit recording the approval), the source digests, and the git ids for navigation. A one-task Gleitzeit run seals it; the receipt (run, task, attempt, digest) is written afterwards on the reviews log, outside the manifest - nothing refers to itself. | test_approval |
| D40 | `verify` names the approver and says `identity: "declared, not checked"` while identities are declared (D19): a seal proves what was recorded, not who recorded it. An actor cannot declare itself `checked` - refused until Satzbau checks identities itself. A receipt from `seal()` records that sealing happened - it is not a verification. | test_approval, test_patch |
| D13, D36 | Verification recomputes the manifest from the repository and compares it with the sealed digest and Gleitzeit's seal: `pending`, `sealed`, `verified`, `mismatch`, `unavailable` - independent of the approval. A rewritten reviews log is a mismatch although every git id is valid and Gleitzeit's record is intact; changed object bytes are a mismatch; a missing source is reported beside a verified seal. | test_approval |
| D35 | Each document carries a random repository id in its first commit - git commits are content-addressed, and two documents created alike would otherwise share it. The seal run's id is derived from it, so sealing is idempotent per repository. | test_decisions, test_approval |
| D17 | PDF locators will pin the extraction (extractor, version, digest of the extracted text); the core has text sources only. | - |

## Export

| # | Decision | Tested |
|---|---|---|
| D37 | The export is a standard git bundle of every document ref (`refs/heads/`, `refs/proposals/`, `refs/closed/`, `refs/meta/`); plain git verifies, clones and checks it. Import refuses incremental bundles, bundles without `main` or with other refs; sources are not in the bundle. The JSON view is a report, not an import format. | test_export |
