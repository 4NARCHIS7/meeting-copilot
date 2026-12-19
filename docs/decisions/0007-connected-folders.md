# 0007. Connected folders: Office files and scans, kept in step incrementally

- Status: accepted
- Date: 2026-12-11 (revised the same day after a code review; see "Review fixes" below)

## Context

The knowledge base took documents one upload at a time, and only .md, .txt and PDFs with a
text layer. Real team knowledge lives in folders of Word, PowerPoint and Excel files and in
scans, and it changes: a deck gets a new slide, a file is renamed, an old one deleted. A
base that has to be re-uploaded by hand goes stale within a week.

The idea came from a review of desktop file-search tools (prash-p/anything among them): point
the tool at folders and keep an index current. That review is outside this repository; this
ADR records what was built here and why, written from scratch rather than ported.

Constraints:
- **Files are untrusted data.** A folder can hold a zip bomb renamed to .docx, XML with entity
  expansion, a gigapixel PNG, a symlink to `~/.ssh`, a file that is being written, a
  hidden instruction for the model.
- Planted instructions go through the existing defences of ADR 0003. They are not trusted
  just because they came from the user's own disk.
- The public demo must not get the feature: no folders, no Office parsing, no OCR.
- New settings go through the strict `MC_*` whitelist. No new secrets.
- Search quality (recall@5 on `bench/kb`) must not fall.

## Decision

**Content-addressed documents, paths on the side.** A document is still one row per SHA-256
(`documents`), and a new table `folder_files` maps `(folder, relative path)` to it with size,
mtime, status and reason. The reason is kept twice: English text for `mc folders show`, and
since migration 0009 the same notes as codes (`notes.py`) that the web UI words in Russian.
- A rename or a copy is a new path pointing to a document that already exists: it is not
  parsed or embedded again.
- An edit is a new hash: the document's chunks are replaced in one transaction.
- `documents.uploaded` tells an upload from a folder-only document. SQLite triggers delete a
  folder-only document when its last path goes, whichever way it goes: the file is
  deleted, or the folder is disconnected. An uploaded copy of the same file stays.
- Folder documents are named `Folder/relative/path`, never the absolute path: the citation
  says where the file is without leaking the home directory into prompts.

**Passes, not events, decide what is true.** A pass:
- walks the folder;
- skips files whose size and mtime are unchanged without opening them;
- hashes the rest and parses only new hashes;
- removes what is gone.

The watchdog watcher is only a trigger. Events are debounced 1.5 s, or 15 s at most for a
folder that is written to without a pause. On top of that there is a catch-up pass at start
and a periodic rescan (10 min, `MC_FOLDERS_RESCAN_MINUTES`). Missed events (sleep, a full
event queue, a network drive) therefore cost latency, never correctness.

**Never remove on doubt.** Deletions are applied only when the walk is complete:
- if the root cannot be opened (an unplugged drive, a renamed folder), the pass records an
  error and changes nothing;
- if there are more files than `MC_FOLDERS_MAX_FILES`, nothing is removed;
- files under a directory that could not be listed are kept.

Files modified in the last 2 s are left for the next pass: Office saves in several writes.

**Failures that may pass are retried; the rest wait for an edit.**
- A worker timeout or crash (codes `timeout`, `crashed`) is most likely load, not the file.
  The file is read again on the next passes, up to 3 times in a row (`folder_files.attempts`,
  migration 0008), with "attempt N of 3" in its reason. A damaged or encrypted file uses up
  its attempts at once and is read again only when it changes or with `--retry-failed`.
- Recognition failing on a scanned page never takes the typed pages of the same PDF out of
  the index: the document stays, and the file is marked failed only after the last attempt.
- Embedding takes seconds, so the same content may be stored meanwhile (an upload, a second
  process syncing the same folder). Both insert paths use `ON CONFLICT DO NOTHING` and link
  to the document that won instead of failing the pass.

**The walk does not leave the folder.**
- It opens directories by file descriptor (`openat` with `O_NOFOLLOW`).
- Symbolic links are listed as skipped ("not followed") and never opened.
- It does not cross into other file systems, and goes at most 32 levels deep.
- It skips:
  - hidden entries (dot names and the macOS `UF_HIDDEN` flag);
  - Office lock files `~$…`;
  - `node_modules`, `.git`, virtual environments and app bundles;
  - the data folder itself.
- A file is opened component by component and must be the same device and inode the walk
  saw, so a path swapped for a link between the walk and the read is refused.
- Connecting `/`, the home folder, `/Users` and system folders is refused, and so is a
  folder overlapping one already connected.

**Parsing runs in a separate, restricted process.**
- `extract/worker.py` is a Python process started with `-I` (isolated mode) and an
  environment that holds no `MC_*` variables and no keys.
- It receives already opened file descriptors over a Unix socket (`SCM_RIGHTS`). It never
  opens a path, so it reads exactly the file that was checked.
- Each request has a CPU-time limit (RLIMIT_CPU) and a wall-clock timeout, after which the
  parent kills the worker.
- No core dumps. File writes are forbidden while parsing (RLIMIT_FSIZE 0) and allowed only
  for OCR, because the system recogniser writes its caches.
- Address space is capped at 3 GiB on Linux. macOS does not enforce RLIMIT_AS, so on the Mac
  memory is bounded only by the input limits below and by the timeouts.
- A crash, a CPU-limit kill or a timeout fails that file and its pass continues. A fresh
  worker starts for the next file, and workers are recycled after 200 requests.
- An answer over 64 MB also replaces the worker: its unread bytes would otherwise be read as
  the next answer's length and fail every later file. An answer of the wrong shape counts
  as a crash for that file, never as a reason to stop the pass.

**Own parsers for Office, written for hostile input** (`extract/ooxml.py`).
- A zip guard limits a package to:
  - 5,000 parts;
  - 64 MB unpacked per part and 256 MB per package;
  - a ratio of 100 between unpacked and packed size for parts over 1 MB.

  It refuses encrypted parts and old binary .doc/.ppt/.xls (an OLE header means
  "password-protected or old format").
- XML is read with defusedxml and a DTD is refused outright, so neither entity expansion nor
  external entities get through.
- Relationship targets outside the package are ignored.
- Elements are matched by local name, so Strict OOXML is read too.
- What is kept is what a reader sees, with where it is:
  - **Word:** sections by heading path ("Регламент › Эскалация", localised style names
    included); lists; tables row by row; footnotes and endnotes. Deleted revisions, field
    codes and **hidden text** are left out, whether hidden by direct formatting or by a
    character or paragraph style (followed through `basedOn`).
  - **PowerPoint:** slide number and title, text, tables and **speaker notes**. Slides are
    ordered as in the deck, not by file name. **Hidden slides**, **hidden shapes** (the
    Selection Pane's eye) and slide-number/footer placeholders are left out.
  - **Excel:** each row is rendered as "Column title: value; …", with dates from number
    formats (both 1900 and 1904 date systems). Rows are grouped into citable ranges
    ("Бюджет, строки 2–40"). **Hidden sheets, rows and columns** are left out.
- Hidden content is left out on purpose. It is invisible to the person who saved the file
  and the classic place to plant an instruction for a model.
- One budget bounds the output: 2,000,000 characters per document, headings and section
  names included. A heading, slide title or sheet name is clipped to 100 characters and a
  heading path to 200, and every part pays for its section. Otherwise a file of huge
  headings over one-letter paragraphs would repeat them in every part and grow without
  limit (on the Mac, where memory is not capped).

**Scans: the system's own recogniser, cached.**
- A PDF page with fewer than 40 letters and digits that draws an image counts as scanned.
- Pictures (PNG, JPEG, HEIC, TIFF, WebP, BMP, GIF) are one page each.
- Pages are recognised by macOS Vision (`VNRecognizeTextRequest`, accurate, ru-RU + en-US,
  language correction), through PyObjC in the optional `ocr` extra:
  - nothing is downloaded, nothing leaves the Mac;
  - PDF pages are rendered at 200 dpi, capped at 4,096 px a side;
  - pictures are thumbnailed with their EXIF rotation.
- A picture's header is checked against an 80-megapixel limit before any decoder sees it.
- Text goes to `ocr_cache` keyed by (full SHA-256, page, engine). A rename, a re-pass or a
  resumed interruption never recognises a page twice.
- OCR runs after all typed files of a pass, newest first, at most 30 pages per file
  (`MC_FOLDERS_OCR_MAX_PAGES`).
- Without Vision (Linux, the extra not installed, `MC_FOLDERS_OCR=false`) scans wait in
  status `ocr` with the reason shown, and are read when a recogniser appears.

**Citations name the place.** Chunks carry page and section:
- `Work/deck/roadmap.pptx, слайд 2 › Платежи`;
- `Work/costs.xlsx › Подрядчики, строки 2–3`;
- `Work/runbook.docx › Регламент › Эскалация`;
- `Work/scan.pdf, стр. 2`.

The UI says "слайд" for decks.

**Surfaces, local mode only.**
- `mc folders add|list|show|remove|sync|watch`.
- `mc serve` starts the watcher (`MC_FOLDERS_WATCH`).
- The knowledge-base page lists folders, their counts and what was not read, with a
  "Проверить" button. Folders are connected from the command line only: a web page cannot
  point the server at a path.
- Local uploads accept the new formats through their own worker, so an upload never waits
  behind a folder pass.
- A document held by a folder cannot be deleted from the UI (409 with the file's path):
  it would come back on the next pass.
- In `MC_MODE=demo` none of it exists: the routes are not registered (404), the CLI refuses,
  uploads stay .md/.txt/.pdf parsed in-process, and the demo seed reads only the top level
  of `bench/kb/docs` (scans are in `docs/scans/`).

**Rejected.**
- Converting with LibreOffice or Pandoc: a large external binary and a parser surface we
  cannot limit.
- python-docx / python-pptx / openpyxl: they build the whole document as objects, offer no
  limits on the zip underneath, and leave hidden runs, slides and sheets for every caller to
  remember to skip.
- Tesseract: a native dependency and language data to ship and keep current, while Vision is
  already on every Mac.
- Trusting watcher events: they are lost on sleep and on overflow.

## Measurements

Apple M1 Pro, macOS 27.2, `intfloat/multilingual-e5-small` on ONNX Runtime (CPU).

**Search quality** (`mc kb-eval`, `bench/kb`). The corpus grew by three Office files and two
scans (`tools/make_office_docs.py`) and six questions. The new questions are answered from
speaker notes, cells with dates, a Word section next to a planted instruction, a scanned
page and a screenshot.

| | Corpus | Hybrid recall@1 | Recall@5 | Recall@10 | MRR | p95 latency |
|---|---|---:|---:|---:|---:|---:|
| before (17 questions with an answer) | 15 sources, 32 chunks | 65% | 94% | 100% | 0.79 | 6.1 ms |
| after (23 questions with an answer) | 20 sources, 45 chunks | 70% | 96% | 100% | 0.83 | 7.6 ms |

- The 17 old questions keep exactly their hybrid ranks (16 of 17 in the top 5, as before).
- The six new ones rank 1, 1, 1, 2, 1, 1.
- q18 ("бюджет на корпоратив") is still unanswerable. The hidden slide holds the answer, so
  leaking hidden slides would have turned it into a hit.
- Plain full-text search ranks q03 ("INC-4821") 4th now instead of 1st. More chunks raised
  the IDF of "INC", which the postmortem of another incident repeats. Hybrid search keeps
  q03 at rank 1 through its exact-identifier boost.

**Indexing a folder** (`mc bench-folders`). Generated files, each with its own text, in five
formats plus scanned pages:

| Folder | First pass | Unchanged pass | 1 file edited | 1 renamed | 1 deleted |
|---|---:|---:|---:|---:|---:|
| 101 files (0.3 MB, 3 OCR pages), e5 | 6.7 s | 3 ms, 0 files read | 0.08 s | < 0.01 s | < 0.01 s |
| 1,001 files (2.6 MB, 10 OCR pages), e5 | 55.6 s (18 files/s) | 14 ms, 0 files read | 0.09 s | 0.01 s | 0.01 s |
| 1,000 files, fake embedder | 2.3 s (433 files/s) | 12 ms, 0 files read | 0.21 s | 0.01 s | 0.01 s |

- Embedding dominates the first pass: parsing and storing 1,000 files take about 2.3 s, and
  the e5 vectors take the other 53 s.
- A rename is linked without parsing or embedding.
- Vision OCR takes about 0.8 s for the first page (loading the model in the worker), then
  about 0.15 s per page.

**Tests.** 608 offline tests; fixtures are generated by code, nothing is downloaded. Among
them:
- zip bomb, lying part sizes, entity expansion and external entities;
- an executable or a PDF renamed to .docx/.png, a pixel bomb;
- a worker killed mid-file, a worker past its time limit, a path swapped for a symlink after
  opening, no keys in the worker's environment;
- symlinks out of the folder, an unlistable directory, an unplugged folder, the file limit;
- rename, copy, edit, a file being written, OCR resumed from its cache;
- an instruction in a .docx and in a file name flagged by the prompt's injection check;
- the demo without folder routes.

The Vision tests run where the `ocr` extra is installed and are skipped on Linux CI.

## Review fixes

A code review of the first version found, and this revision fixes, with a regression test
for each:
- an oversized worker answer left the worker out of step, failing every later file;
- recognition failing on one scanned page removed the typed pages of the same PDF;
- hidden Excel rows and columns, hidden slide shapes and text hidden by a Word style were
  indexed;
- heading paths and titles were outside the character budget;
- a timeout under load marked a file failed until it changed;
- the same content stored by two writers at once failed the pass.

Search quality is unchanged on the extended `bench/kb`: hybrid recall@5 96%, MRR 0.83.

## Consequences

- One more process per server and one per upload stream (started on first use).
- Old binary .doc/.ppt/.xls and password-protected files are listed as "not read" with the
  reason. Converting them is the user's call.
- After a rename, a chunk's full-text field still holds the old file name until the content
  changes. The citation shows the new name; only a search for the old name may still find it.
- Scans are read on the Mac only. On a Linux server they stay pending, shown as such.
- macOS does not enforce the memory cap. A parser bug that allocates without bound is
  stopped by the CPU limit and the timeout, not by an address-space limit.
- Not tested: iCloud Drive placeholders (files not downloaded yet), network shares, and
  folders of more than 20,000 files (the default limit).
