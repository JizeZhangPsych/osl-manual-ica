# osl-manual-ica

A small add-on to [osl-ephys](https://github.com/OHBA-analysis/osl-ephys) for
**manual ICA review** in EEG / MEG / EEG-fMRI preprocessing pipelines.

`osl_manual_ica.manual_ica` is a drop-in `extra_funcs` wrapper for
`osl_ephys.preprocessing.run_proc_chain` that:

1. Fits an ICA decomposition of the raw data.
2. Renders a per-IC SVG (topomap, segment image + ERP, spectrum, variance
   scatter, full timecourse) plus per-window zoom strips and a "clean"
   strip per supplementary channel (ECG/EOG/EMG).
3. Writes two HTML review pages per subject:
   * **`single_ic.html`** — deep-dive view of one IC at a time.
   * **`between_ic.html`** — five-IC compare view with the supp-channel
     traces above for side-by-side artefact spotting.
4. Auto-flags candidates based on ECG (CTPS), EOG (z-score) and (optionally)
   gradient-artefact harmonics, but never auto-removes anything — labels are
   set by you in the browser.

A bundled HTTP server (`osl-ica-review` / `python -m osl_manual_ica.review_server`)
serves the pages and persists `label.txt` (per-IC `good`/`bad`/`unsure`) and
`bads.txt` (manual bad time segments) to disk via two POST endpoints.
Everything else is static — your existing `python -m http.server` works too,
but the labels won't save.

## Install

```bash
pip install -e .
```

## Package layout

```
osl_manual_ica/
├── __init__.py        # public API: manual_ica, parse_label_txt, parse_bads_txt
├── ica.py             # the manual_ica orchestrator (extra_func entry point)
├── config.py          # DEFAULT_USERARGS  (also the strict-mode schema)
├── helpers.py         # signal/dataset helpers (no matplotlib)
├── vis.py             # matplotlib rendering primitives + axis layout constants
├── html.py            # _write_review_html template-substitution
├── io.py              # parse_label_txt / parse_bads_txt
├── review_server.py   # the osl-ica-review HTTP server
└── templates/
    ├── single_ic.html
    └── between_ic.html
```

If you only want to *call* the wrapper, `from osl_manual_ica import
manual_ica` is the only import you need. If you're hacking on the
rendering (new per-IC plot, alternate layout) edit `vis.py`; if you're
changing the HTML/JS, edit `templates/`.

## Use in an osl-ephys pipeline

`manual_ica` reads the **subject ID** from `dataset['subject']` — *not*
from `userargs`. This is deliberate: `run_proc_batch` shares one
`userargs` dict across the whole batch, so a userargs-supplied subject
would clobber every subject's review folder with the first subject's ID.
Add a tiny extra_func upstream that sets `dataset['subject']`:

```python
from osl_ephys.preprocessing import run_proc_chain
from osl_manual_ica import manual_ica

def init(dataset, userargs):
    dataset['subject'] = userargs['subject_id']   # one per call
    return dataset

config = {
    'preproc': [
        {'init': {'subject_id': 'sub-001'}},
        # ... your usual filtering / bad-segment detection stages ...
        {'manual_ica': {
            'n_components': 0.999,
            'picks':        'eeg',
            'l_freq':       1.0,
            'outdir':       '/path/to/manual_ica_review',   # IC root
        }},
    ]
}
run_proc_chain(config, infile='sub-001_raw.fif',
               extra_funcs=[init, manual_ica])
```

If you're using `run_proc_batch` over many subjects, pass the per-subject
ID via the `subjects=` argument (osl-ephys's standard mechanism) and have
`init` pull it from `userargs` accordingly. semp users get this for free —
its `initialize` extra_func already populates `dataset['subject']`.

**`outdir` resolution** (it *is* batch-constant, so userargs is fine):

1. `userargs['outdir']`
2. `dataset['target_pth'] / 'ica'` (semp convention)
3. `<cwd> / manual_ica_review/`

The full list of userarg knobs lives in `osl_manual_ica.config.DEFAULT_USERARGS`
— it doubles as the strict-mode schema, so any unknown key (including
`subject`) raises `KeyError`.

Outputs land at `<outdir>/<subject>/`:

```
<outdir>/<subject>/
├── ic_000.svg           # one main SVG per IC
├── ic_001.svg
├── ...
├── topos/ic_NNN.svg     # square topomap per IC (used by between_ic view)
├── zoomed/              # per-IC, per-window zoom strips (h-key navigation)
├── zoomed_clean/        # axis-less "clean" strips for the compare view,
│                        #   plus supp_<ch>_w*.svg for ECG/EOG/EMG
├── single_ic.html       # deep-dive review page (default landing)
├── between_ic.html      # compare view (V key toggles)
├── label.txt            # written by the server when you press K/J/⌫/...
└── bads.txt             # written by the server B-key modal
```

## Reviewing

Start the bundled server inside the IC root, then open the page in any
browser:

```bash
cd <outdir>                               # the folder containing <subject>/ subdirs
osl-ica-review 8000                       # or: python -m osl_manual_ica.review_server 8000
# then open: http://localhost:8000/<subject>/single_ic.html
```

The server binds to `127.0.0.1` (loopback) by default — the save endpoints
write files inside cwd, so this is the right default on a shared host. Pass
`--host 0.0.0.0` if you really want to expose the page on the network.
Path-traversal POSTs (e.g. `/../etc/save_label`) are rejected with HTTP 403.

If autosave fails (server down, dropped connection, …) the page shows a
sticky red banner with two **Download …** buttons so you can grab a local
copy of `label.txt` / `bads.txt` instead of losing work; the banner clears
automatically when the next save succeeds.

Keyboard shortcuts (shown in the on-page footer):

| Key  | Action                                   |
|------|------------------------------------------|
| `K`  | **Keep** current IC (= `good`)           |
| `⌫`  | **Delete** current IC (= `bad`)          |
| `J`  | **Jury's out** (= `unsure`; kept but flagged for re-review) |
| `↑`/`↓` | previous / next IC                    |
| `H`/`L` | previous / next zoom window           |
| `B`  | open the "add bad segment" modal         |
| `V`  | toggle between `single_ic` and `between_ic` views |

State (current IC + zoom window) is encoded in the URL hash, so it round-trips
across page reloads and view toggles.

## Apply your decisions

`label.txt` is plain text (`ICnnn: good|bad|unsure|unlabeled`); `bads.txt`
is `<start>\t<end>` floats (recording-relative seconds). The package ships
the canonical parsers — use these instead of rolling your own regex:

```python
from osl_manual_ica import parse_label_txt, parse_bads_txt

bad_ics, n_unsure, n_unlabeled, warnings = parse_label_txt('label.txt')
bad_segs = parse_bads_txt('bads.txt')   # list of (onset_s, duration_s)
```

`warnings` is a list of unparsable IC-looking lines (typo'd state name etc.) — fail-loud on it instead of silently treating a typo as "unlabeled". And remember to bounds-check your IC indices against `ica.n_components_` before passing them to `ica.exclude`.

A full apply-recipe is at [`examples/apply_labels.py`](examples/apply_labels.py).

## License

Apache-2.0. See [LICENSE](LICENSE).
