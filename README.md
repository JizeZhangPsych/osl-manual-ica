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

## Use in an osl-ephys pipeline

```python
from osl_ephys.preprocessing import run_proc_chain
from osl_manual_ica import manual_ica

config = {
    'preproc': [
        # ... your usual filtering / bad-segment detection stages ...
        {'manual_ica': {
            'n_components': 0.999,
            'picks':        'eeg',
            'l_freq':       1.0,
            'outdir':       '/path/to/manual_ica_review',  # IC root
            'subject':      'sub-001',                     # subdir name
        }},
    ]
}
run_proc_chain(config, infile='sub-001_raw.fif',
               extra_funcs=[manual_ica])
```

`outdir` and `subject` are optional. They fall back, in order, to:

1. `dataset['target_pth'] / 'ica'` and `dataset['subject']` (the
   convention used by [semp](https://github.com/) when wired into its
   `initialize` extra_func), then
2. `<cwd>/manual_ica_review/<raw filename stem>/`.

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
osl-ica-review 8000              # or:  python -m osl_manual_ica.review_server 8000
# then open: http://localhost:8000/<subject>/single_ic.html
```

Keyboard shortcuts (shown in the on-page footer):

| Key  | Action                                   |
|------|------------------------------------------|
| `K`  | mark current IC **bad**                  |
| `J`  | mark current IC **good**                 |
| `⌫`  | mark current IC **unsure**               |
| `↑`/`↓` | previous / next IC                    |
| `H`/`L` | previous / next zoom window           |
| `B`  | open the "add bad segment" modal         |
| `V`  | toggle between `single_ic` / `between_ic`|

State (current IC + zoom window) is encoded in the URL hash, so it round-trips
across page reloads and view toggles.

## Apply your decisions

After labelling, the saved `label.txt` is plain text — load it from your own
script and pass the `bad` IC indices to `mne.preprocessing.ICA.apply`. Bad
time segments from `bads.txt` are space-separated `<start>\t<end>` lines (in
recording-relative seconds) suitable for appending to
`raw.annotations` as `BAD_*` annotations before applying the ICA.

There is an example end-to-end script under `examples/`.

## License

Apache-2.0. See [LICENSE](LICENSE).
