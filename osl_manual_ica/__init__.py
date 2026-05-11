"""Manual ICA review for osl-ephys / MNE-Python pipelines.

The package adds one preprocessing wrapper, ``manual_ica``, that fits an
ICA decomposition and writes a per-subject HTML review page. The page lets
the user click through ICs and label them ``good`` / ``bad`` / ``unsure``
(plus mark bad time segments) entirely in a browser; results are written
back to ``label.txt`` / ``bads.txt`` by the bundled review server.

Typical usage inside an osl-ephys ``run_proc_chain`` config::

    from osl_manual_ica import manual_ica
    config = {'preproc': [
        ...,
        {'manual_ica': {'n_components': 0.999, 'picks': 'eeg',
                        'outdir': '/path/to/ica_review',
                        'subject': 'sub-001'}},
    ]}
    run_proc_chain(config, infile, extra_funcs=[manual_ica], ...)

To review the results, run the bundled HTTP server inside the IC dir::

    python -m osl_manual_ica.review_server 8000
    # then open http://localhost:8000/<subject>/single_ic.html
"""
from .ica import manual_ica
from .io import parse_label_txt, parse_bads_txt

__all__ = ['manual_ica', 'parse_label_txt', 'parse_bads_txt']
__version__ = '0.2.0'
