"""Apply manual review decisions to a raw fif.

Reads the per-subject ``label.txt`` (IC labels) and ``bads.txt`` (manual
bad time segments) written by the osl-manual-ica review page + server,
then applies the ICA decomposition with bad ICs excluded and saves the
cleaned raw alongside the input.

Run:
    python apply_labels.py /path/to/ica_root /path/to/raw_root sub-001

``ica_root``  must contain ``<subject>/label.txt`` (and optionally bads.txt).
``raw_root`` must contain ``<subject>/<subject>_preproc-raw.fif`` and
``<subject>/<subject>_ica.fif`` (the ICA solution saved by osl-ephys when
``manual_ica`` is in your config).
"""
import sys
from pathlib import Path

import mne

from osl_manual_ica import parse_label_txt, parse_bads_txt


def apply_one(ica_root, raw_root, subject, overwrite=False):
    raw_path  = Path(raw_root) / subject / f'{subject}_preproc-raw.fif'
    ica_path  = Path(raw_root) / subject / f'{subject}_ica.fif'
    label_txt = Path(ica_root) / subject / 'label.txt'
    bads_txt  = Path(ica_root) / subject / 'bads.txt'
    out_path  = Path(raw_root) / subject / f'{subject}_after_ica-raw.fif'

    bad_ics, n_unsure, n_unlabeled, warnings = parse_label_txt(label_txt)
    if warnings:
        print(f'{subject}: {len(warnings)} bad lines in label.txt:')
        for w in warnings:
            print(f'  {w}')
        return
    if n_unlabeled:
        print(f'{subject}: {n_unlabeled} unlabeled ICs - review not finished, skip')
        return
    bad_segs = parse_bads_txt(bads_txt)

    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
    if bad_segs:
        raw.annotations.append([s for s, _ in bad_segs],
                               [d for _, d in bad_segs],
                               ['BAD_manual'] * len(bad_segs))
    ica = mne.preprocessing.read_ica(ica_path, verbose=False)
    out_of_range = [i for i in bad_ics if i >= ica.n_components_]
    if out_of_range:
        print(f'{subject}: label.txt references IC indices >= '
              f'n_components_={ica.n_components_}: {out_of_range}')
        return
    ica.exclude = bad_ics
    cleaned = ica.apply(raw, verbose=False)
    cleaned.save(out_path, overwrite=overwrite, verbose=False)
    print(f'{subject}: removed {len(bad_ics)} bad ICs '
          f'(unsure={n_unsure}, bad segs={len(bad_segs)}) -> {out_path.name}')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('usage: apply_labels.py <ica_root> <raw_root> <subject>')
    apply_one(sys.argv[1], sys.argv[2], sys.argv[3], overwrite=True)
