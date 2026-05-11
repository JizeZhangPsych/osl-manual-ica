import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import mne
from mne.preprocessing import ICA
from osl_ephys.utils.logger import log_or_print

from ._utils import ensure_dir, proc_userargs, mean_psd_in_band


# Axis positions for the IC summary figure (normalized figure coords).
# Main figure is 12 x 5; zoom figure is 12 x 1. Stacked, the HTML view is
# 12 x 6 = 2:1. Inside the main, row 1 ~ 40 % of fig height (topo + img/ERP),
# row 2 ~ 28 % (spectrum + variance), row 3 ~ 14 % (full timecourse) - the
# remainder is gaps/labels. Topomap is square: w.12 = 0.167.12 = 2.0 in,
# h.5 = 0.40.5 = 2.0 in.
# [left, bottom, width, height]
_AX_TOPO     = [0.04, 0.55, 0.167, 0.40]
_AX_IMAGE    = [0.25, 0.66, 0.71,  0.29]
_AX_ERP      = [0.25, 0.55, 0.71,  0.10]

_AX_SPEC     = [0.04, 0.27, 0.44, 0.22]
_AX_VAR      = [0.55, 0.27, 0.34, 0.22]
_AX_VHIST    = [0.90, 0.27, 0.06, 0.22]

_AX_TC_FULL  = [0.04, 0.08, 0.92, 0.10]   # row 3: full IC timecourse

_TEMPLATE_DIR        = Path(__file__).parent / 'templates'
_SINGLE_IC_TEMPLATE  = _TEMPLATE_DIR / 'single_ic.html'
_BETWEEN_IC_TEMPLATE = _TEMPLATE_DIR / 'between_ic.html'


def _good_mask(raw):
    """Boolean mask of length ``raw.n_times``: True iff sample is NOT inside any
    annotation whose description starts with 'bad' (case-insensitive)."""
    n = raw.n_times
    sfreq = raw.info['sfreq']
    first_time = raw.first_samp / sfreq
    mask = np.ones(n, dtype=bool)
    for ann in raw.annotations:
        if str(ann['description']).lower().startswith('bad'):
            i0 = max(0, int(round((ann['onset'] - first_time) * sfreq)))
            i1 = min(n, int(round((ann['onset'] + ann['duration'] - first_time) * sfreq)))
            if i1 > i0:
                mask[i0:i1] = False
    return mask


def _nice_tick_step(span, target_n=8):
    """Pick a nice major-tick step (1, 2, 5 x 10^k) for a given axis span."""
    if span <= 0:
        return 1.0
    target = span / target_n
    exp = math.floor(math.log10(target))
    base = target / (10 ** exp)
    if base < 1.5:
        nice = 1
    elif base < 3.5:
        nice = 2
    elif base < 7.5:
        nice = 5
    else:
        nice = 10
    return nice * (10 ** exp)


def _draw_ic_properties(ica, raw, ic_idx, fig, src_data,
                        epochs_src=None, good_mask=None, is_flagged=False,
                        seg_len=2.0, spec_type='linear', spec_freq_max=45.0,
                        psd_resolution=0.05, zoom_window=20.0,
                        ecg_event_times=None):
    """Draw the IC summary into ``fig``.

    Row 1 (top):    topomap | segment image + ERP/ERF
    Row 2 (middle): single spectrum (linear or dB, 0-spec_freq_max Hz)
                    | variance scatter + KDE histogram
    Row 3 (bottom): split into two stacked subrows, both full-width:
                    - zoom: ``zoom_window`` s window centred on the
                      max-variance segment, with red v heartbeat marks
                      below the x-axis (if ``ecg_event_times`` given);
                    - full IC timecourse, with the zoom window highlighted.

    spec_type     : 'linear' (default) | 'db'
    spec_freq_max : Hz upper limit for the spectrum (default 45)
    zoom_window   : seconds in the zoom subrow (default 20)
    ecg_event_times : 1-D array of times (s, relative to recording start) of
                      detected R-peaks; ``None`` to skip heartbeat marks.
    """
    import matplotlib.transforms as mtransforms
    from mne.epochs import make_fixed_length_epochs
    from mne.viz.topomap import _plot_ica_topomap
    from mne.viz.epochs import plot_epochs_image
    from mne.stats.parametric import _parametric_ci
    from scipy.stats import gaussian_kde

    topo_ax    = fig.add_axes(_AX_TOPO,    label='topomap')
    image_ax   = fig.add_axes(_AX_IMAGE,   label='image')
    erp_ax     = fig.add_axes(_AX_ERP,     label='erp')
    spec_ax    = fig.add_axes(_AX_SPEC,    label='spec')
    var_ax     = fig.add_axes(_AX_VAR,     label='var')
    vhist_ax   = fig.add_axes(_AX_VHIST,   label='vhist')
    tc_full_ax = fig.add_axes(_AX_TC_FULL, label='tc_full')

    # -- 1. Topomap ---------------------------------------------------------
    _plot_ica_topomap(ica, ic_idx, show=False, axes=topo_ax)

    # -- 2. Fixed-length epochs of ICA sources -----------------------------
    # Allow caller to pass a precomputed epochs_src/good_mask (cheaper across
    # ICs); fall back to building them here.
    if epochs_src is None:
        epochs_src = make_fixed_length_epochs(
            ica.get_sources(raw), duration=seg_len, preload=True,
            reject_by_annotation=True, proj=False, verbose=False,
        )
    if good_mask is None:
        good_mask = _good_mask(raw)
    n_epochs = len(epochs_src)
    sfreq = raw.info['sfreq']
    seg_samples = int(round(seg_len * sfreq))
    n_total_segs = max(1, raw.n_times // seg_samples)
    dropped_pct = (n_total_segs - n_epochs) / n_total_segs * 100.0
    # Original segment index of each kept epoch (so the variance scatter can
    # leave gaps at bad-segment x-positions).
    seg_idx_orig = ((epochs_src.events[:, 0] - raw.first_samp) // seg_samples)

    # -- 3. Segment image + ERP/ERF -----------------------------------------
    plot_epochs_image(
        epochs_src, picks=ic_idx, axes=[image_ax, erp_ax],
        combine=None, colorbar=False, show=False,
        ts_args={'truncate_xaxis': False, 'show_sensors': False, 'ci': _parametric_ci},
    )
    t0, t1 = float(epochs_src.times[0]), float(epochs_src.times[-1])
    seg_step = _nice_tick_step(t1 - t0)
    # Image cleanup FIRST: image_ax shares x-axis with erp_ax (set up by
    # plot_epochs_image), so use tick_params (visual only) to hide image's
    # x-ticks without overwriting the locator that erp_ax needs.
    image_ax.set_xlim(t0, t1)
    image_ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    image_ax.set_ylim(-0.5, n_epochs + 0.5)
    image_ax.set_title(
        f'IC {ic_idx:03d}  -  {seg_len:g}s segment image + ERP/ERF',
        fontsize=11, fontweight='bold',
        color='firebrick' if is_flagged else 'black',
    )
    image_ax.set_ylabel('Segment', fontsize=8)
    # ERP tick setup last so it wins on the shared axis. Use explicit set_xticks
    # to bypass any other locator that may have been installed.
    erp_ax.set_xlim(t0, t1)
    erp_ticks = np.arange(0.0, t1 + seg_step / 2, seg_step)
    erp_ax.set_xticks(erp_ticks)
    erp_ax.set_xlabel('')
    erp_ax.set_ylabel('AU', fontsize=7)
    erp_ax.tick_params(axis='x', which='both', bottom=True, labelbottom=True, labelsize=7)
    erp_ax.tick_params(axis='y', labelsize=7)

    # -- 4. PSD computation (Welch on GOOD samples only) -------------------
    n_fft = int(round(sfreq / psd_resolution))
    good_ic_data = src_data[ic_idx:ic_idx + 1, good_mask]
    n_fft = min(n_fft, good_ic_data.shape[1])
    while True:
        try:
            psds_arr, freqs = mne.time_frequency.psd_array_welch(
                good_ic_data, sfreq=sfreq,
                fmin=0, fmax=sfreq / 2.0, n_fft=n_fft, verbose=False,
            )
            break
        except (ValueError, RuntimeError) as e:
            if n_fft <= 256:
                raise
            n_fft = n_fft // 2
            log_or_print(f'[manual_ica] PSD failed ({e}), retry n_fft={n_fft}')
    psds_mean = psds_arr.squeeze()  # (n_freqs,)

    # -- 5. Single spectrum (linear by default, dB optional) ----------------
    spec_mask = freqs <= spec_freq_max
    fp, pp = freqs[spec_mask], psds_mean[spec_mask]
    if spec_type == 'db':
        pp = 10.0 * np.log10(np.maximum(pp, 1e-30))
        spec_ylabel = 'dB'
    else:
        spec_ylabel = 'Power (AU)'
    if len(fp) > 1:
        spec_ax.plot(fp, pp, color='k', lw=1)
    spec_ax.set_xlim(0, spec_freq_max)
    spec_step = _nice_tick_step(spec_freq_max)
    spec_ax.xaxis.set_major_locator(MultipleLocator(spec_step))
    # spec_ax.set_title(f'Spectrum ({spec_type}, 0-{spec_freq_max:g} Hz)', fontsize=10)
    spec_ax.set_xlabel(
        f'Spectrum ({spec_type})   Frequency (Hz)   range 0-{spec_freq_max:g} Hz',
        fontsize=8,
    )
    spec_ax.set_ylabel(spec_ylabel, fontsize=8)
    spec_ax.tick_params(labelsize=7)

    # -- 6. Variance scatter + KDE histogram (separate, non-overlapping) ----
    # Scatter at the ORIGINAL segment index so bad segments leave visible gaps.
    epoch_data = epochs_src.get_data()
    epoch_var = np.var(epoch_data[:, ic_idx, :], axis=1)
    var_ax.scatter(seg_idx_orig, epoch_var, alpha=0.5, facecolor=[0, 0, 0], lw=0)
    var_ax.set_xlim(-0.5, n_total_segs - 0.5)
    # var_ax.set_title(
        # f'Dropped segments: {dropped_pct:.2f} %  '
        # f'({n_total_segs - n_epochs}/{n_total_segs})',
        # fontsize=10,
    # )
    var_ax.set_xlabel(f'Segment (gaps = bad seg: {dropped_pct:.2f}% ({n_total_segs - n_epochs}/{n_total_segs}))', fontsize=8)
    var_ax.set_ylabel('Variance (AU)', fontsize=8)
    var_ax.tick_params(labelsize=7)
    var_ylim = var_ax.get_ylim()
    vhist_ax.hist(epoch_var, orientation='horizontal', color='k', alpha=0.5)
    try:
        kde = gaussian_kde(epoch_var)
        x = np.linspace(var_ylim[0], var_ylim[1], 50)
        kde_vals = kde(x)
        kde_vals /= kde_vals.max() or 1.0
        kde_vals *= vhist_ax.get_xlim()[-1] * 0.9
        vhist_ax.plot(kde_vals, x, color='k')
    except np.linalg.LinAlgError:
        pass
    vhist_ax.set_ylim(var_ylim)
    vhist_ax.set_yticks([])
    vhist_ax.set_xlabel('')
    vhist_ax.tick_params(labelsize=6)

    # -- 7. Full IC timecourse (NaN-masked bad samples). Zoom is now its
    #       own SVG file (one per fixed time window) - see _render_ic_zoom.
    n_total   = src_data.shape[1]
    total_dur = n_total / sfreq
    f_data = src_data[ic_idx, :].astype(float, copy=True)
    f_data[~good_mask] = np.nan
    f_times = np.arange(n_total) / sfreq
    tc_full_ax.plot(f_times, f_data, lw=0.4, color='k')
    tc_full_ax.set_xlim(0, total_dur)
    f_step = _nice_tick_step(total_dur)
    tc_full_ax.xaxis.set_major_locator(MultipleLocator(f_step))
    # tc_full_ax.set_title('Full IC timecourse', fontsize=10)
    tc_full_ax.set_xlabel(
        f'Full IC timecourse,   Time (s)   range 0-{total_dur:.0f} s',
        fontsize=8,
    )
    tc_full_ax.set_yticks([])
    for spine in ['top', 'right', 'left']:
        tc_full_ax.spines[spine].set_visible(False)
    tc_full_ax.tick_params(labelsize=7)


def _plot_ic_summary(ica, raw, ic_idx, src_data, save_dir,
                     epochs_src=None, good_mask=None,
                     is_flagged=False, latex_mode=False,
                     seg_len=2.0, spec_type='linear', spec_freq_max=45.0,
                     psd_resolution=0.05, zoom_window=20.0,
                     ecg_event_times=None):
    """Save the main per-IC SVG (rows 1+2 + full timecourse). The zoom row
    is no longer in this file - see ``_render_ic_zoom`` for the per-window
    SVGs that the HTML overlays alongside this one.

    The figure is saved WITHOUT ``bbox_inches='tight'`` so the SVG dimensions
    exactly match the figsize. This matters because the HTML page positions
    a click-to-jump zone + gold zoom-window overlay over the full-timecourse
    axes using the literal ``_AX_TC_FULL`` fractions; tight bbox would crop
    margins and shift those fractions.
    """
    fig = plt.figure(figsize=(12, 5))
    try:
        _draw_ic_properties(
            ica, raw, ic_idx, fig, src_data,
            epochs_src=epochs_src, good_mask=good_mask,
            is_flagged=is_flagged,
            seg_len=seg_len, spec_type=spec_type, spec_freq_max=spec_freq_max,
            psd_resolution=psd_resolution, zoom_window=zoom_window,
            ecg_event_times=ecg_event_times,
        )
    except Exception as e:
        import traceback
        log_or_print(f'[manual_ica] _draw_ic_properties failed for IC {ic_idx}: {e}')
        log_or_print(traceback.format_exc())

    stem = save_dir / f'ic_{ic_idx:03d}'
    fig.savefig(str(stem) + '.svg')
    plt.close(fig)


def _robust_minmax(arr, k=15.0):
    """Median +/- k*MAD on finite values; falls back to true min/max if MAD=0."""
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return -1.0, 1.0
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    if mad == 0.0:
        return float(np.min(a)), float(np.max(a))
    return med - k * mad, med + k * mad


def _safe_chname(name):
    """Filename-safe channel name (alnum or underscore)."""
    return ''.join(c if c.isalnum() else '_' for c in str(name))


def _pick_supp_channels(raw):
    """List of (display_name, file_safe_name) for ECG/EOG/EMG channels."""
    types = raw.get_channel_types()
    out = []
    for i, t in enumerate(types):
        if t in ('ecg', 'eog', 'emg'):
            name = raw.ch_names[i]
            out.append((name, _safe_chname(name)))
    return out


def _render_ic_topo(ica, ic_idx, save_dir):
    """Save a square topomap SVG for one IC -> <save_dir>/topos/ic_NNN.svg."""
    from mne.viz.topomap import _plot_ica_topomap
    out = save_dir / 'topos' / f'ic_{ic_idx:03d}.svg'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(1.6, 1.6))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    try:
        _plot_ica_topomap(ica, ic_idx, show=False, axes=ax)
    except Exception:
        pass
    fig.savefig(str(out))
    plt.close(fig)


def _render_zoom_clean(data_1d, sfreq, save_path, window_idx, zoom_window,
                       good_mask=None, robust_k=15.0, scale='robust_minmax'):
    """Single-channel "clean" zoom strip for view 2: no axes/ticks/heartbeat.
    Y-limits are robust (median +/- k*MAD over the WHOLE channel) so the
    y-scale stays stable across windows; out-of-range samples are clipped at
    the axes box and tallied as small ^N (above) and vN (below) markers in
    the right corner. Other ``scale`` values raise NotImplementedError."""
    if scale != 'robust_minmax':
        raise NotImplementedError(f'scale={scale!r} not implemented')
    n = len(data_1d)
    total_dur = n / sfreq
    ws = window_idx * zoom_window
    we = min(ws + zoom_window, total_dur)
    if ws >= total_dur:
        return
    i0, i1 = int(ws * sfreq), int(we * sfreq)
    z = data_1d[i0:i1].astype(float, copy=True)
    if good_mask is not None:
        z[~good_mask[i0:i1]] = np.nan
    t = np.arange(i0, i1) / sfreq

    lo, hi = _robust_minmax(data_1d, k=robust_k)

    fig = plt.figure(figsize=(12, 1))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.plot(t, z, lw=0.7, color='k', clip_on=True)
    ax.set_xlim(ws, we)
    ax.set_ylim(lo, hi)
    ax.set_axis_off()

    # Clip-count indicators (NaN-safe: NaN comparisons always evaluate False).
    # Use \uXXXX escapes so the source file stays latin-1 (osl-ephys embeds
    # this file's source into info['description']).
    n_above = int(np.sum(z > hi))
    n_below = int(np.sum(z < lo))
    if n_above:
        ax.text(0.995, 0.95, f'\u25b2{n_above}', ha='right', va='top',
                transform=ax.transAxes, fontsize=8, color='#cc3333',
                fontweight='bold', clip_on=False)
    if n_below:
        ax.text(0.995, 0.05, f'\u25bc{n_below}', ha='right', va='bottom',
                transform=ax.transAxes, fontsize=8, color='#3333cc',
                fontweight='bold', clip_on=False)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(save_path))
    plt.close(fig)
    # Force the SVG to *stretch* (non-uniformly) into whatever box the HTML
    # slot has. matplotlib emits no preserveAspectRatio attr -> browser
    # defaults to "xMidYMid meet" (letterbox), which makes background-size:
    # 100% 100% on the slot ineffective. Inject "none" on the root <svg>
    # element. The clean strip has no labels so the distortion is harmless.
    _force_svg_stretch(save_path)


_SVG_ROOT_RX = re.compile(rb'<svg\b([^>]*)>')


def _force_svg_stretch(path):
    """Add ``preserveAspectRatio="none"`` to the root ``<svg>`` element.

    Returns True if we injected the attribute, False if it was already
    present. Raises if there's no <svg> root tag at all (would be a
    matplotlib regression).
    """
    data = path.read_bytes()
    m = _SVG_ROOT_RX.search(data)
    if not m:
        raise RuntimeError(
            f'no <svg> root tag in {path}; matplotlib SVG output changed?'
        )
    attrs = m.group(1)
    if b'preserveAspectRatio' in attrs:
        # Caller (or a future matplotlib release) already set it; honour
        # their choice. Worth knowing because it means our CSS-stretch
        # assumption may no longer hold --- log so the symptom is visible.
        log_or_print(
            f'[manual_ica] {path.name} already has preserveAspectRatio; '
            f'leaving it alone (CSS stretch in between_ic.html may letterbox)',
        )
        return False
    new_tag = b'<svg' + attrs + b' preserveAspectRatio="none">'
    path.write_bytes(data[:m.start()] + new_tag + data[m.end():])
    return True


def _render_ic_zoom(ic_idx, window_idx, src_data, sfreq, good_mask, save_dir,
                    zoom_window=20.0, ecg_event_times=None):
    """Render and save one zoom-window SVG for one IC.

    File: ``<save_dir>/zoomed/ic_<ic:03d>_w<window:02d>.svg``
    Window covers ``[window_idx * zoom_window, (window_idx+1) * zoom_window)``,
    clipped to the recording. Bad samples are NaN-masked so they leave gaps.
    """
    import matplotlib.transforms as mtransforms

    n_total   = src_data.shape[1]
    total_dur = n_total / sfreq
    ws = window_idx * zoom_window
    we = min(ws + zoom_window, total_dur)
    if ws >= total_dur:
        return  # past the end - skip
    i0, i1 = int(ws * sfreq), int(we * sfreq)

    z = src_data[ic_idx, i0:i1].astype(float, copy=True)
    z[~good_mask[i0:i1]] = np.nan
    t = np.arange(i0, i1) / sfreq

    # 12 x 1 figure -> stacked under the 12 x 5 main, total 12 x 6 = 2:1.
    fig = plt.figure(figsize=(12, 1))
    ax  = fig.add_axes([0.04, 0.34, 0.92, 0.62])
    ax.plot(t, z, lw=0.7, color='k')
    ax.set_xlim(ws, we)
    step = _nice_tick_step(zoom_window)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    # ax.set_title(
        # f'Zoom {window_idx:02d}  ({ws:.0f}-{we:.0f} s)',
        # fontsize=10,
    # )
    ax.set_xlabel(
        f'Zoom No. {window_idx:02d}  ({ws:.0f}-{we:.0f} s)',
        fontsize=8,
    )
    ax.set_yticks([])
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis='x', labelsize=7)

    if ecg_event_times is not None:
        ax.scatter([], [], marker='^', color='red', s=22, label='R-peak (ECG)')
        if len(ecg_event_times) > 0:
            in_win = np.asarray(ecg_event_times)
            in_win = in_win[(in_win >= ws) & (in_win <= we)]
            if len(in_win) > 0:
                trans = mtransforms.blended_transform_factory(
                    ax.transData, ax.transAxes,
                )
                ax.scatter(
                    in_win, np.full(len(in_win), -0.06),
                    marker='^', color='red', s=22,
                    transform=trans, clip_on=False, zorder=5,
                )
        ax.legend(loc='upper right', fontsize=7, frameon=True, framealpha=0.85,
                  handletextpad=0.4, borderpad=0.3)

    out_dir = save_dir / 'zoomed'
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_dir / f'ic_{ic_idx:03d}_w{window_idx:02d}.svg'))
    plt.close(fig)


def _compute_slice_ratios(src_data, sfreq, slice_interval, tr_interval,
                          good_mask=None, fmin=1.0,
                          noise_window=1.0, base_window=5.0):
    """Per-IC max residual gradient artifact ratio (noise / base) at slice
    harmonics - same metric as ``slice_ica``, applied to each IC.

    If ``good_mask`` is given, only those samples are used (bad-annotation
    samples excluded - same convention as the rest of ``manual_ica``).
    """
    eps = 1e-10
    slice_freq = 1.0 / slice_interval
    tr_freq    = 1.0 / tr_interval
    # cover at least 3 slice harmonics, capped at Nyquist - guard band.
    fmax = min(sfreq / 2.0 - max(2.0, base_window * tr_freq), 3.5 * slice_freq)
    if fmax <= slice_freq:
        return np.zeros(src_data.shape[0])
    data_for_psd = src_data if good_mask is None else src_data[:, good_mask]
    psds, freqs = mne.time_frequency.psd_array_welch(
        data_for_psd, sfreq=sfreq, fmin=fmin, fmax=fmax,
        n_fft=int(round(sfreq * 20)), verbose=False,
    )
    harmonics = np.arange(slice_freq, freqs.max(), slice_freq)
    ratios = np.zeros(src_data.shape[0])
    for ic in range(src_data.shape[0]):
        psd_row = psds[ic]
        for harmonic in harmonics:
            noise = mean_psd_in_band(psd_row, freqs, harmonic, noise_window * tr_freq / 2)
            base  = mean_psd_in_band(psd_row, freqs, harmonic, base_window  * tr_freq / 2)
            base  = (base * base_window - noise * noise_window) / (base_window - noise_window)
            r = noise / (base + eps)
            if r > ratios[ic]:
                ratios[ic] = r
    return ratios


def _build_scores_list(n_components, ecg_scores, ecg_idx_auto, ecg_threshold,
                       eog_scores_list, eog_idx_auto, eog_threshold,
                       slice_ratios=None, ga_threshold=4.0):
    """Build per-IC scores dicts for embedding in the review HTML.

    Each dict has at most:
      ecg, ecg_thr, ecg_flag      - scalar ECG CTPS
      eog: [{ch, val, thr, flag}] - one entry per EOG channel

    Flags compare ``|value| > threshold`` directly (do NOT rely on MNE's
    ``find_bads_*`` index lists, which use their own internal thresholds -
    e.g. ctps default 0.25 != user's 0.1).
    """
    out = []
    for i in range(n_components):
        entry = {}
        if ecg_scores is not None:
            v = float(ecg_scores[i])
            entry['ecg'] = round(v, 4)
            entry['ecg_thr'] = ecg_threshold
            entry['ecg_flag'] = abs(v) > ecg_threshold
        eog_items = []
        for ch_name, ch_scores in (eog_scores_list or []):
            v = float(ch_scores[i])
            eog_items.append({
                'ch': ch_name,
                'val': round(v, 4),
                'thr': eog_threshold,
                'flag': abs(v) > eog_threshold,
            })
        entry['eog'] = eog_items
        if slice_ratios is not None:
            r = float(slice_ratios[i])
            entry['ga'] = round(r, 3)
            entry['ga_thr'] = ga_threshold
            entry['ga_flag'] = r > ga_threshold
        out.append(entry)
    return out


def _write_review_html(n_components, subject, save_dir,
                       flagged_ics=None, scores_list=None,
                       n_zoom=0, total_dur=0.0, zoom_window=20.0,
                       supp_chs=None):
    """Render the two review pages (single_ic.html, between_ic.html) for one
    subject. Each page only fetches the SVGs it needs, so the prefetcher
    isn't dragged across both views. Pages cross-link via the ``V`` shortcut
    and preserve the current IC + zoom window via the URL hash.

    Returns
    -------
    Path
        Path to ``single_ic.html`` (the default landing page).
    """
    img_list   = json.dumps([f'ic_{i:03d}.svg' for i in range(n_components)])
    first_img  = f'ic_{0:03d}.svg' if n_components > 0 else ''
    first_zoom = f'zoomed/ic_{0:03d}_w{0:02d}.svg' if n_components > 0 and n_zoom > 0 else ''
    fset       = set(flagged_ics) if flagged_ics is not None else set()
    flag_list  = json.dumps([i in fset for i in range(n_components)])
    if scores_list is None:
        scores_list = [{'eog': []} for _ in range(n_components)]
    scores_json = json.dumps(scores_list)
    supp_json  = json.dumps([
        {'label': d, 'file': s} for d, s in (supp_chs or [])
    ])

    def _fill(tmpl):
        return (tmpl
                .replace('__SUBJECT__',      subject)
                .replace('__N_COMP_03D__',   f'{n_components:03d}')
                .replace('__N_COMP__',       str(n_components))
                .replace('__N_ZOOM__',       str(n_zoom))
                .replace('__TOTAL_DUR__',    f'{float(total_dur):.6f}')
                .replace('__ZOOM_WINDOW__',  f'{float(zoom_window):.6f}')
                .replace('__FIRST_IMG__',    first_img)
                .replace('__FIRST_ZOOM__',   first_zoom)
                .replace('__IMG_LIST__',     img_list)
                .replace('__FLAG_LIST__',    flag_list)
                .replace('__SCORES_LIST__',  scores_json)
                .replace('__SUPP_CH_LIST__', supp_json))

    single_path  = save_dir / 'single_ic.html'
    between_path = save_dir / 'between_ic.html'
    single_path.write_text(
        _fill(_SINGLE_IC_TEMPLATE.read_text(encoding='utf-8')),
        encoding='utf-8',
    )
    between_path.write_text(
        _fill(_BETWEEN_IC_TEMPLATE.read_text(encoding='utf-8')),
        encoding='utf-8',
    )
    return single_path


def _resolve_subject_and_outdir(dataset, userargs):
    """Pick (subject, ica_outdir) from userargs / dataset / raw.filenames.

    Resolution order:
      subject = userargs['subject']
                | dataset['subject']
                | Path(raw.filenames[0]).stem
      outdir  = userargs['outdir']  (treated as the IC root, contains
                                     <subject>/ subdir)
                | dataset['target_pth'] / 'ica'   (semp convention)
                | Path.cwd() / 'manual_ica_review'
    """
    subject = userargs.get('subject') or dataset.get('subject')
    if subject is None:
        try:
            subject = Path(dataset['raw'].filenames[0]).stem
        except Exception:
            subject = 'subject'

    if userargs.get('outdir') is not None:
        ica_root = Path(userargs['outdir'])
    elif dataset.get('target_pth') is not None:
        ica_root = Path(dataset['target_pth']) / 'ica'
    else:
        ica_root = Path.cwd() / 'manual_ica_review'

    return subject, ica_root / subject


def manual_ica(dataset, userargs):
    """Fit ICA on raw EEG data and save per-IC diagnostic SVGs for manual review.

    Per-IC SVG layout (3 rows):
      Row 1: topomap | segment image + ERP/ERF
      Row 2: dB spectrum | variance scatter + KDE histogram
      Row 3: linear spectrum (0-lin_freq_max Hz) | IC timecourse

    ECG/EOG scores are NOT drawn into the SVG. They are embedded in the
    review HTML and rendered in a scores bar (red if above threshold).

    userargs
    --------
    n_components, method, max_iter, seed, l_freq, picks, n_seconds   - fit/timecourse
    ecg_ch, eog_ch                                                   - channel selectors
    ecg_threshold (default 0.1)                                      - CTPS threshold
    eog_threshold (default 3.0)                                      - z-score threshold
    latex_mode (default False)                                       - also save PDF
    seg_len (default None -> 2.0 s ; matches bad_segments window length)
                                                                    - segment image
    spec_type ('linear'|'db', default 'linear')                      - spectrum scale
    spec_freq_max (default 45.0)                                     - spectrum upper Hz
    psd_resolution (default 0.05)                                    - Welch Hz/bin
    zoom_window (default 20.0)                                       - seconds in zoom subrow
    """
    default_args = {
        'n_components': 0.999,
        'method': 'fastica',
        'max_iter': 'auto',
        'seed': 42,
        'l_freq': 1.0,
        'picks': 'eeg',
        'ecg_ch': None,
        'eog_ch': None,
        'ecg_threshold': 0.1,
        'eog_threshold': 3.0,
        'ga_threshold': 4.0,
        'latex_mode': False,
        'seg_len': None,
        'spec_type': 'linear',
        'spec_freq_max': 45.0,
        'psd_resolution': 0.05,
        'zoom_window': 20.0,
        # Standalone-friendly: explicitly say where to write SVGs / HTML and
        # under which subject name. If omitted, falls back to semp-style keys
        # in ``dataset`` (target_pth / subject), then to cwd + raw filename.
        'subject': None,
        'outdir':  None,
    }
    userargs = proc_userargs(userargs, default_args)

    if userargs['latex_mode']:
        raise NotImplementedError(
            "[manual_ica] latex_mode is temporarily disabled while the zoom "
            "panel is split out of the main SVG. Re-enable later by also "
            "rendering the per-window zooms as PDFs."
        )

    # Resolve seg_len. Default 2.0 s - matches osl-ephys bad_segments window
    # length so a 2 s bad annotation drops at most one 2 s segment instead of
    # two adjacent half-overlapping ones (which a 2.28 s = 2xTR segmentation
    # would cause). TR-multiple alignment is available by passing seg_len
    # explicitly (e.g. seg_len=2.28).
    seg_len = userargs['seg_len']
    if seg_len is None:
        seg_len = 2.0
        log_or_print('[manual_ica] seg_len = 2.0 s (matches bad_segments window)')

    subject, ica_fdr = _resolve_subject_and_outdir(dataset, userargs)
    ensure_dir(ica_fdr)

    # Fit
    ica = ICA(
        n_components=userargs['n_components'],
        method=userargs['method'],
        max_iter=userargs['max_iter'],
        random_state=userargs['seed'],
    )
    raw_for_fit = dataset['raw'].copy().filter(l_freq=userargs['l_freq'], h_freq=None)
    ica.fit(raw_for_fit, picks=userargs['picks'])
    del raw_for_fit
    dataset['ica'] = ica
    log_or_print(f'[manual_ica] Fitted {ica.n_components_} components')

    # ECG CTPS
    ecg_scores = None
    ecg_idx_auto = []
    ecg_picks = mne.pick_types(dataset['raw'].info, ecg=True)
    ecg_ch = userargs['ecg_ch']
    if ecg_ch is None and len(ecg_picks) > 0:
        ecg_ch = dataset['raw'].ch_names[ecg_picks[0]]
    ecg_event_times = None  # 1-D times of detected R-peaks, for zoom-row marks
    if ecg_ch is not None:
        try:
            ecg_idx_auto, ecg_scores = ica.find_bads_ecg(dataset['raw'], ch_name=ecg_ch, method='ctps')
            log_or_print(f'[manual_ica] ECG CTPS auto-suggested ICs: {ecg_idx_auto}')
        except Exception as e:
            log_or_print(f'[manual_ica] ECG CTPS failed: {e}')
        try:
            from mne.preprocessing import find_ecg_events
            ecg_events, _, avg_pulse = find_ecg_events(
                dataset['raw'], ch_name=ecg_ch, verbose=False,
            )
            sample_rel = ecg_events[:, 0] - dataset['raw'].first_samp
            ecg_event_times = sample_rel / dataset['raw'].info['sfreq']
            # ECG event filtering happens after good_mask is built (below).
            log_or_print(
                f'[manual_ica] {len(ecg_event_times)} R-peaks detected '
                f'(avg {avg_pulse:.1f} bpm)'
            )
        except Exception as e:
            log_or_print(f'[manual_ica] ECG event detection failed: {e}')

    # EOG correlation
    eog_scores_list = None
    eog_idx_auto = []
    eog_picks = mne.pick_types(dataset['raw'].info, eog=True)
    eog_ch = userargs['eog_ch']
    if eog_ch is None and len(eog_picks) > 0:
        eog_ch = [dataset['raw'].ch_names[i] for i in eog_picks]
    if eog_ch is not None:
        try:
            eog_idx_auto, raw_eog_scores = ica.find_bads_eog(dataset['raw'], ch_name=eog_ch)
            if isinstance(raw_eog_scores, list):
                ch_names = eog_ch if isinstance(eog_ch, list) else [eog_ch]
                eog_scores_list = list(zip(ch_names, raw_eog_scores))
            else:
                ch_name = eog_ch if isinstance(eog_ch, str) else eog_ch[0]
                eog_scores_list = [(ch_name, raw_eog_scores)]
            log_or_print(f'[manual_ica] EOG corr auto-suggested ICs: {eog_idx_auto}')
        except Exception as e:
            log_or_print(f'[manual_ica] EOG correlation failed: {e}')

    # IC timecourses
    sources = ica.get_sources(dataset['raw'])
    src_data = sources.get_data()
    sfreq = dataset['raw'].info['sfreq']

    # Build good-sample mask + fixed-length good epochs ONCE (reused per IC)
    good_mask = _good_mask(dataset['raw'])
    n_bad = int((~good_mask).sum())
    if n_bad > 0:
        log_or_print(
            f'[manual_ica] {n_bad}/{len(good_mask)} samples '
            f'({n_bad/len(good_mask)*100:.2f}%) inside BAD annotations - excluded'
        )
    from mne.epochs import make_fixed_length_epochs
    epochs_src = make_fixed_length_epochs(
        sources, duration=seg_len, preload=True,
        reject_by_annotation=True, proj=False, verbose=False,
    )

    # Drop ECG R-peak events landing in bad samples
    if ecg_event_times is not None and len(ecg_event_times) > 0:
        idx = np.clip((ecg_event_times * sfreq).astype(int), 0, len(good_mask) - 1)
        keep = good_mask[idx]
        n_dropped = int((~keep).sum())
        if n_dropped > 0:
            log_or_print(
                f'[manual_ica] dropped {n_dropped} R-peaks inside BAD segments'
            )
        ecg_event_times = ecg_event_times[keep]

    ecg_threshold = userargs['ecg_threshold']
    eog_threshold = userargs['eog_threshold']
    ga_threshold  = userargs['ga_threshold']

    # Residual gradient artifact ratio (slice harmonics) - only if dataset
    # carries the timing info that slice_ica also needs.
    slice_ratios = None
    if 'slice_interval' in dataset and 'tr_interval' in dataset:
        try:
            slice_ratios = _compute_slice_ratios(
                src_data, sfreq,
                dataset['slice_interval'], dataset['tr_interval'],
                good_mask=good_mask,
            )
            log_or_print(f'[manual_ica] residual GA ratios computed (max={slice_ratios.max():.2f})')
        except Exception as e:
            log_or_print(f'[manual_ica] residual GA ratios failed: {e}')
            slice_ratios = None

    # Flag based on user thresholds, not MNE's defaults - keeps the SVG
    # suptitle color in sync with the HTML scores bar (red iff > threshold).
    flagged_ics = set()
    if ecg_scores is not None:
        flagged_ics |= {i for i in range(ica.n_components_)
                        if abs(float(ecg_scores[i])) > ecg_threshold}
    for _ch, _sc in (eog_scores_list or []):
        flagged_ics |= {i for i in range(ica.n_components_)
                        if abs(float(_sc[i])) > eog_threshold}
    if slice_ratios is not None:
        flagged_ics |= {i for i in range(ica.n_components_)
                        if float(slice_ratios[i]) > ga_threshold}

    zoom_window = userargs['zoom_window']
    n_zoom = max(1, math.ceil((src_data.shape[1] / sfreq) / zoom_window))

    # View 2: supp (ECG/EOG/EMG) channels - clean zooms shared across all ICs.
    supp_chs = _pick_supp_channels(dataset['raw'])
    n_supp = len(supp_chs)
    log_or_print(
        f'[manual_ica] {ica.n_components_} ICs x ({1} main + {n_zoom} zoom + '
        f'1 topo + {n_zoom} clean) SVGs + {n_supp} supp x {n_zoom} clean'
    )
    # Tally per-stage failures so a *systematic* rendering bug surfaces as
    # a single summary line at the end ("0/N main, 47/N zoom failed") rather
    # than 47 near-identical tracebacks scattered through the log.
    fail_counts = {'main': 0, 'topo': 0, 'zoom': 0, 'clean': 0, 'supp': 0}
    n_zoom_attempts = ica.n_components_ * n_zoom
    n_supp_attempts = n_supp * n_zoom

    if n_supp:
        supp_data = dataset['raw'].get_data(picks=[d for d, _ in supp_chs])
        for i_ch, (disp, safe) in enumerate(supp_chs):
            for w in range(n_zoom):
                try:
                    _render_zoom_clean(
                        supp_data[i_ch], sfreq,
                        ica_fdr / 'zoomed_clean' / f'supp_{safe}_w{w:02d}.svg',
                        w, zoom_window, good_mask=good_mask,
                    )
                except Exception as e:
                    fail_counts['supp'] += 1
                    log_or_print(f'[manual_ica] supp zoom {disp} w{w} failed: {e}')

    for ic_idx in range(ica.n_components_):
        try:
            _plot_ic_summary(
                ica, dataset['raw'], ic_idx, src_data, ica_fdr,
                epochs_src=epochs_src, good_mask=good_mask,
                is_flagged=ic_idx in flagged_ics,
                latex_mode=False,
                seg_len=seg_len,
                spec_type=userargs['spec_type'],
                spec_freq_max=userargs['spec_freq_max'],
                psd_resolution=userargs['psd_resolution'],
                zoom_window=zoom_window,
                ecg_event_times=ecg_event_times,
            )
        except Exception as e:
            fail_counts['main'] += 1
            log_or_print(f'[manual_ica] main plot failed for IC {ic_idx}: {e}')
        try:
            _render_ic_topo(ica, ic_idx, ica_fdr)
        except Exception as e:
            fail_counts['topo'] += 1
            log_or_print(f'[manual_ica] topo IC {ic_idx} failed: {e}')
        for w in range(n_zoom):
            try:
                _render_ic_zoom(
                    ic_idx, w, src_data, sfreq, good_mask, ica_fdr,
                    zoom_window=zoom_window,
                    ecg_event_times=ecg_event_times,
                )
            except Exception as e:
                fail_counts['zoom'] += 1
                log_or_print(f'[manual_ica] zoom IC {ic_idx} w{w} failed: {e}')
            try:
                _render_zoom_clean(
                    src_data[ic_idx], sfreq,
                    ica_fdr / 'zoomed_clean' / f'ic_{ic_idx:03d}_w{w:02d}.svg',
                    w, zoom_window, good_mask=good_mask,
                )
            except Exception as e:
                fail_counts['clean'] += 1
                log_or_print(f'[manual_ica] clean zoom IC {ic_idx} w{w} failed: {e}')

    log_or_print(f'[manual_ica] Plots saved to {ica_fdr}')
    summary = (
        f'[manual_ica] render summary: '
        f"main {fail_counts['main']}/{ica.n_components_}, "
        f"topo {fail_counts['topo']}/{ica.n_components_}, "
        f"zoom {fail_counts['zoom']}/{n_zoom_attempts}, "
        f"clean {fail_counts['clean']}/{n_zoom_attempts}, "
        f"supp {fail_counts['supp']}/{n_supp_attempts} failed"
    )
    if any(fail_counts.values()):
        log_or_print('WARNING: ' + summary)
    else:
        log_or_print(summary)

    scores_list = _build_scores_list(
        ica.n_components_, ecg_scores, ecg_idx_auto, ecg_threshold,
        eog_scores_list, eog_idx_auto, eog_threshold,
        slice_ratios=slice_ratios, ga_threshold=ga_threshold,
    )
    html_path = _write_review_html(
        ica.n_components_, subject, ica_fdr,
        flagged_ics=flagged_ics, scores_list=scores_list,
        n_zoom=n_zoom,
        total_dur=src_data.shape[1] / sfreq,
        zoom_window=zoom_window,
        supp_chs=supp_chs,
    )
    log_or_print(f'[manual_ica] Review page -> {html_path}')
    return dataset


