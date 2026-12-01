"""Common display-only amplitude clip for report and HD-export shot gathers.

Selected by viewing clean/noisy validation D17_25 and D17r_25 at limits
0.02, 0.01, 0.005, 0.002, 0.001 and 0.0005. This is a linear color
scale in source-data units, with no trace gain or changes to sample values.
"""

GATHER_CLIP = 0.001


def validate_figure_display(fig):
    """Enforce the project rule: shared clip, no saturation percentages in figures."""
    from matplotlib.text import Text

    for item in fig.findobj(Text):
        label = item.get_text().lower()
        if any(word in label for word in ("saturated samples", "clipped", "饱和比例", "截断比例")):
            raise ValueError("Saturation statistics belong in metadata, not figure labels.")
    for ax in fig.axes:
        for im in ax.images:
            if im.get_clim() != (-GATHER_CLIP, GATHER_CLIP):
                raise ValueError("Gather figures must use the project-wide clip.")


def clipping_metadata(arrays):
    import numpy as np

    counts = {key: int(np.count_nonzero(np.abs(a) > GATHER_CLIP))
              for key, a in arrays.items()}
    return {
        "color_scale_mode": "fixed_absolute_shared_across_gathers_and_methods",
        "display_amplitude_limit": GATHER_CLIP,
        "clipped_sample_counts": counts,
        "clipped_percentages": {key: 100 * counts[key] / a.size
                                for key, a in arrays.items()},
        "clipped_samples": sum(counts.values()),
    }
