def custom_alignment_overrides():
    """
    Non-default alignment parameters

    Everything NOT listed here falls back to roicat's own defaults
    (see roicat.util.get_default_parameters(pipeline='tracking')['alignment']).
    This dict is meant to be passed straight into
    roicat.helpers.prepare_params(params=..., defaults=...).

    Each entry below is annotated with roicat's current default value,
    so it's clear at a glance which choices are intentional deviations.
    """
    return {
        'alignment': {
            'initialization': {
                'all_to_all': True,     # roicat default: False
                                         # -> forces all-pairs matching (O(N^2), slower but more accurate)
                'radius_in': 5.0,      # roicat default: 4.0 (microns)
                                         # -> more lenient max-offset threshold for calling two images "aligned"
                'z_threshold': 4.0,     # roicat default: 4.0
                                         # -> less stringent aligned/misaligned cutoff
            },
            'fit_geometric': {
                'constraint':'euclidean',
                'template_method': 'image',
                'method': 'DISK_LightGlue',   # roicat default: 'RoMa'
                'kwargs_method': {
                    'DISK_LightGlue': {
                        'num_features': 3000,          # roicat default: 2048
                        'threshold_confidence': 0.2,   # roicat default: 0.2
                        'window_nms': 7,                # roicat default: 5
                    },
                },
            },
        },
    }