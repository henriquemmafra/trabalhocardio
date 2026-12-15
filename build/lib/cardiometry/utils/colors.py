import colorsys
import matplotlib.colors as mc
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.typing import ColorType

anno_colors = {
    'lv_endo': 'crimson',
    'rv_endo': 'yellow',#'turquoise',
    'lv_epi': 'limegreen',
    'rv_epi': 'lightblue',
    'lv_pamu': 'fuchsia',#'gold',
    'rv_pamu': 'royalblue',
    'lv_lax_endo': 'crimson',
    'rv_lax_endo': 'yellow',
    'lv_lax_epi': 'limegreen',
    'rv_lax_epi': 'lightblue',
    'la': 'orange',
    'ra': 'royalblue',
    'lv_extent': 'blue',
    'rv_extent': 'orange',
    'la_extent': 'magenta',
    'ra_extent': 'yellow',
    'lge': 'orange',
    'lge_ref': 'fuchsia',
    'myo_ref': 'plum',
    'bloodpool': 'yellow',
    'mat': 'fuchsia',
    'eat': 'turquoise',
    'pat': 'yellow',
}

t1_colors = {
    0:    [0,   0,   0  ],
    650:  [0,   0,   33 ],
    950:  [96,  0,   226],
    1000: [161, 0,   190],
    1340: [229, 56,  7  ],
    1500: [255, 135, 0  ],
    1600: [255, 200, 0  ],
    1800: [253, 251, 48 ],
    2000: [255, 255, 237],
}

t2_colors = {
    0:   [0,   0,   0  ],
    18:  [78,  0,   197],
    29:  [87,  0,   252],
    35:  [161, 0,   194],
    44:  [181, 0,   128],
    60:  [233, 62,  1  ],
    71:  [242, 107, 11 ],
    87:  [255, 173, 0  ],
    93:  [252, 202, 47 ],
    110: [254, 255, 114],
    120: [255, 255, 255],
}

ibm_colors = [
    [255, 176, 0  ],
    [254, 97,  0  ],
    [220, 38,  127],
    [120, 94,  240],
    [100, 143, 255],
]

t1_cmap = LinearSegmentedColormap.from_list(
    'T1 LUT', [(k / 2000, tuple(c / 255 for c in v)) for k, v in t1_colors.items()]
)

t2_cmap = LinearSegmentedColormap.from_list(
    'T2 LUT', [(k / 120, tuple(c / 255 for c in v)) for k, v in t2_colors.items()]
)

ibm_colorblind = ListedColormap(
    [tuple(c / 255 for c in v) for v in ibm_colors], 'IBM Colorblind', 5
)

def lighten_color(color: ColorType, amount: float = 0.5) -> tuple[float, float, float]:
    try:
        c = mc.cnames[color]
    except Exception:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])
