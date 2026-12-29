import os, sys, json, hashlib, math, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager, colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter
from matplotlib.transforms import Bbox
folder = Path(__file__).resolve().parents[1]
stage = folder.parent
home = stage / 'Data and Code'
derived = home / 'derived'
sys.path.insert(0, str(home / 'src'))
out = home / 'results'
qc = stage / 'diagnostics' / 'panels'
qc.mkdir(parents=True, exist_ok=True)
font = 'Times New Roman'
font_manager.findfont(font, fallback_to_default=False)
W = 180 / 25.4 * 72
navy = '#183A56'
blue = '#1665A6'
rust = '#B64822'
teal = '#00796F'
purple = '#734889'
gold = '#A46604'
grey = '#506779'
light = '#CBD8E2'
dark = '#172F42'
grid = '#DCE5EB'
soft = '#EEF3F6'
empty_fill = '#DEE7EE'
amber = '#E4AD4C'
wrong = '#AB3118'
cols = [blue, rust, teal, purple, gold, grey]
symbols = ['o', 's', '^', 'D', 'v', 'P']
solid = '-'
dashes = (0, (4, 2))
dots = (0, (1.1, 1.9))
cross = (0, (5, 2, 1.2, 2))
styles = [solid, dashes, cross, dots, solid, dashes]
mpl.rcParams.update({'font.family': font, 'font.size': 9.2, 'mathtext.fontset': 'custom',
    'mathtext.rm': font, 'mathtext.it': font + ':italic',
    'mathtext.bf': font + ':bold', 'mathtext.bfit': font + ':bold:italic',
    'mathtext.tt': font, 'mathtext.sf': font, 'mathtext.cal': font + ':italic',
    'mathtext.fallback': None, 'pdf.fonttype': 42, 'pdf.use14corefonts': False, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'Jacket', 'path.simplify': False, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round', 'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.unicode_minus': True, 'axes.labelsize': 9.5, 'axes.labelcolor': dark, 'axes.linewidth': 0.65, 'axes.edgecolor': grey, 'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.major.width': 0.55, 'ytick.major.width': 0.55, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6, 'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45, 'xtick.labelsize': 8.8, 'ytick.labelsize': 8.8, 'xtick.color': dark, 'ytick.color': dark, 'text.color': dark, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5, 'axes.labelpad': 2.2, 'axes.grid': False, 'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False, 'lines.linewidth': 1.28, 'legend.fontsize': 8.8, 'legend.handlelength': 1.95, 'legend.columnspacing': 1.05, 'legend.labelspacing': 0.17, 'legend.handletextpad': 0.45, 'legend.borderaxespad': 0, 'legend.borderpad': 0.08, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})

def rd(name, p=out):
    return pd.read_csv(p / (name + '.csv'), encoding='utf-8-sig', dtype={'event': str, 'station': str}, float_precision='round_trip')

def fmt(n, nd=2):
    return ('%.*f' % (nd, n)).rstrip('0').rstrip('.').replace('-', '−')

def L(a, x, y, idx=0, label=None, mark=False, **kw):
    props = dict(color=cols[idx], ls=styles[idx], label=label, zorder=3)
    if mark:
        props.update(marker=symbols[idx], ms=3.7, mfc='white', mew=0.88)
    props.update(kw)
    return a.plot(x, y, **props)[0]

def dot(a, x, y, idx=0, label=None, **kw):
    props = dict(color=cols[idx], marker=symbols[idx], linestyle='none', ms=4.0, mew=0.83, mfc='white', label=label, zorder=3)
    props.update(kw)
    return a.plot(x, y, **props)[0]

def ref(a, x=0, vertical=False, **kw):
    props = dict(color=grey, lw=0.75, ls=(0, (3, 2)), zorder=1.8)
    props.update(kw)
    return (a.axvline if vertical else a.axhline)(x, **props)

def key(c, marker='o', ls='none', label='', **kw):
    p = dict(marker=marker, color=c, ms=4, ls=ls, label=label, mfc='white', mew=0.9)
    p.update(kw)
    return Line2D([0], [0], **p)

def axes(a, x, y, xt=None, yt=None, xl=None, yl=None):
    a.set_xlabel(x)
    a.set_ylabel(y)
    if xt is not None:
        a.set_xticks(xt)
    if yt is not None:
        a.set_yticks(yt)
    if xl is not None:
        a.set_xlim(*xl)
    if yl is not None:
        a.set_ylim(*yl)

def band(a, x, l, h, c='#D4E8F3', **kw):
    a.fill_between(x, l, h, color=c, zorder=1, linewidth=0, **kw)

def shade(c, fx):
    col = colors.to_rgb(c)
    return [1 - fx * (1 - v) for v in col]

def smallticks(a, nt=4):
    a.yaxis.set_major_locator(MaxNLocator(nt, min_n_ticks=3))

def logaxis(a, v='x', ticks=None):
    if v == 'x':
        a.set_xscale('log')
        z = a.xaxis
    else:
        a.set_yscale('log')
        z = a.yaxis
    if ticks is not None:
        z.set_major_locator(FixedLocator(ticks))
        z.set_major_formatter(FuncFormatter(lambda x, p: fmt(x, 6)))
    z.set_minor_formatter(ticker.NullFormatter())

def keyline(a, label, c, ls=solid, m=None):
    return key(c, marker=m or 'None', ls=ls, label=label)

class Plate:

    def __init__(self, num, h=332, rows=2, n=2):
        self.code = 'Fig' + str(num)
        self.h = h
        self.rows = rows
        self.n = n
        self.f = plt.figure(figsize=(W / 72, h / 72), dpi=144)
        self.axs = []
        self.box = []
        self.parts = []
        self.tags = []
        self.legs = []
        self.files = []
        self.src = home / 'plot_data' / self.code
        self.src.mkdir(exist_ok=True, parents=True)

    def data(self, name, d):
        f = self.src / (name + '.csv')
        out = d if isinstance(d, pd.DataFrame) else pd.DataFrame(d)
        out.to_csv(f, index=False, encoding='utf-8-sig', lineterminator='\n', float_format='%.17g')
        self.files.append(dict(file=f.relative_to(home).as_posix(), rows=len(out), sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        return d

    def panel(self, r, c=0, span=1, left=38, bot=31, top=23, right=10, ygrid=True, tag=None):
        k = len(self.axs)
        h = self.h / self.rows
        w = W / self.n
        x0 = c * w
        y0 = self.h - (r + 1) * h
        bx = (x0, y0, span * w, h)
        a = self.f.add_axes([(x0 + left) / W, (y0 + bot) / self.h, (span * w - left - right) / W, (h - bot - top) / self.h])
        self.box.append(bx)
        a.set_axisbelow(True)
        if ygrid:
            a.grid(axis='y', lw=0.42, color=grid)
        a.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        self.axs.append(a)
        letter = chr(97 + k) if tag is None else tag
        z = self.f.text((x0 + 3) / W, (y0 + h - 8.3) / self.h, '(' + letter + ')', ha='left', va='center', fontsize=11.0, fontweight='bold', color=navy)
        self.tags.append(z)
        return a

    def legend(self, a, nc=2, handles=None, shift=0, lower=0, **kw):
        idx = self.axs.index(a)
        x, y, w, h = self.box[idx]
        opt = dict(ncol=nc, loc='center', bbox_to_anchor=((x + w * 0.5 + 9 + shift) / W, (y + h - 8.3 - lower) / self.h), bbox_transform=self.f.transFigure)
        if handles is not None:
            opt['handles'] = handles
        opt.update(kw)
        leg = a.legend(**opt)
        self.legs.append((idx, leg))
        return leg

    def done(self):
        f = self.f
        f.canvas.draw()
        render = f.canvas.get_renderer()
        scale = 72 / f.dpi

        def rect(o):
            r = o.get_window_extent(render)
            return [round(c * scale, 3) for c in [r.x0, r.y0, r.x1, r.y1]]
        report = []
        signals = []
        for i, a in enumerate(self.axs):
            x, y, w, h = self.box[i]
            tag = rect(self.tags[i])
            objs = [('tag', self.tags[i]), ('x', a.xaxis.label), ('y', a.yaxis.label)]
            objs += [('xtick', o) for o in a.get_xticklabels() if o.get_text()]
            objs += [('ytick', o) for o in a.get_yticklabels() if o.get_text()]
            objs += [('legend', o) for k, o in self.legs if k == i]
            objs += [('text', o) for o in a.texts if o.get_text()]
            labels = []
            for name, o in objs:
                if not o.get_visible() or (hasattr(o, 'get_text') and (not o.get_text())):
                    continue
                box = rect(o)
                b = Bbox.from_extents(*box)
                if name in ['xtick', 'ytick']:
                    axis = 'x' if name == 'xtick' else 'y'
                    limits = a.get_xlim() if axis == 'x' else a.get_ylim()
                    val = o.get_position()[0 if axis == 'x' else 1]
                    if val < min(limits) - 1e-08 or val > max(limits) + 1e-08:
                        continue
                label = o.get_text() if hasattr(o, 'get_text') else name
                labels.append(dict(kind=name, text=label, bounds=box))
                if box[0] < x - 0.45 or box[1] < y - 0.45 or box[2] > x + w + 0.45 or (box[3] > y + h + 0.45):
                    signals.append([i, 'outside', label, box])
                if name == 'legend' and b.y0 < rect(a)[3] - 0.1:
                    signals.append([i, 'header', box])
            for n, aa in enumerate(labels):
                for bb in labels[n + 1:]:
                    a1, b1, c1, d1 = aa['bounds']
                    a2, b2, c2, d2 = bb['bounds']
                    if min(c1, c2) - max(a1, a2) > 0.42 and min(d1, d2) - max(b1, b2) > 0.42:
                        signals.append([i, 'text contact', aa['text'], bb['text']])
            report.append(dict(panel=chr(97 + i), box=self.box[i], data=rect(a), labels=labels))
        (qc / (self.code + '.json')).write_text(json.dumps(dict(data=self.files, panel=report, flags=signals), indent=1, ensure_ascii=False), encoding='utf8')
        print(self.code, len(self.axs), 'panels.', len(signals), 'flags', signals[:3], flush=True)
        for extn in ['pdf', 'svg']:
            path = folder / extn.upper() / (self.code + '.' + extn)
            path.parent.mkdir(exist_ok=True)
            if extn == 'pdf':
                meta = {'CreationDate': None, 'ModDate': None, 'Creator': None, 'Producer': None}
            else:
                meta = {'Date': None, 'Creator': None}
            f.savefig(path, format=extn, metadata=meta)
        plt.close(f)
