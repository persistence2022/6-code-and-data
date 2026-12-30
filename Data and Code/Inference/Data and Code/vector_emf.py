from pathlib import Path
import sys, struct, json, ctypes as c, os, collections, hashlib
from ctypes import wintypes as wt
import numpy as np
from PIL import Image
import pypdfium2 as pdf
import pypdfium2_raw as fn
root = Path(__file__).resolve().parents[1]
folder = root / 'Figures'
log = root / 'diagnostics' / 'emf'
log.mkdir(exist_ok=True, parents=True)
gd = c.WinDLL('gdi32', use_last_error=True)
us = c.WinDLL('user32', use_last_error=True)
ptr = c.c_void_p
dword = c.c_uint32
num = c.c_int

def proc(d, name, rs, *args):
    p = getattr(d, name)
    p.argtypes = args
    p.restype = rs
    return p
DC = proc(us, 'GetDC', ptr, ptr)
release = proc(us, 'ReleaseDC', num, ptr, ptr)
newmf = proc(gd, 'CreateEnhMetaFileW', ptr, ptr, c.c_wchar_p, ptr, c.c_wchar_p)
closemf = proc(gd, 'CloseEnhMetaFile', ptr, ptr)
getmf = proc(gd, 'GetEnhMetaFileW', ptr, c.c_wchar_p)
delmf = proc(gd, 'DeleteEnhMetaFile', num, ptr)
cap = proc(gd, 'GetDeviceCaps', num, ptr, num)
mod = proc(gd, 'SetMapMode', num, ptr, num)
viewport = proc(gd, 'SetViewportExtEx', num, ptr, num, num, ptr)
window = proc(gd, 'SetWindowExtEx', num, ptr, num, num, ptr)
save = proc(gd, 'SaveDC', num, ptr)
restore = proc(gd, 'RestoreDC', num, ptr, num)
play = proc(gd, 'PlayEnhMetaFile', num, ptr, ptr, ptr)
hmem = proc(gd, 'CreateCompatibleDC', ptr, ptr)
free = proc(gd, 'DeleteDC', num, ptr)
dib = proc(gd, 'CreateDIBSection', ptr, ptr, ptr, dword, ptr, ptr, dword)
sel = proc(gd, 'SelectObject', ptr, ptr, ptr)
delete = proc(gd, 'DeleteObject', num, ptr)
flush = proc(gd, 'GdiFlush', num)

def vector(page, target):
    w, h = page.get_size()
    mm = [round(i * 2540 / 72) for i in (w, h)]
    rect = wt.RECT(0, 0, *mm)
    context = proc(gd, 'CreateICW', ptr, c.c_wchar_p, c.c_wchar_p, c.c_wchar_p, ptr)
    ref = context('WINSPOOL', 'Microsoft Print to PDF', None, None)
    printing = bool(ref)
    if not ref:
        ref = DC(None)
    dim = [round(mm[k] * cap(ref, 8 + 2 * k) / (100 * cap(ref, 4 + 2 * k))) for k in (0, 1)]
    logical = [round(i * 16) for i in (w, h)]
    hd = newmf(ref, str(target), c.byref(rect), None)
    assert hd
    try:
        assert mod(hd, 8) and window(hd, *logical, None) and viewport(hd, *dim, None)
        fn.FPDF_SetPrintMode(fn.FPDF_PRINTMODE_EMF)
        fn.FPDF_RenderPage(hd, page.raw, 0, 0, *logical, 0, fn.FPDF_PRINTING)
    finally:
        handle = closemf(hd)
        assert handle
        delmf(handle)
        if printing:
            free(ref)
        else:
            release(None, ref)

def remove_duplicate_outline(path):
    raw = bytearray(path.read_bytes())
    pos = 0
    seq = []
    fixed = 0
    while pos < len(raw):
        tag, size = struct.unpack_from('<II', raw, pos)
        assert size >= 8 and pos + size <= len(raw)
        seq.append((tag, pos))
        pos += size

    def val(pos):
        return struct.unpack_from('<I', raw, pos)[0]
    known = {}
    for i, (tag, pos) in enumerate(seq):
        if tag == 39:
            known[val(pos + 8)] = val(pos + 16)
        if tag == 40:
            known.pop(val(pos + 8), None)
        if tag != 95 or i + 5 >= len(seq):
            continue
        sty, width, brush, color, hatch, length = struct.unpack_from('<6I', raw, pos + 28)
        if sty != 70144 or width not in (33, 67, 133) or length:
            continue
        obj = seq[i + 1][1]
        if seq[i + 1][0] != 37 or val(pos + 8) != val(obj + 8):
            continue
        j = i + 2
        if seq[j][0] == 39:
            if val(seq[j][1] + 16) != color or val(seq[j][1] + 8) != val(seq[j + 1][1] + 8):
                continue
            j += 1
        elif seq[j][0] != 37 or known.get(val(seq[j][1] + 8)) != color:
            continue
        if [z[0] for z in seq[j:j + 2]] != [37, 19]:
            continue
        kind = seq[j + 2][0]
        if kind == 59:
            end = next((typ for typ, _ in seq[j + 3:] if typ in (62, 63, 64, 37, 40)), 0)
            if end != 63:
                continue
        elif kind != 91:
            continue
        struct.pack_into('<I', raw, obj + 8, 2147483656)
        fixed += 1
    if fixed:
        path.write_bytes(bytes(raw))
    return fixed

def proof(path, w, h):
    mf = getmf(str(path))
    assert mf
    screen = DC(None)
    hd = hmem(screen)
    inf = struct.pack('<IiiHHIIiiII', 40, w, -h, 1, 32, 0, w * h * 4, 0, 0, 0, 0)
    bits = ptr(None)
    bm = dib(screen, inf, 0, c.byref(bits), None, 0)
    assert bm and bits
    orig = sel(hd, bm)
    try:
        c.memset(bits, 255, w * h * 4)
        assert play(hd, mf, c.byref(wt.RECT(0, 0, w, h)))
        flush()
        return Image.frombytes('RGB', (w, h), c.string_at(bits, w * h * 4), 'raw', 'BGRX')
    finally:
        sel(hd, orig)
        delete(bm)
        free(hd)
        release(None, screen)
        delmf(mf)

def records(file):
    raw = file.read_bytes()
    i = 0
    cnt = collections.Counter()
    bits = []
    while i < len(raw):
        tag, sz = struct.unpack_from('<II', raw, i)
        cnt[tag] += 1
        assert sz >= 8 and i + sz <= len(raw)
        if tag in [76, 77, 78, 79, 80, 81, 114, 116]:
            n = struct.unpack_from('<I', raw, i + 96)[0] if tag == 76 and sz >= 100 else sz
            bits.append([tag, sz, n])
        i += sz
    assert i == len(raw)
    return dict(bounds=struct.unpack_from('<4i', raw, 8), frame=struct.unpack_from('<4i', raw, 24), device=struct.unpack_from('<4i', raw, 72), records=dict(cnt), binary_ops=bits, bitmaps=sum((v[2] > 0 for v in bits)), length=i, sha256=hashlib.sha256(raw).hexdigest())

def solid_region(path):
    colors = {'Fig3': bytes.fromhex('d6e8f500'), 'Fig12': bytes.fromhex('e7eef300')}
    if path.stem not in colors:
        return 0
    raw = path.read_bytes()
    pos = 0
    stream = []
    while pos < len(raw):
        kind, length = struct.unpack_from('<II', raw, pos)
        if length < 8 or pos + length > len(raw):
            raise ValueError('Invalid drawing record')
        stream.append([kind, raw[pos:pos+length]])
        pos += length
    sequence = [kind for kind, record in stream]
    center = [i for i, kind in enumerate(sequence) if kind == 94]
    if not center:
        return 0
    expected = [33,98,17,75,39,37,76,20,24,36,94,37,19,37,86,37,19,37,36,24,20,76,37,34]
    for i in reversed(center):
        if sequence[i-10:i+14] != expected:
            raise ValueError('Unrecognized vector fill sequence')
        color = stream[i-6][1][16:20]
        if color != colors[path.stem] or struct.unpack_from('<ii', stream[i][1], 40) != (8, 8):
            raise ValueError('Unrecognized fill material')
        for k in (i-4, i+11):
            mode = struct.unpack_from('<I', stream[k][1], 40)[0]
            n = struct.unpack_from('<I', stream[k][1], 96)[0]
            if mode != 0x5a0049 or n:
                raise ValueError('Unexpected bitmap source')
        if sequence[i+14:i+18] != [19,39,37,59] or stream[i+15][1][16:20] != color:
            raise ValueError('Expected solid fill path')
        handles = [stream[j][1][8:12] for j in [i-6,i]]
        cleanup = []
        for handle in handles:
            j = next((k for k in range(i+14,len(stream)) if stream[k][0] in (37,38,39,40,82,93,94,95) and stream[k][1][8:12] == handle),None)
            if j is None:
                continue
            if stream[j][0] != 40:
                raise ValueError('Unexpected brush reuse')
            cleanup.append(j)
        for k in sorted(cleanup,reverse=True):
            del stream[k]
        del stream[i-10:i+14]
    result = bytearray(b''.join(item for _,item in stream))
    struct.pack_into('<II',result,48,len(result),len(stream))
    path.write_bytes(result)
    return len(center)

def execute(code):
    path = folder / 'PDF' / (code + '.pdf')
    emf = folder / 'EMF' / (code + '.emf')
    doc = pdf.PdfDocument(path)
    page = doc[0]
    adjust = 0
    if '--proof-only' not in sys.argv:
        vector(page, emf)
        if '--retain-outlines' not in sys.argv:
            adjust = remove_duplicate_outline(emf)
        solid_region(emf)
    info = records(emf)
    info['extra_outlines'] = adjust
    ref = page.render(scale=6).to_pil().convert('RGB')
    verify = proof(emf, *ref.size)
    for tag, pic in [('pdf', ref), ('gdi', verify)]:
        size = (1110, round(1110 * ref.height / ref.width))
        pic.resize(size, Image.Resampling.LANCZOS).save(log / (code + '_' + tag + '.png'))
    A = np.asarray(ref.resize((420, 260), Image.Resampling.LANCZOS), float)
    B = np.asarray(verify.resize((420, 260), Image.Resampling.LANCZOS), float)
    info.update(pdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), mae=float(abs(A - B).mean()), rho=float(np.corrcoef(A.ravel(), B.ravel())[0, 1]), ink_ratio=float((255 - B).sum() / (255 - A).sum()), pdfium=str(pdf.PDFIUM_INFO))
    (log / (code + '.json')).write_text(json.dumps(info, indent=2), encoding='utf8')
    print(code, info['bitmaps'], 'bitmap payloads', info['length'], 'bytes', round(info['rho'], 4), 'correlation', round(info['ink_ratio'], 3), 'ink ratio', info['bounds'])
    page.close()
    doc.close()
    if info['bitmaps']:
        raise RuntimeError('Inspect bitmap operations in ' + code)
if __name__ == '__main__':
    jobs = [f'Fig{x}' for x in sys.argv[1:] if not x.startswith('--')] or sorted((p.stem for p in (folder / 'PDF').glob('Fig*.pdf')))
    for code in jobs:
        execute(code)
