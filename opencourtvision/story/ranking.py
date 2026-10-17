"""Story/shot finder: excitement score per point, momentum curve, story beats, difficult shots.
Audio-feature based (rallies + loudness); an editing aid only, not stats/coaching. Work in progress."""
import numpy as np


def _z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 1e-9 else v * 0

def build(segs, lb, start, changeover_after_idx=(), score=None):
    """segs: list of dict(A,B,rallies=[{t0,t1,hits,times,amax}],hits,fault_like,serve_only)
    lb: broadband loudness dB per 10 ms. changeover_after_idx: segment indices followed by a changeover.
    score: optional per-point list of dicts (break_point, set_point, match_point, deuce, winner) to weight."""
    P = []
    for i, s in enumerate(segs):
        times = [t for r in s['rallies'] for t in r['times']]; d = np.diff(times) if len(times) > 1 else np.array([])
        l = s['rallies'][-1]['t1']; f = s['rallies'][0]['t0']
        post = lb[int((l + .3) * 100):int((l + 4) * 100)]; pre = lb[max(0, int(f * 100) - 300):int(f * 100)]
        base = float(np.median(pre)) if len(pre) else float(np.median(lb))
        react_peak = float(np.percentile(post, 95) - base) if len(post) else 0
        react_dur = float((post > base + 8).sum() / 100) if len(post) else 0
        fast = int((d < 0.8).sum()); tempo_change = float(np.abs(np.diff(d)).max()) if len(d) > 2 else 0
        amax = max(r['amax'] for r in s['rallies'])
        best = max(s['rallies'], key=lambda r: r['hits']); bd = np.diff(best['times']) if best['hits'] > 1 else np.array([9.0])
        clean = (best['t1'] - best['t0']) <= 30 and float(np.median(bd)) <= 2.0 and len(s['rallies']) == 1 and (s['B'] - s['A']) <= 40
        P.append(dict(idx=i, A=s['A'], B=s['B'], first_hit=f, last_hit=l, hits=s['hits'], rally_hits=best['hits'], clean=clean, fast=fast, tempo=tempo_change,
                      amax=amax, react=react_peak, react_dur=react_dur, fault_like=bool(s.get('fault_like')), serve_only=bool(s.get('serve_only'))))
    n = len(P)
    if n == 0: return {}
    z = {k: _z([p[k] for p in P]) for k in ('hits', 'fast', 'tempo', 'amax', 'react', 'react_dur')}
    for j, p in enumerate(P):
        e = 1.2 * z['hits'][j] + 0.6 * z['fast'][j] + 0.3 * z['tempo'][j] + 0.4 * z['amax'][j] + 0.9 * z['react'][j] + 0.5 * z['react_dur'][j]
        ctx = []
        if j == n - 1: e += 1.5; ctx.append('final point')
        if j == 0: e += 0.5; ctx.append('opening point')
        if j - 1 in changeover_after_idx: e += 0.3; ctx.append('first point after changeover')
        if score and j < len(score):
            sc = score[j]
            for k, w in (('match_point', 1.5), ('set_point', 1.0), ('break_point', 0.8), ('deuce', 0.4)):
                if sc.get(k): e += w; ctx.append(k.replace('_', ' '))
        if p['fault_like'] or p['serve_only']: e -= 1.0
        p['excitement'] = round(float(e), 2); p['context'] = ctx
    ex = np.array([p['excitement'] for p in P]); w = max(3, n // 15)
    mom = np.convolve(ex, np.ones(w) / w, mode='same')
    # difficult shots (audio signatures): reflex volley (<0.6 s after previous hit), get after apparent winner
    # (loud hit followed by another hit and the rally continues), lob/overhead (gap >= 2.2 s mid-rally then loud hit)
    D = []
    for p, s in zip(P, segs):
        for r in s['rallies']:
            t = r['times']
            for k in range(1, len(t)):
                gap = t[k] - t[k-1]; sc, why = 0, []
                if 0.36 <= gap < 0.6 and 1 < k < len(t) - 1: sc += 1 + (0.6 - gap) * 3; why.append(f'reflex volley ({gap:.2f}s)')
                if k >= 2 and k < len(t) - 1 and gap >= 2.2: sc += 1.2; why.append('lob/overhead pattern')
                if k == len(t) - 1 and len(t) >= 6 and gap < 0.9: sc += 0.6; why.append('fast finish')
                if sc: D.append(dict(point=p['idx'] + 1, t=round(t[k], 2), score=round(sc, 2), why=why))
    # get after apparent winner: loudest hit of rally (top amplitude unknown per hit -> approximate with long gap + continuation)
    D.sort(key=lambda d: -d['score'])
    def cap(p, kind=''):
        if 'final point' in p['context']: return 'Match point'
        if kind == 'loudest reaction' and p['react'] >= 15: return 'Big reaction'
        if p['clean'] and p['rally_hits'] >= 12: return f"{p['rally_hits']}-shot rally"   # only claim a count for a clean single rally
        if p['hits'] >= 15: return 'Long rally'
        if p['fast'] >= 6: return 'Battle at the net'
        if p['react'] >= 15: return 'Big reaction'
        return ''
    rank = sorted(P, key=lambda p: -p['excitement'])
    beats = []
    def add(kind, p, why):
        if p is None: return
        beats.append(dict(beat=kind, point=p['idx'] + 1, start=p['A'], end=p['B'], first_hit=p['first_hit'], last_hit=p['last_hit'],
                          excitement=p['excitement'], caption=cap(p, kind), why=why))
    real = [p for p in P if not (p['fault_like'] or p['serve_only']) and (p['B'] - p['A']) <= 40]
    add('opener', real[0] if real else None, 'first point of the match')
    med = float(np.median([p['excitement'] for p in real])) if real else 0
    rise = [(mom[p['idx']] - mom[max(0, p['idx'] - w)], p) for p in real if p['excitement'] > med and 0 < p['idx'] < n - 1]
    add('turning point', max(rise, key=lambda x: x[0])[1] if rise else None, 'biggest rise in rolling excitement (momentum run)')
    add('longest rally', max(real, key=lambda p: p['hits']), 'most hits')
    add('loudest reaction', max(real, key=lambda p: p['react']), "post-point reaction")
    add('peak', next((p for p in rank if p in real), None), 'highest excitement score')
    add('close', P[-1], 'final point')
    hook = max(beats, key=lambda b: b['excitement'])
    return dict(match_start=start, n_points=n, hook=hook, beats=beats,
                top_points=[dict(point=p['idx'] + 1, start=p['A'], excitement=p['excitement'], hits=p['hits'], rally_hits=p['rally_hits'], clean=p['clean'], react=round(p['react'], 1),
                                 fast=p['fast'], context=p['context'], caption=cap(p)) for p in rank[:15]],
                difficult_shots=D[:15], momentum=[round(float(m), 2) for m in mom],
                note='audio-only signals; distance-covered/positional difficulty not computed; captions only where the signal is clear')
