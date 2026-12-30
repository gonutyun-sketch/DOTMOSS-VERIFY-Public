"""Opt-in 0.3.2 candidate rule. Reads existing C5/C6 measurements, changes none of them.

Thresholds are 1.5 times the largest value on normal development data (exp32/calibrate.py).
C7 is reported but never decides: it repeats one visibility convention exactly and fires on
correct data that uses another one. The default 0.3.1 decisions stay as they were.
"""
RULE=dict(edge=0.3171,depth_relative=0.005648,depth_p90=0.01223)

def edge(m):
    """Differing silhouette pixels relative to the 2 px boundary band."""
    return m['xor_px']/m['excluded_union_px'] if m.get('excluded_union_px') else None

def assess(audit,rule=RULE):
    out=[]
    for key in sorted({(r['im_id'],r['gt_index']) for r in audit.rows if r['check_id'] in ('C5','C6') and r['gt_index'] is not None}):
        rows=[r for r in audit.rows if (r['im_id'],r['gt_index'])==key]
        m={r['check_id']:r['measured'] for r in rows if r['check_id'] in ('C5','C6') and r['field']!='saturation'}
        c5,c6=m.get('C5',{}),m.get('C6',{});reasons=[]
        if any(r['check_id'] in ('C5','C6') and r['severity']=='error' for r in rows):reasons.append('frozen_rule')
        e=edge(c5)
        if e is not None and e>rule['edge']:reasons.append('silhouette_edge')
        measured=c6.get('state')=='measured'
        if measured and c6['median_abs_relative']>rule['depth_relative']:reasons.append('depth_median')
        if measured and c6['p90']>rule['depth_p90']:reasons.append('depth_p90')
        missing=[c for c,ok in (('C5',e is not None),('C6',measured)) if not ok]
        out.append(dict(im_id=key[0],gt_index=key[1],decision='REJECT' if reasons else 'HOLD' if missing else 'PASS',reasons=reasons,missing=missing,
            edge=e,depth_relative=c6.get('median_abs_relative'),depth_p90=c6.get('p90')))
    return out
