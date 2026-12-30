#!/usr/bin/env python3
"""Independent replay of PL moves on a closed ordinary simplicial 4-complex.

The input must already be authenticated as a combinatorial 4-manifold. This
checker verifies that each supported operation preserves its PL type; it does
not recognize the input as S4. It never turns generalized simplex occurrences
into an abstract complex by silently deduplicating their vertex sets.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_facets_sha256(facets):
    rows = np.asarray(sorted(facets), dtype='<i8').reshape(-1, 5)
    return hashlib.sha256(rows.tobytes(order='C')).hexdigest()


canonical_hash = canonical_facets_sha256


def canonical_list(rows, name):
    require(isinstance(rows, list), name+' must be a list')
    result = []
    for row in rows:
        require(isinstance(row, list) and len(row) == 5, name+': wrong facet size')
        require(all(type(v) is int and 0 <= v < 2**63 for v in row), name+': invalid vertex')
        require(len(set(row)) == 5, name+': repeated vertex in facet')
        result.append(tuple(sorted(row)))
    require(len(set(result)) == len(result), name+': duplicate facet')
    return set(result)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0]*n

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def read_strict_source(path):
    with np.load(path, allow_pickle=False) as data:
        require(all(k in data.files for k in ('simplices', 'adjacent', 'permutations')),
                'Input needs simplices, adjacent, and permutations')
        top, adj, perm = data['simplices'], data['adjacent'], data['permutations']
    require(top.ndim == 2 and top.shape[1] == 5 and top.dtype.kind in 'iu', 'Bad simplex array')
    n = len(top)
    require(n > 0 and adj.shape == (n,5) and perm.shape == (n,5,5), 'Bad array shapes')
    require(adj.dtype.kind in 'iu' and perm.dtype.kind in 'iu', 'Nonintegral gluing arrays')
    require(np.all(top >= 0) and np.all(top < 2**63), 'Vertex label out of range')
    require(np.all((adj >= 0) & (adj < n)), 'Input must be closed; bad neighbor index')
    require(np.all((perm >= 0) & (perm < 5)), 'Permutation entry out of range')
    tuples = [tuple(map(int,row)) for row in top]
    facets = {tuple(sorted(row)) for row in tuples}
    require(len(facets) == n and all(len(set(row)) == 5 for row in tuples),
            'Input is not ordinary simplicial: repeated vertex sets or degenerate facets')
    tet_inc = defaultdict(list)
    for s, row in enumerate(tuples):
        for f in range(5):
            tet_inc[tuple(sorted(row[:f]+row[f+1:]))].append((s,f))
    require(all(len(a) == 2 for a in tet_inc.values()), 'A tetrahedron does not have exactly two cofaces')
    for occurrences in tet_inc.values():
        (s,f),(t,g) = occurrences
        for s,f,t,g in [(s,f,t,g),(t,g,s,f)]:
            p = tuple(map(int,perm[s,f]))
            require(sorted(p) == list(range(5)), 'Not a facet permutation')
            require(int(adj[s,f]) == t and p[f] == g, 'Facet pairing disagrees with vertex labels')
            require(all(tuples[s][i] == tuples[t][p[i]] for i in range(5) if i != f),
                    'Facet vertex map disagrees with labels')
            require(all(int(perm[t,g,p[i]]) == i for i in range(5)), 'Noninverse facet map')
    # Ordinary labels may not merge disconnected occurrence classes. Check every
    # proper face dimension; this independently gates the generalized-to-simplex step.
    face_counts = []
    for size in (1,2,3,4):
        local = list(itertools.combinations(range(5), size))
        index = {a:i for i,a in enumerate(local)}
        m = len(local)
        uf = UnionFind(n*m)
        for s in range(n):
            for f in range(5):
                t = int(adj[s,f]); p = perm[s,f]
                if s >= t:
                    continue
                for j, face in enumerate(local):
                    if f not in face:
                        target = tuple(sorted(int(p[v]) for v in face))
                        uf.join(s*m+j,t*m+index[target])
        by_labels = {}
        by_root = {}
        for s, row in enumerate(tuples):
            for j, face in enumerate(local):
                label = tuple(sorted(row[v] for v in face))
                r = uf.find(s*m+j)
                require(label not in by_labels or by_labels[label] == r,
                        f'Labels merge distinct quotient {size-1}-faces')
                require(r not in by_root or by_root[r] == label,
                        f'Quotient {size-1}-face has inconsistent labels')
                by_labels[label] = r; by_root[r] = label
        face_counts.append(len(by_labels))
    visited = {0}; queue = [0]
    for s in queue:
        for t in adj[s]:
            t = int(t)
            if t not in visited:
                visited.add(t); queue.append(t)
    require(len(visited) == n, 'Disconnected input')
    face_counts.append(n)
    return facets, {'f_vector':face_counts,'chi':sum((-1)**i*x for i,x in enumerate(face_counts)),
                    'ordinary_simplicial_and_pairing_agreement':True,'connected':True}


def load_strict_closed_npz(path):
    return read_strict_source(path)[0]


def all_faces(tops):
    out = {()}
    for face in tops:
        for size in range(1,len(face)+1):
            out.update(itertools.combinations(face,size))
    return out


class State:
    def __init__(self, facets):
        self.facets = set(facets)
        self.inc = defaultdict(set)
        for f in self.facets:
            for v in f:
                self.inc[v].add(f)

    def star(self, face):
        face = tuple(face)
        if not face:
            return set(self.facets)
        if any(v not in self.inc for v in face):
            return set()
        buckets = sorted((self.inc[v] for v in face), key=len)
        result = buckets[0].copy()
        for b in buckets[1:]:
            result.intersection_update(b)
        return result

    def replace(self, old, new):
        require(old <= self.facets, 'Removed facet absent')
        require(not (new & (self.facets-old)), 'Inserted facet duplicates an unchanged facet')
        for f in old:
            self.facets.remove(f)
            for v in f:
                self.inc[v].remove(f)
                if not self.inc[v]:
                    del self.inc[v]
        for f in new:
            require(f not in self.facets, 'Duplicate insertion')
            self.facets.add(f)
            for v in f:
                self.inc[v].add(f)

    def bistellar(self, old, new):
        require(old and new and 1 <= len(old) <= 5 and len(old)+len(new) == 6,
                'Wrong bistellar facet counts')
        a = set.intersection(*(set(f) for f in old))
        b = set.intersection(*(set(f) for f in new))
        require(a and b and not a & b and len(a|b) == 6, 'Wrong bistellar support')
        expected_old = {tuple(sorted(a | (b-{v}))) for v in b}
        expected_new = {tuple(sorted((a-{v}) | b)) for v in a}
        require(old == expected_old and new == expected_new, 'Not the complementary simplex-boundary joins')
        require(self.star(a) == old, 'Incomplete old star in bistellar move')
        require(not self.star(b), 'New bistellar face already exists')
        self.replace(old,new)

    def contract(self, old, new, u, v):
        require(type(u) is int and type(v) is int and u != v, 'Bad contraction endpoints')
        su, sv = self.star((u,)), self.star((v,))
        edge = su & sv
        require(edge, 'Contraction endpoints do not span an edge')
        require(old == su, 'Contraction does not record the complete removed-vertex star')
        expected = {tuple(sorted(v if x == u else x for x in f)) for f in su if v not in f}
        require(new == expected and len(new) == sum(v not in f for f in su), 'Wrong contraction image')
        # All faces, including common tetrahedra, are required in dimension four.
        lu = all_faces(tuple(x for x in f if x not in (u,v)) for f in su)
        lv = all_faces(tuple(x for x in f if x not in (u,v)) for f in sv)
        le = all_faces(tuple(x for x in f if x not in (u,v)) for f in edge)
        require(lu & lv == le, 'Full link condition fails')
        self.replace(old,new)


def replay(source, journal, output, receipt_path=None):
    started = time.monotonic()
    facets, initial_meta = read_strict_source(source)
    state = State(facets)
    source_hash = file_sha256(source)
    snapshots = {}
    current_path = []
    stats = Counter()
    footer = None
    count = 0
    with open(journal, encoding='utf-8') as f:
        for lineno, line in enumerate(f,1):
            require(line.strip(), f'Blank journal line {lineno}')
            e = json.loads(line)
            require(e.get('seq') == count and type(e.get('seq')) is int, 'Journal sequence mismatch')
            count += 1
            kind = e.get('event')
            require(footer is None, 'Data after footer')
            if lineno == 1:
                require(kind == 'header' and e.get('format') == 'pl-move-journal-v1', 'Bad journal header')
                require(e.get('input_sha256') == source_hash, 'Journal input hash mismatch')
                continue
            if kind == 'move':
                old, new = canonical_list(e.get('old'),'old'), canonical_list(e.get('new'),'new')
                if e.get('kind') == 'bistellar':
                    state.bistellar(old,new)
                    stats[f'bistellar_{len(old)}_{len(new)}'] += 1
                elif e.get('kind') == 'contract':
                    state.contract(old,new,e.get('u'),e.get('v'))
                    stats['contract'] += 1
                else:
                    raise ValueError('Unsupported move kind')
                current_path.append(e['seq'])
            elif kind == 'snapshot':
                sid = e.get('id')
                require(type(sid) is int and sid not in snapshots, 'Duplicate or invalid snapshot ID')
                snapshots[sid] = (frozenset(state.facets),tuple(current_path))
                stats['snapshot'] += 1
            elif kind == 'restore':
                sid = e.get('id')
                require(type(sid) is int and sid in snapshots, 'Restore references unknown snapshot')
                saved, path = snapshots[sid]
                state = State(saved); current_path = list(path)
                stats['restore'] += 1
            elif kind == 'relabel':
                mapping = e.get('mapping')
                require(isinstance(mapping,list) and all(isinstance(p,list) and len(p)==2 and all(type(x) is int and 0<=x<2**63 for x in p) for p in mapping), 'Bad relabeling')
                d = dict(mapping)
                require(len(d) == len(mapping) and set(d) == set(state.inc) and len(set(d.values())) == len(d),
                        'Relabeling is not a bijection of exactly the used vertices')
                state = State(tuple(sorted(d[v] for v in f)) for f in state.facets)
                current_path.append(e['seq']); stats['relabel'] += 1
            elif kind == 'footer':
                footer = e
            else:
                raise ValueError('Unsupported journal event: '+str(kind))
    require(footer is not None, 'Incomplete journal: no footer')
    output_hash = file_sha256(output)
    require(footer.get('output_sha256') == output_hash, 'Output NPZ hash mismatch')
    expected, final_meta = read_strict_source(output)
    require(state.facets == expected, 'Replayed facets differ from output')
    canonical = canonical_facets_sha256(state.facets)
    require(footer.get('canonical_facets_sha256') == canonical, 'Canonical facet hash mismatch')
    result = {'status':'PASS','input_sha256':source_hash,'output_sha256':output_hash,
              'journal_sha256':file_sha256(journal),'canonical_facets_sha256':canonical,
              'initial':initial_meta,'final':final_meta,'events':count,'move_counts':dict(stats),
              'final_branch_event_sequences':current_path,'seconds':round(time.monotonic()-started,3),
              'conclusion':'Every recorded branch is PL equivalent to the input, assuming the input is a closed combinatorial 4-manifold.',
              'source_history_before_input':'NOT_CERTIFIED_BY_THIS_JOURNAL',
              'standardness':'NOT_ESTABLISHED','cork':'NOT_ESTABLISHED'}
    if receipt_path:
        Path(receipt_path).write_text(json.dumps(result,indent=2)+'\n')
    summary = {k:v for k,v in result.items() if k!='final_branch_event_sequences'}
    summary['final_branch_events'] = len(current_path)
    print(json.dumps(summary,sort_keys=True),flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path); p.add_argument('journal',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--receipt',type=Path)
    a = p.parse_args()
    try:
        replay(a.input,a.journal,a.output,a.receipt)
    except Exception as exc:
        print(json.dumps({'status':'FAIL','error':str(exc)}),flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
