#!/usr/bin/env python3
"""Independent C++17 replay verifier for pl-move-journal-v1.

Enforces the same mathematical and formatting checks as verify_pl_journal.py
(ordinary simpliciality, facet-pairing agreement, quotient k-face bijections
for k=0..3, connectivity, bistellar moves, full 4D contraction link condition,
snapshots, restores, relabels, and exact canonical facet-set SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

CPP_VERIFIER_SOURCE = r"""
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using Facet = std::array<int64_t, 5>;
using Tuple4 = std::array<int64_t, 4>;
using Tuple3 = std::array<int64_t, 3>;
using Tuple2 = std::array<int64_t, 2>;

static void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct FacetHash {
    size_t operator()(const Facet& f) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < 5; ++i) {
            uint64_t x = static_cast<uint64_t>(f[i]);
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct UnionFind {
    std::vector<uint32_t> parent;
    std::vector<uint8_t> rank;
    explicit UnionFind(size_t n) : parent(n), rank(n, 0) {
        for (size_t i = 0; i < n; ++i) parent[i] = static_cast<uint32_t>(i);
    }
    uint32_t find(uint32_t x) {
        uint32_t r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            uint32_t nxt = parent[x];
            parent[x] = r;
            x = nxt;
        }
        return r;
    }
    void join(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank[a] < rank[b]) std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b]) ++rank[a];
    }
};

struct StrictMeta {
    std::array<int64_t, 5> f_vector{};
    int64_t chi = 0;
};

struct TetOcc {
    Tuple4 tet;
    int32_t s;
    uint8_t f;
};

static std::pair<std::vector<Facet>, StrictMeta> read_strict_binary(const char* path) {
    FILE* fp = std::fopen(path, "rb");
    require(fp != nullptr, std::string("Cannot open binary complex: ") + path);
    int64_t n64 = 0;
    require(std::fread(&n64, sizeof(int64_t), 1, fp) == 1 && n64 > 0, "Bad simplex count");
    const size_t n = static_cast<size_t>(n64);

    std::vector<Facet> top(n);
    std::vector<int64_t> adj(n * 5);
    std::vector<int8_t> perm(n * 25);
    require(std::fread(top.data(), sizeof(Facet), n, fp) == n, "Truncated simplices");
    require(std::fread(adj.data(), sizeof(int64_t), n * 5, fp) == n * 5, "Truncated adjacent");
    require(std::fread(perm.data(), sizeof(int8_t), n * 25, fp) == n * 25, "Truncated permutations");
    std::fclose(fp);

    // 1. Check bounds, distinct vertices per simplex, and unique sorted 4-simplices
    std::vector<Facet> facets(n);
    for (size_t s = 0; s < n; ++s) {
        Facet f = top[s];
        for (int i = 0; i < 5; ++i) require(f[i] >= 0, "Vertex label out of range");
        std::sort(f.begin(), f.end());
        for (int i = 1; i < 5; ++i) {
            require(f[i] != f[i - 1], "Input is not ordinary simplicial: repeated vertex in facet");
        }
        facets[s] = f;
        for (int i = 0; i < 5; ++i) {
            int64_t nb = adj[s * 5 + i];
            require(nb >= 0 && nb < n64, "Input must be closed; bad neighbor index");
            for (int j = 0; j < 5; ++j) {
                int8_t pv = perm[(s * 5 + i) * 5 + j];
                require(pv >= 0 && pv < 5, "Permutation entry out of range");
            }
        }
    }
    std::sort(facets.begin(), facets.end());
    for (size_t i = 1; i < n; ++i) {
        require(facets[i] != facets[i - 1], "Input is not ordinary simplicial: duplicate facet");
    }

    // 2. Check every tetrahedron has exactly two cofaces and facet pairings agree identically
    require((5 * n) % 2 == 0, "Odd number of facet occurrences");
    std::vector<TetOcc> tets(5 * n);
    for (size_t s = 0; s < n; ++s) {
        const Facet& row = top[s];
        for (int f = 0; f < 5; ++f) {
            Tuple4 t{};
            int k = 0;
            for (int i = 0; i < 5; ++i) if (i != f) t[k++] = row[i];
            std::sort(t.begin(), t.end());
            tets[s * 5 + f] = {t, static_cast<int32_t>(s), static_cast<uint8_t>(f)};
        }
    }
    std::sort(tets.begin(), tets.end(), [](const TetOcc& a, const TetOcc& b) {
        return a.tet < b.tet;
    });
    for (size_t i = 0; i < tets.size(); i += 2) {
        require(tets[i].tet == tets[i + 1].tet, "A tetrahedron does not have exactly two cofaces");
        require(i + 2 == tets.size() || tets[i + 2].tet != tets[i].tet,
                "A tetrahedron has more than two cofaces");
        int32_t s0 = tets[i].s, t0 = tets[i + 1].s;
        int f0 = tets[i].f, g0 = tets[i + 1].f;
        require(s0 != t0, "Self-glued simplex");
        const std::array<std::array<int, 4>, 2> dirs = {{{s0, f0, t0, g0}, {t0, g0, s0, f0}}};
        for (const auto& d : dirs) {
            int32_t s = d[0], t = d[2];
            int f = d[1], g = d[3];
            const int8_t* p = &perm[(static_cast<size_t>(s) * 5 + f) * 5];
            const int8_t* q = &perm[(static_cast<size_t>(t) * 5 + g) * 5];
            int mask = 0;
            for (int v = 0; v < 5; ++v) mask |= (1 << p[v]);
            require(mask == 31, "Not a facet permutation");
            require(adj[static_cast<size_t>(s) * 5 + f] == t && p[f] == g,
                    "Facet pairing disagrees with vertex labels");
            for (int v = 0; v < 5; ++v) {
                if (v != f) {
                    require(top[s][v] == top[t][p[v]], "Facet vertex map disagrees with labels");
                }
                require(q[p[v]] == v, "Noninverse facet map");
            }
        }
    }
    tets.clear();
    tets.shrink_to_fit();

    // 3. Exact quotient k-face bijection for size = 1, 2, 3, 4 (k = 0, 1, 2, 3)
    StrictMeta meta;
    for (int sz = 1; sz <= 4; ++sz) {
        std::vector<std::array<int, 4>> local;
        std::vector<int> local_mask;
        int idx_of_mask[32];
        std::fill(std::begin(idx_of_mask), std::end(idx_of_mask), -1);

        for (int mask = 0; mask < 32; ++mask) {
            if (__builtin_popcount(mask) == sz) {
                std::array<int, 4> comb = {-1, -1, -1, -1};
                int c = 0;
                for (int v = 0; v < 5; ++v) if (mask & (1 << v)) comb[c++] = v;
                idx_of_mask[mask] = static_cast<int>(local.size());
                local.push_back(comb);
                local_mask.push_back(mask);
            }
        }
        const size_t m = local.size();
        require(n * m < std::numeric_limits<uint32_t>::max(), "UF size exceeds uint32");
        UnionFind uf(n * m);

        for (size_t s = 0; s < n; ++s) {
            for (int f = 0; f < 5; ++f) {
                int64_t t = adj[s * 5 + f];
                if (static_cast<int64_t>(s) >= t) continue;
                const int8_t* p = &perm[(s * 5 + f) * 5];
                for (size_t j = 0; j < m; ++j) {
                    if (local_mask[j] & (1 << f)) continue;
                    int tmask = 0;
                    for (int c = 0; c < sz; ++c) tmask |= (1 << p[local[j][c]]);
                    int j2 = idx_of_mask[tmask];
                    require(j2 >= 0, "Internal face mask lookup error");
                    uf.join(static_cast<uint32_t>(s * m + j),
                            static_cast<uint32_t>(static_cast<size_t>(t) * m + j2));
                }
            }
        }

        auto face_label = [&](size_t s, size_t j) -> Tuple4 {
            Tuple4 lab = {-1, -1, -1, -1};
            for (int c = 0; c < sz; ++c) lab[c] = top[s][local[j][c]];
            std::sort(lab.begin(), lab.begin() + sz);
            return lab;
        };

        std::vector<Tuple4> root_labels;
        for (size_t s = 0; s < n; ++s) {
            for (size_t j = 0; j < m; ++j) {
                uint32_t x = static_cast<uint32_t>(s * m + j);
                uint32_t r = uf.find(x);
                Tuple4 lx = face_label(s, j);
                if (r == x) {
                    root_labels.push_back(lx);
                } else {
                    Tuple4 lr = face_label(r / m, r % m);
                    require(lx == lr, "Quotient face has inconsistent labels");
                }
            }
        }
        std::sort(root_labels.begin(), root_labels.end());
        for (size_t i = 1; i < root_labels.size(); ++i) {
            require(root_labels[i] != root_labels[i - 1],
                    "Labels merge distinct quotient faces");
        }
        meta.f_vector[sz - 1] = static_cast<int64_t>(root_labels.size());
    }

    // 4. Connectivity BFS
    std::vector<uint8_t> vis(n, 0);
    std::vector<int32_t> q;
    q.reserve(n);
    vis[0] = 1;
    q.push_back(0);
    for (size_t head = 0; head < q.size(); ++head) {
        int32_t s = q[head];
        for (int f = 0; f < 5; ++f) {
            int32_t t = static_cast<int32_t>(adj[static_cast<size_t>(s) * 5 + f]);
            if (!vis[t]) {
                vis[t] = 1;
                q.push_back(t);
            }
        }
    }
    require(q.size() == n, "Disconnected input");
    meta.f_vector[4] = n64;
    meta.chi = meta.f_vector[0] - meta.f_vector[1] + meta.f_vector[2] - meta.f_vector[3] + meta.f_vector[4];
    return {std::move(facets), meta};
}

// --- Minimal strict recursive-descent JSON parser ---
struct JVal {
    enum Type { NUL, BOOL, INT, DOUBLE, STR, ARR, OBJ } type = NUL;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    std::string parse_string() {
        require(p < end && *p == '"', "Expected '\"' in JSON");
        ++p;
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c == '\\') {
                require(p < end, "Unterminated escape in JSON string");
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        require(end - p >= 4, "Truncated \\u escape");
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = *p++;
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= (h - '0');
                            else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
                            else throw std::runtime_error("Invalid hex in \\u escape");
                        }
                        if (code < 0x80) out.push_back(static_cast<char>(code));
                        else out.push_back('?');
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JVal parse_value() {
        skip_ws();
        require(p < end, "Unexpected end of JSON");
        char c = *p;
        if (c == '{') {
            ++p;
            JVal v;
            v.type = JVal::OBJ;
            skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                require(p < end && *p == ':', "Expected ':' in JSON object");
                ++p;
                v.obj[std::move(k)] = parse_value();
                skip_ws();
                require(p < end, "Unterminated JSON object");
                if (*p == '}') { ++p; return v; }
                require(*p == ',', "Expected ',' or '}' in JSON object");
                ++p;
            }
        }
        if (c == '[') {
            ++p;
            JVal v;
            v.type = JVal::ARR;
            skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (true) {
                v.arr.push_back(parse_value());
                skip_ws();
                require(p < end, "Unterminated JSON array");
                if (*p == ']') { ++p; return v; }
                require(*p == ',', "Expected ',' or ']' in JSON array");
                ++p;
            }
        }
        if (c == '"') {
            JVal v;
            v.type = JVal::STR;
            v.s = parse_string();
            return v;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; JVal v; v.type = JVal::BOOL; v.b = true; return v;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; JVal v; v.type = JVal::BOOL; v.b = false; return v;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; JVal v; v.type = JVal::NUL; return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p;
            bool is_float = false;
            if (*p == '-') ++p;
            require(p < end && *p >= '0' && *p <= '9', "Bad JSON number");
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') {
                is_float = true;
                ++p;
                require(p < end && *p >= '0' && *p <= '9', "Bad JSON fraction");
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_float = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                require(p < end && *p >= '0' && *p <= '9', "Bad JSON exponent");
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string tok(start, p);
            JVal v;
            if (!is_float) {
                errno = 0;
                char* eptr = nullptr;
                long long val = std::strtoll(tok.c_str(), &eptr, 10);
                if (errno == 0 && eptr == tok.c_str() + tok.size()) {
                    v.type = JVal::INT;
                    v.i = static_cast<int64_t>(val);
                    return v;
                }
            }
            v.type = JVal::DOUBLE;
            v.d = std::strtod(tok.c_str(), nullptr);
            return v;
        }
        throw std::runtime_error(std::string("Unexpected JSON token at: ") + c);
    }
};

static JVal parse_json_line(const std::string& line) {
    JsonParser jp{line.data(), line.data() + line.size()};
    JVal v = jp.parse_value();
    jp.skip_ws();
    require(jp.p == jp.end, "Trailing garbage on JSON line");
    return v;
}

static std::vector<Facet> canonical_list(const JVal* node, const char* name) {
    require(node != nullptr && node->type == JVal::ARR, std::string(name) + " must be a list");
    std::vector<Facet> out;
    out.reserve(node->arr.size());
    for (const auto& row : node->arr) {
        require(row.type == JVal::ARR && row.arr.size() == 5, std::string(name) + ": wrong facet size");
        Facet f{};
        for (int i = 0; i < 5; ++i) {
            require(row.arr[i].type == JVal::INT && row.arr[i].i >= 0,
                    std::string(name) + ": invalid vertex");
            f[i] = row.arr[i].i;
        }
        std::sort(f.begin(), f.end());
        for (int i = 1; i < 5; ++i) {
            require(f[i] != f[i - 1], std::string(name) + ": repeated vertex in facet");
        }
        out.push_back(f);
    }
    std::sort(out.begin(), out.end());
    for (size_t i = 1; i < out.size(); ++i) {
        require(out[i] != out[i - 1], std::string(name) + ": duplicate facet");
    }
    return out;
}

static inline bool facet_contains(const Facet& f, int64_t x) {
    return f[0] == x || f[1] == x || f[2] == x || f[3] == x || f[4] == x;
}

template <typename T>
static inline void sort_unique(std::vector<T>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

struct State {
    std::vector<Facet> pents;
    std::vector<uint8_t> alive;
    std::vector<int32_t> free_ids;
    std::unordered_map<Facet, int32_t, FacetHash> facet_to_id;
    std::unordered_map<int64_t, std::vector<int32_t>> v_inc;

    explicit State(const std::vector<Facet>& init_facets) {
        reset(init_facets);
    }

    void reset(const std::vector<Facet>& init_facets) {
        pents.clear();
        alive.clear();
        free_ids.clear();
        facet_to_id.clear();
        v_inc.clear();
        pents.reserve(init_facets.size());
        alive.reserve(init_facets.size());
        facet_to_id.reserve(init_facets.size() * 2 + 16);
        for (const auto& f : init_facets) {
            int32_t id = static_cast<int32_t>(pents.size());
            auto [it, inserted] = facet_to_id.emplace(f, id);
            require(inserted, "Duplicate facet in state initialization");
            pents.push_back(f);
            alive.push_back(1);
            for (int i = 0; i < 5; ++i) v_inc[f[i]].push_back(id);
        }
    }

    std::vector<Facet> all_sorted_facets() const {
        std::vector<Facet> out;
        out.reserve(facet_to_id.size());
        for (size_t i = 0; i < pents.size(); ++i) {
            if (alive[i]) out.push_back(pents[i]);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    std::vector<Facet> star(const std::vector<int64_t>& face) const {
        if (face.empty()) return all_sorted_facets();
        const std::vector<int32_t>* best = nullptr;
        for (int64_t v : face) {
            auto it = v_inc.find(v);
            if (it == v_inc.end() || it->second.empty()) return {};
            if (best == nullptr || it->second.size() < best->size()) best = &it->second;
        }
        std::vector<Facet> out;
        out.reserve(best->size());
        for (int32_t fid : *best) {
            const Facet& f = pents[fid];
            bool ok = true;
            for (int64_t v : face) {
                if (!facet_contains(f, v)) { ok = false; break; }
            }
            if (ok) out.push_back(f);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    void replace(const std::vector<Facet>& old_f, const std::vector<Facet>& new_f) {
        std::vector<int32_t> del_ids;
        del_ids.reserve(old_f.size());
        for (const auto& f : old_f) {
            auto it = facet_to_id.find(f);
            require(it != facet_to_id.end(), "Removed facet absent");
            del_ids.push_back(it->second);
        }
        for (size_t k = 0; k < old_f.size(); ++k) {
            const Facet& f = old_f[k];
            int32_t id = del_ids[k];
            facet_to_id.erase(f);
            alive[id] = 0;
            free_ids.push_back(id);
            for (int i = 0; i < 5; ++i) {
                auto it = v_inc.find(f[i]);
                auto& vec = it->second;
                for (size_t j = 0; j < vec.size(); ++j) {
                    if (vec[j] == id) {
                        vec[j] = vec.back();
                        vec.pop_back();
                        break;
                    }
                }
                if (vec.empty()) v_inc.erase(it);
            }
        }
        for (const auto& f : new_f) {
            require(facet_to_id.find(f) == facet_to_id.end(), "Duplicate insertion");
            int32_t id;
            if (!free_ids.empty()) {
                id = free_ids.back();
                free_ids.pop_back();
                pents[id] = f;
                alive[id] = 1;
            } else {
                id = static_cast<int32_t>(pents.size());
                pents.push_back(f);
                alive.push_back(1);
            }
            facet_to_id.emplace(f, id);
            for (int i = 0; i < 5; ++i) v_inc[f[i]].push_back(id);
        }
    }

    void bistellar(const std::vector<Facet>& old_f, const std::vector<Facet>& new_f) {
        require(!old_f.empty() && !new_f.empty() && old_f.size() <= 5 &&
                old_f.size() + new_f.size() == 6,
                "Wrong bistellar facet counts");
        auto intersect_all = [](const std::vector<Facet>& fs) {
            std::vector<int64_t> cur(fs[0].begin(), fs[0].end());
            std::vector<int64_t> nxt;
            for (size_t i = 1; i < fs.size(); ++i) {
                nxt.clear();
                std::set_intersection(cur.begin(), cur.end(),
                                      fs[i].begin(), fs[i].end(),
                                      std::back_inserter(nxt));
                cur.swap(nxt);
            }
            return cur;
        };
        std::vector<int64_t> a = intersect_all(old_f);
        std::vector<int64_t> b = intersect_all(new_f);
        std::vector<int64_t> ab_inter;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(ab_inter));
        require(!a.empty() && !b.empty() && ab_inter.empty() && a.size() + b.size() == 6,
                "Wrong bistellar support");

        std::vector<Facet> exp_old;
        exp_old.reserve(b.size());
        for (int64_t drop : b) {
            Facet f{};
            int k = 0;
            for (int64_t x : a) f[k++] = x;
            for (int64_t x : b) if (x != drop) f[k++] = x;
            require(k == 5, "Bad bistellar old support");
            std::sort(f.begin(), f.end());
            exp_old.push_back(f);
        }
        std::sort(exp_old.begin(), exp_old.end());

        std::vector<Facet> exp_new;
        exp_new.reserve(a.size());
        for (int64_t drop : a) {
            Facet f{};
            int k = 0;
            for (int64_t x : a) if (x != drop) f[k++] = x;
            for (int64_t x : b) f[k++] = x;
            require(k == 5, "Bad bistellar new support");
            std::sort(f.begin(), f.end());
            exp_new.push_back(f);
        }
        std::sort(exp_new.begin(), exp_new.end());

        require(old_f == exp_old && new_f == exp_new, "Not the complementary simplex-boundary joins");
        require(star(a) == old_f, "Incomplete old star in bistellar move");
        require(star(b).empty(), "New bistellar face already exists");
        replace(old_f, new_f);
    }

    void contract(const std::vector<Facet>& old_f, const std::vector<Facet>& new_f,
                  int64_t u, int64_t v) {
        require(u >= 0 && v >= 0 && u != v, "Bad contraction endpoints");
        std::vector<Facet> su = star({u});
        std::vector<Facet> sv = star({v});
        std::vector<Facet> edge;
        std::set_intersection(su.begin(), su.end(), sv.begin(), sv.end(), std::back_inserter(edge));
        require(!edge.empty(), "Contraction endpoints do not span an edge");
        require(old_f == su, "Contraction does not record the complete removed-vertex star");

        std::vector<Facet> expected;
        expected.reserve(su.size());
        for (const auto& f : su) {
            if (facet_contains(f, v)) continue;
            Facet nf = f;
            for (int i = 0; i < 5; ++i) if (nf[i] == u) { nf[i] = v; break; }
            std::sort(nf.begin(), nf.end());
            expected.push_back(nf);
        }
        size_t raw_cnt = expected.size();
        sort_unique(expected);
        require(expected.size() == raw_cnt && new_f == expected, "Wrong contraction image");

        // Full link condition across all proper face dimensions (k = 1, 2, 3, 4)
        // k = 1 (vertices)
        std::vector<int64_t> lu1, lv1, le1, inter1;
        for (const auto& f : su) for (int i = 0; i < 5; ++i) if (f[i] != u && f[i] != v) lu1.push_back(f[i]);
        for (const auto& f : sv) for (int i = 0; i < 5; ++i) if (f[i] != u && f[i] != v) lv1.push_back(f[i]);
        for (const auto& f : edge) for (int i = 0; i < 5; ++i) if (f[i] != u && f[i] != v) le1.push_back(f[i]);
        sort_unique(lu1); sort_unique(lv1); sort_unique(le1);
        std::set_intersection(lu1.begin(), lu1.end(), lv1.begin(), lv1.end(), std::back_inserter(inter1));
        require(inter1 == le1, "Full link condition fails (dim 0)");

        // k = 2 (edges)
        std::vector<Tuple2> lu2, lv2, le2, inter2;
        auto push_pairs = [&](const std::vector<Facet>& fs, std::vector<Tuple2>& out) {
            for (const auto& f : fs) {
                int64_t q[4]; int m = 0;
                for (int i = 0; i < 5; ++i) if (f[i] != u && f[i] != v) q[m++] = f[i];
                for (int i = 0; i < m; ++i)
                    for (int j = i + 1; j < m; ++j)
                        out.push_back({q[i], q[j]});
            }
            sort_unique(out);
        };
        push_pairs(su, lu2); push_pairs(sv, lv2); push_pairs(edge, le2);
        std::set_intersection(lu2.begin(), lu2.end(), lv2.begin(), lv2.end(), std::back_inserter(inter2));
        require(inter2 == le2, "Full link condition fails (dim 1)");

        // k = 3 (triangles)
        std::vector<Tuple3> lu3, lv3, le3, inter3;
        auto push_tris = [&](const std::vector<Facet>& fs, std::vector<Tuple3>& out) {
            for (const auto& f : fs) {
                int64_t q[4]; int m = 0;
                for (int i = 0; i < 5; ++i) if (f[i] != u && f[i] != v) q[m++] = f[i];
                for (int i = 0; i < m; ++i)
                    for (int j = i + 1; j < m; ++j)
                        for (int k = j + 1; k < m; ++k)
                            out.push_back({q[i], q[j], q[k]});
            }
            sort_unique(out);
        };
        push_tris(su, lu3); push_tris(sv, lv3); push_tris(edge, le3);
        std::set_intersection(lu3.begin(), lu3.end(), lv3.begin(), lv3.end(), std::back_inserter(inter3));
        require(inter3 == le3, "Full link condition fails (dim 2)");

        // k = 4 (tetrahedra: le4 is empty)
        std::vector<Tuple4> lu4, lv4, inter4;
        for (const auto& f : su) {
            if (facet_contains(f, v)) continue;
            Tuple4 q{}; int m = 0;
            for (int i = 0; i < 5; ++i) if (f[i] != u) q[m++] = f[i];
            lu4.push_back(q);
        }
        for (const auto& f : sv) {
            if (facet_contains(f, u)) continue;
            Tuple4 q{}; int m = 0;
            for (int i = 0; i < 5; ++i) if (f[i] != v) q[m++] = f[i];
            lv4.push_back(q);
        }
        sort_unique(lu4); sort_unique(lv4);
        std::set_intersection(lu4.begin(), lu4.end(), lv4.begin(), lv4.end(), std::back_inserter(inter4));
        require(inter4.empty(), "Full link condition fails (dim 3)");

        replace(old_f, new_f);
    }
};

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "Usage: %s in.bin journal.jsonl out.bin in_sha out_sha out_canon_sha\n", argv[0]);
        return 2;
    }
    try {
        const char* in_bin = argv[1];
        const char* journal_path = argv[2];
        const char* out_bin = argv[3];
        const std::string source_hash = argv[4];
        const std::string output_hash = argv[5];
        const std::string out_canon_sha = argv[6];

        auto [init_facets, init_meta] = read_strict_binary(in_bin);
        State state(init_facets);
        init_facets.clear();
        init_facets.shrink_to_fit();

        std::unordered_map<int64_t, std::pair<std::vector<Facet>, std::vector<int64_t>>> snapshots;
        std::vector<int64_t> current_path;
        std::unordered_map<std::string, int64_t> stats;
        bool footer_seen = false;
        std::string footer_out_sha, footer_canon_sha;
        int64_t count = 0;

        std::ifstream jfs(journal_path);
        require(jfs.is_open(), std::string("Cannot open journal: ") + journal_path);
        std::string line;
        int64_t lineno = 0;
        while (std::getline(jfs, line)) {
            ++lineno;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bool blank = true;
            for (char c : line) if (!std::isspace(static_cast<unsigned char>(c))) { blank = false; break; }
            require(!blank, "Blank journal line " + std::to_string(lineno));

            JVal e = parse_json_line(line);
            require(e.type == JVal::OBJ, "Journal line is not a JSON object");
            const JVal* seq_v = e.get("seq");
            require(seq_v != nullptr && seq_v->type == JVal::INT && seq_v->i == count,
                    "Journal sequence mismatch");
            ++count;

            const JVal* ev_v = e.get("event");
            require(ev_v != nullptr && ev_v->type == JVal::STR, "Missing event string");
            const std::string& kind = ev_v->s;
            require(!footer_seen, "Data after footer");

            if (lineno == 1) {
                const JVal* fmt = e.get("format");
                const JVal* ih = e.get("input_sha256");
                require(kind == "header" && fmt != nullptr && fmt->type == JVal::STR &&
                        fmt->s == "pl-move-journal-v1", "Bad journal header");
                require(ih != nullptr && ih->type == JVal::STR && ih->s == source_hash,
                        "Journal input hash mismatch");
                continue;
            }

            if (kind == "move") {
                std::vector<Facet> old_f = canonical_list(e.get("old"), "old");
                std::vector<Facet> new_f = canonical_list(e.get("new"), "new");
                const JVal* mk = e.get("kind");
                require(mk != nullptr && mk->type == JVal::STR, "Missing move kind");
                if (mk->s == "bistellar") {
                    state.bistellar(old_f, new_f);
                    stats["bistellar_" + std::to_string(old_f.size()) + "_" + std::to_string(new_f.size())]++;
                } else if (mk->s == "contract") {
                    const JVal* uv = e.get("u");
                    const JVal* vv = e.get("v");
                    require(uv != nullptr && uv->type == JVal::INT &&
                            vv != nullptr && vv->type == JVal::INT, "Bad contraction endpoints");
                    state.contract(old_f, new_f, uv->i, vv->i);
                    stats["contract"]++;
                } else {
                    throw std::runtime_error("Unsupported move kind");
                }
                current_path.push_back(seq_v->i);
            } else if (kind == "snapshot") {
                const JVal* sid = e.get("id");
                require(sid != nullptr && sid->type == JVal::INT &&
                        snapshots.find(sid->i) == snapshots.end(),
                        "Duplicate or invalid snapshot ID");
                snapshots.emplace(sid->i, std::make_pair(state.all_sorted_facets(), current_path));
                stats["snapshot"]++;
            } else if (kind == "restore") {
                const JVal* sid = e.get("id");
                require(sid != nullptr && sid->type == JVal::INT, "Invalid restore ID");
                auto it = snapshots.find(sid->i);
                require(it != snapshots.end(), "Restore references unknown snapshot");
                state.reset(it->second.first);
                current_path = it->second.second;
                stats["restore"]++;
            } else if (kind == "relabel") {
                const JVal* mp = e.get("mapping");
                require(mp != nullptr && mp->type == JVal::ARR, "Bad relabeling");
                std::unordered_map<int64_t, int64_t> d;
                d.reserve(mp->arr.size() * 2 + 16);
                std::unordered_set<int64_t> vals;
                vals.reserve(mp->arr.size() * 2 + 16);
                for (const auto& pair_v : mp->arr) {
                    require(pair_v.type == JVal::ARR && pair_v.arr.size() == 2 &&
                            pair_v.arr[0].type == JVal::INT && pair_v.arr[1].type == JVal::INT &&
                            pair_v.arr[0].i >= 0 && pair_v.arr[1].i >= 0,
                            "Bad relabeling entry");
                    int64_t ov = pair_v.arr[0].i, nv = pair_v.arr[1].i;
                    require(d.emplace(ov, nv).second, "Duplicate old vertex in relabeling");
                    require(vals.insert(nv).second, "Duplicate new vertex in relabeling");
                }
                require(d.size() == state.v_inc.size(),
                        "Relabeling is not a bijection of exactly the used vertices");
                for (const auto& kv : state.v_inc) {
                    require(d.find(kv.first) != d.end(),
                            "Relabeling is not a bijection of exactly the used vertices");
                }
                std::vector<Facet> mapped;
                mapped.reserve(state.facet_to_id.size());
                for (size_t i = 0; i < state.pents.size(); ++i) {
                    if (!state.alive[i]) continue;
                    Facet nf{};
                    for (int k = 0; k < 5; ++k) nf[k] = d[state.pents[i][k]];
                    std::sort(nf.begin(), nf.end());
                    mapped.push_back(nf);
                }
                state.reset(mapped);
                current_path.push_back(seq_v->i);
                stats["relabel"]++;
            } else if (kind == "footer") {
                const JVal* oh = e.get("output_sha256");
                const JVal* ch = e.get("canonical_facets_sha256");
                require(oh != nullptr && oh->type == JVal::STR, "Footer missing output_sha256");
                require(ch != nullptr && ch->type == JVal::STR, "Footer missing canonical_facets_sha256");
                footer_out_sha = oh->s;
                footer_canon_sha = ch->s;
                footer_seen = true;
            } else {
                throw std::runtime_error("Unsupported journal event: " + kind);
            }
        }

        require(footer_seen, "Incomplete journal: no footer");
        require(footer_out_sha == output_hash, "Output NPZ hash mismatch");

        auto [expected_facets, final_meta] = read_strict_binary(out_bin);
        std::vector<Facet> replayed_facets = state.all_sorted_facets();
        require(replayed_facets == expected_facets, "Replayed facets differ from output");
        require(footer_canon_sha == out_canon_sha, "Canonical facet hash mismatch");

        // Emit structured JSON on stdout for Python wrapper
        std::printf("{\"initial_f\":[%lld,%lld,%lld,%lld,%lld],\"initial_chi\":%lld,"
                    "\"final_f\":[%lld,%lld,%lld,%lld,%lld],\"final_chi\":%lld,"
                    "\"events\":%lld,\"final_branch_events\":%zu,\"move_counts\":{",
                    (long long)init_meta.f_vector[0], (long long)init_meta.f_vector[1],
                    (long long)init_meta.f_vector[2], (long long)init_meta.f_vector[3],
                    (long long)init_meta.f_vector[4], (long long)init_meta.chi,
                    (long long)final_meta.f_vector[0], (long long)final_meta.f_vector[1],
                    (long long)final_meta.f_vector[2], (long long)final_meta.f_vector[3],
                    (long long)final_meta.f_vector[4], (long long)final_meta.chi,
                    (long long)count, current_path.size());
        bool first = true;
        for (const auto& kv : stats) {
            if (!first) std::putchar(',');
            first = false;
            std::printf("\"%s\":%lld", kv.first.c_str(), (long long)kv.second);
        }
        std::printf("}}\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "VERIFICATION_ERROR: %s\n", ex.what());
        return 1;
    }
}
"""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_npz_to_bin(npz_path: Path, bin_path: Path, compute_canon: bool = False) -> str | None:
    with np.load(npz_path, allow_pickle=False) as data:
        for k in ("simplices", "adjacent", "permutations"):
            if k not in data.files:
                raise ValueError(f"{npz_path}: missing required array {k!r}")
        top = data["simplices"]
        adj = data["adjacent"]
        perm = data["permutations"]

    if top.ndim != 2 or top.shape[1] != 5 or top.dtype.kind not in "iu":
        raise ValueError(f"{npz_path}: bad simplex array")
    n = int(top.shape[0])
    if n <= 0 or adj.shape != (n, 5) or perm.shape != (n, 5, 5):
        raise ValueError(f"{npz_path}: bad array shapes")
    if adj.dtype.kind not in "iu" or perm.dtype.kind not in "iu":
        raise ValueError(f"{npz_path}: nonintegral gluing arrays")
    if not (bool(np.all(top >= 0)) and bool(np.all(top < (1 << 63)))):
        raise ValueError(f"{npz_path}: vertex label out of range")
    if not bool(np.all((adj >= 0) & (adj < n))):
        raise ValueError(f"{npz_path}: input must be closed; bad neighbor index")
    if not bool(np.all((perm >= 0) & (perm < 5))):
        raise ValueError(f"{npz_path}: permutation entry out of range")

    top_i8 = np.ascontiguousarray(top, dtype="<i8")
    adj_i8 = np.ascontiguousarray(adj, dtype="<i8")
    perm_i1 = np.ascontiguousarray(perm, dtype="<i1")

    with bin_path.open("wb") as fp:
        fp.write(np.int64(n).tobytes())
        fp.write(top_i8.tobytes(order="C"))
        fp.write(adj_i8.tobytes(order="C"))
        fp.write(perm_i1.tobytes(order="C"))

    if not compute_canon:
        return None
    s_top = np.sort(top_i8, axis=1)
    order = np.lexsort((s_top[:, 4], s_top[:, 3], s_top[:, 2], s_top[:, 1], s_top[:, 0]))
    canon_rows = np.ascontiguousarray(s_top[order], dtype="<i8")
    return hashlib.sha256(canon_rows.tobytes(order="C")).hexdigest()



def load_strict_closed_npz(path: Path | str) -> set[tuple[int, int, int, int, int]]:
    """Fast vectorized strict closed ordinary-simplicial loader for melt_patch_logged.py."""
    import itertools
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    def _req(cond: bool, msg: str) -> None:
        if not bool(cond):
            raise ValueError(msg)

    with np.load(path, allow_pickle=False) as data:
        _req(all(k in data.files for k in ("simplices", "adjacent", "permutations")),
             "Input needs simplices, adjacent, and permutations")
        top = np.asarray(data["simplices"])
        adj = np.asarray(data["adjacent"])
        perm = np.asarray(data["permutations"])

    _req(top.ndim == 2 and top.shape[1] == 5 and top.dtype.kind in "iu", "Bad simplex array")
    n = int(top.shape[0])
    _req(n > 0 and adj.shape == (n, 5) and perm.shape == (n, 5, 5), "Bad array shapes")
    _req(adj.dtype.kind in "iu" and perm.dtype.kind in "iu", "Nonintegral gluing arrays")
    _req(bool(np.all(top >= 0)) and bool(np.all(top < (1 << 63))), "Vertex label out of range")
    _req(bool(np.all((adj >= 0) & (adj < n))), "Input must be closed; bad neighbor index")
    _req(bool(np.all((perm >= 0) & (perm < 5))), "Permutation entry out of range")

    top_i8 = np.ascontiguousarray(top, dtype="<i8")
    s_top = np.sort(top_i8, axis=1)
    _req(bool(np.all(s_top[:, 1:] != s_top[:, :-1])), "Repeated vertex in facet")
    u4 = np.unique(np.ascontiguousarray(s_top, dtype="<i8").view(np.dtype((np.void, 40)))).size
    _req(u4 == n, "Duplicate 4-simplex vertex set")

    t_idx = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], (n, 5))
    f_idx = np.broadcast_to(np.arange(5, dtype=np.int64)[None, :], (n, 5))
    _req(bool(np.all(adj != t_idx)), "Self-glued simplex")
    _req(bool(np.all(np.sort(perm, axis=2) == np.arange(5, dtype=perm.dtype))), "Not a facet permutation")
    opp_f = perm[t_idx, f_idx, f_idx].astype(np.int64)
    _req(bool(np.all(adj[adj, opp_f] == t_idx)), "Facet pairing is not symmetric")
    for i in range(5):
        pi = perm[:, :, i].astype(np.int64)
        _req(bool(np.all(perm[adj, opp_f, pi] == i)), "Noninverse facet map")
    for f in range(5):
        nbr = adj[:, f]
        pf = perm[:, f, :]
        for v in range(5):
            if v != f:
                _req(bool(np.all(top_i8[nbr, pf[:, v]] == top_i8[:, v])),
                     "Facet vertex map disagrees with labels")

    mask = t_idx < adj
    t_a = t_idx[mask]
    f_a = f_idx[mask]
    t_b = adj[mask].astype(np.int64)
    p_ab = perm[mask].astype(np.int64)
    m_pairs = int(t_a.size)
    _req(m_pairs == (5 * n) // 2, "Facet pairing count mismatch")

    g_dual = csr_matrix((np.ones(m_pairs, dtype=np.int8), (t_a, t_b)), shape=(n, n))
    _req(int(connected_components(g_dual, directed=False, return_labels=False)) == 1,
         "Disconnected input")

    # Exact quotient k-face bijection for size = 1, 2, 3, 4 (k = 0, 1, 2, 3)
    for size in (1, 2, 3, 4):
        local = list(itertools.combinations(range(5), size))
        m = len(local)
        lut = np.full((5,) * size, -1, dtype=np.int64)
        for j, face in enumerate(local):
            lut[face] = j
        up, vp = [], []
        for j, face in enumerate(local):
            keep = np.ones(m_pairs, dtype=bool)
            for v in face:
                keep &= f_a != v
            tv = np.sort(p_ab[keep][:, face], axis=1)
            j2 = lut[tuple(tv[:, c] for c in range(size))]
            up.append(m * t_a[keep] + j)
            vp.append(m * t_b[keep] + j2)
        ua = np.concatenate(up)
        va = np.concatenate(vp)
        gk = csr_matrix((np.ones(ua.size, dtype=np.int8), (ua, va)), shape=(m * n, m * n))
        qk = int(connected_components(gk, directed=False, return_labels=False))
        stacked = np.vstack([s_top[:, c] for c in local])
        stacked = np.ascontiguousarray(stacked, dtype="<i8")
        uk = int(np.unique(stacked.view(np.dtype((np.void, 8 * size)))).size)
        _req(qk == uk, f"Labels merge distinct quotient {size - 1}-faces (q={qk}, u={uk})")

    return {tuple(row) for row in s_top.tolist()}

def ensure_binary(build_dir: Path) -> tuple[Path, str]:
    build_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = build_dir / "verify_pl_journal_core.cpp"
    bin_path = build_dir / "verify_pl_journal_core"
    src_text = CPP_VERIFIER_SOURCE.lstrip()
    need_build = (not bin_path.is_file()) or (not cpp_path.is_file()) or (cpp_path.read_text() != src_text)
    if need_build:
        cpp_path.write_text(src_text, encoding="utf-8")
        subprocess.run(["c++", "-O3", "-std=c++17", str(cpp_path), "-o", str(bin_path)], check=True)
    return bin_path, file_sha256(cpp_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("journal", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--receipt", type=Path, default=None)
    ap.add_argument("--build-dir", type=Path, default=Path(__file__).resolve().parent / "release_chain")
    args = ap.parse_args()

    t0 = time.monotonic()
    try:
        bin_path, verifier_cpp_sha = ensure_binary(args.build_dir.resolve())
        in_sha = file_sha256(args.input)
        out_sha = file_sha256(args.output)
        j_sha = file_sha256(args.journal)

        with tempfile.TemporaryDirectory() as td:
            in_bin = Path(td) / "in.bin"
            out_bin = Path(td) / "out.bin"
            export_npz_to_bin(args.input, in_bin, compute_canon=False)
            out_canon_sha = export_npz_to_bin(args.output, out_bin, compute_canon=True)

            proc = subprocess.run(
                [str(bin_path), str(in_bin), str(args.journal), str(out_bin),
                 in_sha, out_sha, out_canon_sha],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(err)
            core = json.loads(proc.stdout.strip().splitlines()[-1])

        result = {
            "status": "PASS",
            "verifier": "verify_pl_journal_cpp.py (C++17 independent replay)",
            "verifier_cpp_sha256": verifier_cpp_sha,
            "input_sha256": in_sha,
            "output_sha256": out_sha,
            "journal_sha256": j_sha,
            "canonical_facets_sha256": out_canon_sha,
            "initial": {
                "f_vector": core["initial_f"],
                "chi": core["initial_chi"],
                "ordinary_simplicial_and_pairing_agreement": True,
                "connected": True,
            },
            "final": {
                "f_vector": core["final_f"],
                "chi": core["final_chi"],
                "ordinary_simplicial_and_pairing_agreement": True,
                "connected": True,
            },
            "events": core["events"],
            "move_counts": core["move_counts"],
            "final_branch_events": core["final_branch_events"],
            "seconds": round(time.monotonic() - t0, 3),
            "conclusion": "Every recorded branch is PL equivalent to the input, assuming the input is a closed combinatorial 4-manifold.",
        }
        if args.receipt:
            args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
