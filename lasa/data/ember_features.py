"""Vectorise EMBER-2018 (feature version 2) raw JSON records into 2,381 numbers.

The block layout follows the EMBER paper/repository (Anderson & Roth, 2018):
    byte histogram (256) | byte-entropy histogram (256) | strings (104) |
    general (10) | header (62) | section (255) | imports (1280) |
    exports (128) | data directories (30)            = 2,381 features
Hashed blocks use signed MurmurHash3 feature hashing, exactly as
sklearn.feature_extraction.FeatureHasher(alternate_sign=True) does.
"""
from __future__ import annotations

import numpy as np
from sklearn.utils import murmurhash3_32

BLOCKS = [("histogram", 256), ("byteentropy", 256), ("strings", 104), ("general", 10),
          ("header", 62), ("section", 255), ("imports", 1280), ("exports", 128),
          ("datadirectories", 30)]
DIM = sum(n for _, n in BLOCKS)


def _hash_into(vec: np.ndarray, offset: int, n: int, items):
    """items: iterable of (string, value)."""
    for s, v in items:
        h = murmurhash3_32(s, seed=0)
        idx = abs(h) % n
        vec[offset + idx] += v if h >= 0 else -v


def _strs(xs):
    return [(str(x), 1.0) for x in xs]


def feature_names() -> list[str]:
    names = [f"hist_{i}" for i in range(256)] + [f"byteent_{i}" for i in range(256)]
    names += ["str_numstrings", "str_avlength", "str_printables"] + \
             [f"str_printdist_{i}" for i in range(96)] + \
             ["str_entropy", "str_paths", "str_urls", "str_registry", "str_MZ"]
    names += ["gen_size", "gen_vsize", "gen_has_debug", "gen_exports", "gen_imports",
              "gen_has_relocations", "gen_has_resources", "gen_has_signature", "gen_has_tls",
              "gen_symbols"]
    names += ["hdr_timestamp"] + [f"hdr_machine_h{i}" for i in range(10)] + \
             [f"hdr_charac_h{i}" for i in range(10)] + [f"hdr_subsys_h{i}" for i in range(10)] + \
             [f"hdr_dllchar_h{i}" for i in range(10)] + [f"hdr_magic_h{i}" for i in range(10)] + \
             ["hdr_major_image_ver", "hdr_minor_image_ver", "hdr_major_linker_ver",
              "hdr_minor_linker_ver", "hdr_major_os_ver", "hdr_minor_os_ver",
              "hdr_major_subsys_ver", "hdr_minor_subsys_ver", "hdr_sizeof_code",
              "hdr_sizeof_headers", "hdr_sizeof_heap_commit"]
    names += ["sec_count", "sec_zero_size", "sec_empty_name", "sec_rx", "sec_w"] + \
             [f"sec_size_h{i}" for i in range(50)] + [f"sec_entropy_h{i}" for i in range(50)] + \
             [f"sec_vsize_h{i}" for i in range(50)] + [f"sec_entry_name_h{i}" for i in range(50)] + \
             [f"sec_entry_props_h{i}" for i in range(50)]
    names += [f"imp_lib_h{i}" for i in range(256)] + [f"imp_func_h{i}" for i in range(1024)]
    names += [f"exp_h{i}" for i in range(128)]
    for i in range(15):
        names += [f"dd{i}_size", f"dd{i}_va"]
    assert len(names) == DIM
    return names


def vectorize(r: dict) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    o = 0
    # byte histogram / byte-entropy histogram (normalised)
    for key in ("histogram", "byteentropy"):
        a = np.asarray(r.get(key, [0] * 256), dtype=np.float64)
        s = a.sum()
        v[o:o + 256] = a / s if s > 0 else a
        o += 256
    # strings
    st = r.get("strings", {})
    pd_ = np.asarray(st.get("printabledist", [0] * 96), dtype=np.float64)
    div = st.get("printables", 0) or 1.0
    v[o:o + 104] = np.concatenate([[st.get("numstrings", 0), st.get("avlength", 0),
                                    st.get("printables", 0)], pd_ / div,
                                   [st.get("entropy", 0), st.get("paths", 0), st.get("urls", 0),
                                    st.get("registry", 0), st.get("MZ", 0)]])
    o += 104
    # general
    g = r.get("general", {})
    v[o:o + 10] = [g.get(k, 0) for k in ("size", "vsize", "has_debug", "exports", "imports",
                                          "has_relocations", "has_resources", "has_signature",
                                          "has_tls", "symbols")]
    o += 10
    # header
    h = r.get("header", {})
    coff, opt = h.get("coff", {}), h.get("optional", {})
    v[o] = coff.get("timestamp", 0)
    _hash_into(v, o + 1, 10, _strs([coff.get("machine", "")]))
    _hash_into(v, o + 11, 10, _strs(coff.get("characteristics", [])))
    _hash_into(v, o + 21, 10, _strs([opt.get("subsystem", "")]))
    _hash_into(v, o + 31, 10, _strs(opt.get("dll_characteristics", [])))
    _hash_into(v, o + 41, 10, _strs([opt.get("magic", "")]))
    v[o + 51:o + 62] = [opt.get(k, 0) for k in (
        "major_image_version", "minor_image_version", "major_linker_version",
        "minor_linker_version", "major_operating_system_version",
        "minor_operating_system_version", "major_subsystem_version",
        "minor_subsystem_version", "sizeof_code", "sizeof_headers", "sizeof_heap_commit")]
    o += 62
    # section
    sec = r.get("section", {})
    sections = sec.get("sections", [])
    v[o:o + 5] = [len(sections),
                  sum(1 for s in sections if s.get("size", 0) == 0),
                  sum(1 for s in sections if s.get("name", "") == ""),
                  sum(1 for s in sections if "MEM_READ" in s.get("props", [])
                      and "MEM_EXECUTE" in s.get("props", [])),
                  sum(1 for s in sections if "MEM_WRITE" in s.get("props", []))]
    _hash_into(v, o + 5, 50, [(s.get("name", ""), s.get("size", 0)) for s in sections])
    _hash_into(v, o + 55, 50, [(s.get("name", ""), s.get("entropy", 0)) for s in sections])
    _hash_into(v, o + 105, 50, [(s.get("name", ""), s.get("vsize", 0)) for s in sections])
    entry = sec.get("entry", "")
    _hash_into(v, o + 155, 50, _strs([entry]))
    entry_props = next((s.get("props", []) for s in sections if s.get("name") == entry), [])
    _hash_into(v, o + 205, 50, _strs(entry_props))
    o += 255
    # imports
    imp = r.get("imports", {}) or {}
    _hash_into(v, o, 256, _strs({lib.lower() for lib in imp}))
    _hash_into(v, o + 256, 1024, _strs([f"{lib.lower()}:{fn}" for lib, fns in imp.items() for fn in fns]))
    o += 1280
    # exports
    _hash_into(v, o, 128, _strs(r.get("exports", []) or []))
    o += 128
    # data directories
    dds = r.get("datadirectories", []) or []
    for i in range(min(15, len(dds))):
        v[o + 2 * i] = dds[i].get("size", 0)
        v[o + 2 * i + 1] = dds[i].get("virtual_address", 0)
    return v
