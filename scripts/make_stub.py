#!/usr/bin/env python3
"""Generate a KataGo split-export stub (.bin.gz) from a full official model.

    python scripts/make_stub.py official.bin.gz out_stub.bin.gz

The engine's accelerator backends (.tflite / .dlc) need a sidecar .bin.gz that
carries ONLY the descriptor + head weights -- the trunk lives in the sibling
accelerator file. A real-weights .bin.gz would make hybridbackend dispatch to
the Eigen CPU backend instead (real weights win over siblings), so you cannot
point the engine at the official file directly.

Layout of a KataGo model file (line-based text interleaved with binary float
blocks, gzip-compressed):

    <header>            name / version / in-channels / global-channels /
                        "trunk" / num-blocks / 5 trunk dims
    conv1 ...           trunk conv blocks          <-- the ~93MB bulk, dropped
    ginputw             global-input weights       <-- kept (trunk norm stats
    ... trunk blocks ...                              the CPU head needs)
    trunk/norm ...      trunk norm stats           <-- kept, from here to EOF
    trunk/actv
    policyhead ...      head weights               <-- kept
    valuehead ...

So the stub = rebuilt header (version rewritten to 10008, the sidecar format
the engine's descriptor recovery expects) + the ginputw block + the file's
tail starting at "trunk/norm".

Verified: for the official g170-b20c256x2 file this reproduces BadukAI's own
shipped stub -- decompressed bytes are identical to files/app/20b.bin.gz.
"""
import gzip
import sys

SIDECAR_VERSION = "10008"   # BadukAI-sidecar version token the engine accepts


def read_lines(raw, pos, n):
    """Return (list_of_decoded_lines, new_pos) reading n newline-terminated lines."""
    out = []
    for _ in range(n):
        nl = raw.find(b"\n", pos)
        if nl < 0:
            raise ValueError("unexpected EOF at offset %d" % pos)
        out.append(raw[pos:nl].decode("ascii"))
        pos = nl + 1
    return out, pos


def make_stub(src_path, dst_path):
    with gzip.open(src_path, "rb") as f:
        raw = f.read()

    # ---- header: name, version, inCh, globalCh, then scan to the "trunk" line
    # (v13+ inserts post-process multipliers and v15+ meta fields before it,
    # so don't assume fixed line numbers).
    pos = 0
    lines, pos = read_lines(raw, pos, 4)
    name, version_s, in_ch, glob_ch = lines
    trunk_at = raw.find(b"\ntrunk\n", pos - 1)
    if trunk_at < 0:
        raise ValueError("no 'trunk' marker after the header")
    after_trunk, _ = read_lines(raw, trunk_at + len(b"\ntrunk\n"), 6)
    # after_trunk = [numBlocks, d0, d1, d2, d3, d4]
    num_blocks = after_trunk[0]
    dims = after_trunk[1:6]
    if len(dims) != 5 or not all(d.lstrip("-").isdigit() for d in dims):
        raise ValueError("unexpected trunk dims: %r" % after_trunk)

    header = "%s\n%s\n%s\n%s\ntrunk\n%s\n%s\n" % (
        name, SIDECAR_VERSION, in_ch, glob_ch, num_blocks, "\n".join(dims))

    # ---- head start: the ginputw block (standard) or the norm marker (nbt).
    # nbt files (b18/b28, version 14) have no ginputw at all -- the trunk
    # projects the global features itself and the CPU head never uses it
    # (gEmbedInputIdx is -1) -- and their trunk/norm is called
    # model.norm_trunkfinal, sitting after the trunk blocks instead of before
    # them. Take whichever marker comes first.
    search_from = trunk_at + len(b"\ntrunk\n")
    g_off = raw.find(b"\nginputw\n", search_from)
    t_off = raw.find(b"\ntrunk/norm\n", search_from)
    if t_off < 0:
        t_off = raw.find(b"\nmodel.norm_trunkfinal\n", search_from)
    if t_off < 0:
        raise ValueError("no trunk/norm (or nbt norm_trunkfinal) marker found")
    have_g = g_off >= 0 and g_off < t_off
    ginputw_block = b""
    ic = oc = 0
    if have_g:
        g_off += 1                            # point at 'g' of ginputw
        g_lines, g_pos = read_lines(raw, g_off, 3)
        if g_lines[0] != "ginputw":
            raise ValueError("ginputw parse mismatch: %r" % g_lines[0])
        ic, oc = int(g_lines[1]), int(g_lines[2])
        if raw[g_pos:g_pos + 5] == b"@BIN@":
            # version >= 10: "@BIN@" + ic*oc little-endian float32 + "\n"
            floats_bytes = ic * oc * 4
            g_end = g_pos + 5 + floats_bytes
            if raw[g_end:g_end + 1] != b"\n":
                raise ValueError("expected '\\n' after ginputw floats at %d" % g_end)
            g_end += 1
        else:
            # version 8 (b10/b15 ...): the weights are plain space-separated text
            # floats, no @BIN@ marker, wrapped across lines (oc values per line).
            want = ic * oc
            vals = []
            pos2 = g_pos
            while len(vals) < want:
                nl = raw.find(b"\n", pos2)
                if nl < 0:
                    raise ValueError("unterminated ginputw text block at %d" % pos2)
                vals.extend(raw[pos2:nl].split())
                pos2 = nl + 1
            if len(vals) != want:
                raise ValueError("ginputw text block has %d values, expected %d"
                                 % (len(vals), want))
            g_end = pos2
        # sanity: the block must be followed by another layer name line
        nxt, _ = read_lines(raw, g_end, 1)
        if not nxt[0] or not nxt[0][0].isalpha():
            raise ValueError("ginputw block end does not land on a layer name: %r" % nxt[0])
        ginputw_block = raw[g_off:g_end]

    # ---- tail: from the norm marker to EOF (norm + actv + heads)
    t_off += 1
    tail = raw[t_off:]
    if not (tail.startswith(b"trunk/norm\n") or tail.startswith(b"model.norm_trunkfinal\n")):
        raise ValueError("tail does not start at a norm marker: %r" % tail[:40])

    out = header.encode("ascii") + ginputw_block + tail
    with gzip.GzipFile(dst_path, "wb", compresslevel=6, mtime=0) as f:
        f.write(out)

    print("wrote %s" % dst_path)
    print("  header   %6d B (version %s -> %s, was %s)" %
          (len(header), version_s, SIDECAR_VERSION, version_s))
    print("  ginputw  %6d B (%d x %d floats)" % (len(ginputw_block), ic, oc))
    print("  tail     %6d B (trunk/norm -> EOF)" % len(tail))
    print("  total    %6d B decompressed" % len(out))
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    make_stub(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()