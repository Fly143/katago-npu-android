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

SIDECAR_VERSION = "14"   # BadukAI-sidecar version token the engine accepts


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


def make_stub(src_path, dst_path, name_override=None):
    with gzip.open(src_path, "rb") as f:
        raw = f.read()

    # ---- header: name, version, inCh, globalCh, then scan to the "trunk" line
    # (v13+ inserts post-process multipliers and v15+ meta fields before it,
    # so don't assume fixed line numbers).
    pos = 0
    lines, pos = read_lines(raw, pos, 4)
    name, version_s, in_ch, glob_ch = lines
    # 官方发布包（如 aki65 release）里的第一行是完整名 `kata1-b10c128-...`，
    # 而 katagotraining.org 的 .txt.gz 第一行只有 `b10c128-...`。存根的第一行
    # 会被引擎当作模型名，为了和 `go/newfolder/3/` 的产物逐字节一致，
    # 用 --name 强制成完整名。
    if name_override:
        name = name_override
    trunk_at = raw.find(b"\ntrunk\n", pos - 1)
    if trunk_at < 0:
        raise ValueError("no 'trunk' marker after the header")
    after_trunk, _ = read_lines(raw, trunk_at + len(b"\ntrunk\n"), 6)
    # after_trunk = [numBlocks, d0, d1, d2, d3, d4]
    num_blocks = after_trunk[0]
    dims = after_trunk[1:6]
    if len(dims) != 5 or not all(d.lstrip("-").isdigit() for d in dims):
        raise ValueError("unexpected trunk dims: %r" % after_trunk)

    # version >= 13 需要 postProcessParams（7 个值，见 desc.cpp:2528）。
    # 用 KataGo 的默认值（ModelPostProcessParams 构造函数）。
    # version 用**原文件的 KataGo 版本**（不是 sidecar 的 10008）。
    # 引擎按 KataGo 版本解析：>=13 需要 postProcessParams，>=15 需要 metaEncoderVersion。
    orig_ver = raw.split(b"\n", 2)[1].decode("latin1").strip()
    try:
        vnum = int(orig_ver)
    except ValueError:
        vnum = 0
    # version 10008：主解析（desc.cpp）会失败（>=15 分支读 trunkNormKind），
    # 然后 litertbackend 回退到 SidecarDesc::readHeader（只读 4 个字段）。
    # 这是 BadukAI sidecar 的标准做法。
    orig_ver = "10008"
    vnum = 10008
    # version 10008（sidecar）：主解析失败 -> 回退 SidecarDesc（只读 4 字段）。
    # 写 postProcessParams 会让第 4 个字段变成 20.0，SidecarDesc 解析失败。
    pp = "20.0\n20.0\n20.0\n20.0\n40.0\n0.25\n30.0\n" if (vnum >= 13 and vnum < 10000) else ""
    # pp 已含结尾换行；空 pp 时不能多出一行
    mid = (pp + "trunk") if pp else "trunk"
    header = "%s\n%s\n%s\n%s\n%s\n%s\n%s\n" % (
        name, orig_ver, in_ch, glob_ch, mid, num_blocks, "\n".join(dims))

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
    # version < 10: desc.cpp 的 TrunkDesc 无条件解析 initialConv（conv1, 6 值 + 权重），
    # 所以 tail 必须从 conv1 开始（保留 initialConv），不能从 trunk/norm 开始。
    # version >= 10: 主解析跳过 initialConv，tail 从 trunk/norm 开始即可。
    # 用**新** version（10008）判断：sidecar 格式不含 conv1。
    _vnum = int(SIDECAR_VERSION)
    if _vnum < 10:
        c_off = raw.find(b"\nconv1\n", search_from)
        if c_off >= 0:
            t_off = c_off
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
    if not (tail.startswith(b"trunk/norm\n") or tail.startswith(b"model.norm_trunkfinal\n")
            or tail.startswith(b"conv1\n")):
        raise ValueError("tail does not start at a norm marker: %r" % tail[:40])

    # version < 10: ginputw 在 tail 里（conv1 -> blocks -> trunk/norm -> ginputw），
    # 不能重复拼接。
    if tail.startswith(b"conv1\n"):
        out = header.encode("ascii") + tail
    else:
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
    args = [a for a in sys.argv[1:] if not a.startswith("--name=")]
    name_override = None
    for a in sys.argv[1:]:
        if a.startswith("--name="):
            name_override = a.split("=", 1)[1]
    if len(args) != 2:
        print(__doc__)
        print("\n  --name=<full model name>  覆盖存根第一行的模型名")
        sys.exit(2)
    make_stub(args[0], args[1], name_override)


if __name__ == "__main__":
    main()