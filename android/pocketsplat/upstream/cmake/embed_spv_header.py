#!/usr/bin/env python3
"""Embed a compiled SPIR-V binary as a C++ uint32_t array header matching glslangValidator --vn."""
import struct
import sys

if len(sys.argv) != 4:
    sys.exit("Usage: embed_spv_header.py <in.spv> <out.spv.h> <symbol>")

in_path, out_path, sym = sys.argv[1], sys.argv[2], sys.argv[3]
data = open(in_path, "rb").read()
if len(data) == 0 or len(data) % 4 != 0:
    sys.exit(f"Invalid SPIR-V size {len(data)} for {in_path}")

words = struct.unpack(f"<{len(data) // 4}I", data)
with open(out_path, "w", encoding="ascii") as out:
    out.write("#pragma once\n#include <cstdint>\n\n")
    out.write(f"static constexpr std::uint32_t {sym}[] = {{\n")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i + 8])
        out.write(f"    {chunk},\n")
    out.write("};\n")
