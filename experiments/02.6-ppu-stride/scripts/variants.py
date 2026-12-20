"""Derive runtime-stride versions from the archived V3/V4 kernels."""

import sys
from pathlib import Path


def variants(source):
    start = source.index('extern "C" __global__ void reg4(')
    text = source[start:]
    # Only input addressing and WMMA leading dimensions change. Output stays packed.
    for old, new, count in [
        ("void reg4(", "void padded_reg4(", 1),
        ("void tensor16(", "void padded_tensor16(", 1),
        ("int n, int k)", "int n, int k, int lda, int ldb)", 2),
        ("a[(r+y+16*i)*k+t+x]", "a[(r+y+16*i)*lda+t+x]", 1),
        ("b[(t+y)*n+s+x+16*i]", "b[(t+y)*ldb+s+x+16*i]", 1),
        ("a+row*k+t,k", "a+row*lda+t,lda", 1),
        ("b+t*n+col,n", "b+t*ldb+col,ldb", 1),
    ]:
        if text.count(old) != count:
            raise ValueError(f"Inspect upstream change near {old}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    print(variants(Path(sys.argv[1]).read_text()), end="")
