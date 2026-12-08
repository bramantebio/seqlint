"""Pure-Python/NumPy suffix array, Kasai LCP array, and LPF-based LZ76/LZ77 factor counts."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def build_suffix_array(seq: str) -> npt.NDArray[np.int32]:
    """Build the suffix array for ``seq`` using O(n log^2 n) comparison-based prefix doubling."""
    n = len(seq)
    if n == 0:
        return np.array([], dtype=np.int32)
    if n == 1:
        return np.array([0], dtype=np.int32)

    rank = [ord(c) for c in seq]
    sa = list(range(n))
    tmp = [0] * n
    k = 1
    while k < n:
        key_base = max(rank) + 2
        keys = [rank[i] * key_base + (rank[i + k] + 1 if i + k < n else 0) for i in range(n)]
        sa.sort(key=keys.__getitem__)
        tmp[sa[0]] = 0
        for idx in range(1, n):
            prev, curr = sa[idx - 1], sa[idx]
            tmp[curr] = tmp[prev] + (1 if keys[curr] != keys[prev] else 0)
        rank, tmp = tmp, rank
        if rank[sa[-1]] == n - 1:
            break
        k <<= 1

    return np.array(sa, dtype=np.int32)


def build_lcp_array(seq: str, sa: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
    """Build the longest common prefix (LCP) array using Kasai's O(n) algorithm.

    ``lcp[r]`` is the length of the longest common prefix between ``seq[sa[r]:]``
    and ``seq[sa[r + 1]:]`` for ``0 <= r < n - 1``, with ``lcp[n - 1] == 0``.
    """
    n = len(seq)
    if n == 0:
        return np.array([], dtype=np.int32)

    sa_list: list[int] = sa.tolist()
    rank = [0] * n
    for r, pos in enumerate(sa_list):
        rank[pos] = r

    lcp = [0] * n
    h = 0
    for i in range(n):
        r = rank[i]
        if r < n - 1:
            j = sa_list[r + 1]
            while i + h < n and j + h < n and seq[i + h] == seq[j + h]:
                h += 1
            lcp[r] = h
            if h > 0:
                h -= 1

    return np.array(lcp, dtype=np.int32)


def _build_lpf_array(seq: str) -> list[int]:
    """Compute the Crochemore & Ilie (2008) Longest Previous Factor (LPF) array.

    ``lpf[i]`` is the length of the longest substring starting at position ``i``
    that also occurs starting at some earlier position ``j < i`` (overlapping
    copies allowed). Runs in O(n) given SA/LCP, or O(n log^2 n) end-to-end.
    """
    n = len(seq)
    sa = build_suffix_array(seq)
    sa_list: list[int] = sa.tolist()
    lcp_list: list[int] = build_lcp_array(seq, sa).tolist()

    lpf = [0] * n
    # Forward monotonic stack pass: nearest earlier position with smaller SA rank
    stack: list[tuple[int, int]] = []
    for r in range(n):
        pos = sa_list[r]
        cur_lcp = lcp_list[r - 1] if r > 0 else 0
        while stack and stack[-1][0] > pos:
            _, prev_lcp = stack.pop()
            if prev_lcp < cur_lcp:
                cur_lcp = prev_lcp
        if stack:
            lpf[pos] = cur_lcp
        stack.append((pos, cur_lcp))

    # Backward monotonic stack pass: nearest earlier position with larger SA rank
    stack.clear()
    for r in range(n - 1, -1, -1):
        pos = sa_list[r]
        cur_lcp = lcp_list[r] if r < n - 1 else 0
        while stack and stack[-1][0] > pos:
            _, prev_lcp = stack.pop()
            if prev_lcp < cur_lcp:
                cur_lcp = prev_lcp
        if stack and cur_lcp > lpf[pos]:
            lpf[pos] = cur_lcp
        stack.append((pos, cur_lcp))

    return lpf


def lempel_ziv_factor_count(seq: str) -> int:
    """Compute exact Lempel-Ziv 1976 (LZ76) exhaustive factor count via the LPF array.

    Each factor extends by ``lpf[i] + 1`` (longest previous match plus one novel
    trailing symbol). Runs in O(n log^2 n) overall due to comparison-based
    prefix-doubling suffix-array construction (O(n) given SA and LCP).
    """
    n = len(seq)
    if n == 0:
        return 0
    if n == 1:
        return 1

    lpf = _build_lpf_array(seq)
    factors = 0
    i = 0
    while i < n:
        factors += 1
        i += lpf[i] + 1
    return factors


def lz77_factor_count(seq: str) -> int:
    """Compute greedy LZ77 (s-factorization) factor count via the LPF array.

    At each position ``i``, the next factor is either the longest substring
    starting at ``i`` that occurs starting at some earlier position ``j < i``
    (overlapping copies allowed, length ``lpf[i]``), or the single novel symbol
    ``seq[i]`` when ``lpf[i] == 0``. Runs in O(n log^2 n) overall (O(n) given
    SA and LCP).
    """
    n = len(seq)
    if n == 0:
        return 0
    if n == 1:
        return 1

    lpf = _build_lpf_array(seq)
    factors = 0
    i = 0
    while i < n:
        factors += 1
        i += lpf[i] if lpf[i] > 0 else 1
    return factors
