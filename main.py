import os

# Precomputed 256-byte translation tables for O(N) C-speed bitmask creation
_T01 = bytearray(b"0" * 256)
_T01[46] = 49  # '.' -> '1'
_T01[83] = 49  # 'S' -> '1'
_T01[69] = 49  # 'E' -> '1'
_TRANS_OPEN = bytes(_T01)

_TDOT = bytearray(b"0" * 256)
_TDOT[46] = 49  # only unvisited '.' -> '1'
_TRANS_DOT = bytes(_TDOT)


def solve_batch(data: bytes) -> bytes:
    if not data:
        return b""
    if b"\r" in data:
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")

    n_len = len(data)
    pos = data.find(b"\n")
    if pos == -1:
        return b""
    t = int(data[:pos])
    pos += 1

    out = []
    out_app = out.append
    trans_open = _TRANS_OPEN
    trans_dot = _TRANS_DOT

    # Tuned thresholds from 2-round empirical benchmarks:
    # - Small grids (R*C <= 256): pure bipartite bit-parallel BFS (tiny 1-9 limb int)
    # - Medium/large grids: bidirectional flat BFS on padded bytearray with straight-corridor fast-step,
    #   dynamically handing off to windowed bipartite bit-parallel BFS once smaller frontier >= 12.
    switch_thresh = 12
    small_cut = 256
    step_rows = 8

    for _ in range(t):
        nl = data.find(b"\n", pos)
        sp = data.find(b" ", pos, nl)
        r = int(data[pos:sp])
        c = int(data[sp + 1 : nl])
        pos = nl + 1

        w = c + 1
        n_bits = r * w
        end = pos + n_bits
        if end > n_len:
            chunk = data[pos:] + b"\n"
        else:
            chunk = data[pos:end]
        pos = end

        s_idx = chunk.index(83)  # 'S'
        e_idx = chunk.index(69)  # 'E'
        sr, sc = divmod(s_idx, w)
        er, ec = divmod(e_idx, w)
        md = abs(sr - er) + abs(sc - ec)

        # O(1) fast paths: adjacent S/E or wall-free grid
        if md == 1 or 35 not in chunk:
            out_app(str(md))
            continue

        # Small maze fast path: direct bipartite bit-parallel BFS (no bytearray allocation)
        if r * c <= small_cut:
            open_mask = int(chunk.translate(trans_open), 2)
            f = 1 << (n_bits - 1 - s_idx)
            e_bit = 1 << (n_bits - 1 - e_idx)
            prev = 0
            step = 0
            while f:
                step += 1
                nxt = ((f << 1) | (f >> 1) | (f << w) | (f >> w)) & open_mask
                if nxt & e_bit:
                    out_app(str(step))
                    break
                nxt ^= nxt & prev
                prev, f = f, nxt
            else:
                out_app("-1")
            continue

        # O(1) boxed-in S or E check before allocating padded bytearray
        if (
            (sc == 0 or chunk[s_idx - 1] == 35)
            and (sc + 1 == c or chunk[s_idx + 1] == 35)
            and (sr == 0 or chunk[s_idx - w] == 35)
            and (sr + 1 == r or chunk[s_idx + w] == 35)
        ) or (
            (ec == 0 or chunk[e_idx - 1] == 35)
            and (ec + 1 == c or chunk[e_idx + 1] == 35)
            and (er == 0 or chunk[e_idx - w] == 35)
            and (er + 1 == r or chunk[e_idx + w] == 35)
        ):
            out_app("-1")
            continue

        # Padded flat grid: pad=0, '\n'=10, '#'=35, side1=45, '.'=46, side2=47
        g = bytearray(n_bits + 2 * w)
        g[w : w + n_bits] = chunk

        s = s_idx + w
        e = e_idx + w
        g[s] = 45
        g[e] = 47
        q1 = [s]
        q2 = [e]
        m1 = 45
        m2 = 47
        step = 0
        found = -1

        while q1 and q2:
            lq1 = len(q1)
            lq2 = len(q2)
            if lq1 > lq2:
                q1, q2 = q2, q1
                m1, m2 = m2, m1
                lq1, lq2 = lq2, lq1

            if lq1 >= switch_thresh:
                # Seamless handoff to windowed bipartite bidirectional bit-parallel BFS
                base = n_bits - 1 + w
                open_rem = int(g[w : w + n_bits].translate(trans_dot), 2)

                f1 = 0
                min_b1 = n_bits
                for u in q1:
                    b = base - u
                    f1 |= 1 << b
                    if b < min_b1:
                        min_b1 = b

                f2 = 0
                min_b2 = n_bits
                for u in q2:
                    b = base - u
                    f2 |= 1 << b
                    if b < min_b2:
                        min_b2 = b

                step_bits = step_rows * w
                row_mask = (1 << w) - 1

                sh1 = (min_b1 // w - step_rows) * w
                if sh1 < 0:
                    sh1 = 0
                om1 = open_rem >> sh1
                f1 >>= sh1
                p1 = 0

                sh2 = (min_b2 // w - step_rows) * w
                if sh2 < 0:
                    sh2 = 0
                om2 = open_rem >> sh2
                f2 >>= sh2
                p2 = 0

                # Before step == md - 1, f1 and f2 cannot meet (skip intersection test)
                pre = md - 1 - step
                while pre >= 2:
                    if sh1 and (f1 & row_mask):
                        drop = step_bits if sh1 >= step_bits else sh1
                        sh1 -= drop
                        om1 = open_rem >> sh1
                        f1 <<= drop
                        p1 <<= drop
                    nxt = ((f1 << 1) | (f1 >> 1) | (f1 << w) | (f1 >> w)) & om1
                    nxt ^= nxt & p1
                    if not nxt:
                        break
                    p1, f1 = f1, nxt

                    if sh2 and (f2 & row_mask):
                        drop = step_bits if sh2 >= step_bits else sh2
                        sh2 -= drop
                        om2 = open_rem >> sh2
                        f2 <<= drop
                        p2 <<= drop
                    nxt = ((f2 << 1) | (f2 >> 1) | (f2 << w) | (f2 >> w)) & om2
                    nxt ^= nxt & p2
                    if not nxt:
                        break
                    p2, f2 = f2, nxt
                    pre -= 2
                    step += 2
                else:
                    if pre == 1:
                        if sh1 and (f1 & row_mask):
                            drop = step_bits if sh1 >= step_bits else sh1
                            sh1 -= drop
                            om1 = open_rem >> sh1
                            f1 <<= drop
                            p1 <<= drop
                        nxt = ((f1 << 1) | (f1 >> 1) | (f1 << w) | (f1 >> w)) & om1
                        nxt ^= nxt & p1
                        if not nxt:
                            break
                        p1, f1 = f1, nxt
                        step += 1
                        f1, f2 = f2, f1
                        p1, p2 = p2, p1
                        sh1, sh2 = sh2, sh1
                        om1, om2 = om2, om1

                    while True:
                        step += 1
                        if sh1 and (f1 & row_mask):
                            drop = step_bits if sh1 >= step_bits else sh1
                            sh1 -= drop
                            om1 = open_rem >> sh1
                            f1 <<= drop
                            p1 <<= drop
                        nxt_raw = (f1 << 1) | (f1 >> 1) | (f1 << w) | (f1 >> w)
                        if sh1 == sh2:
                            if nxt_raw & f2:
                                found = step
                                break
                        elif sh1 > sh2:
                            if nxt_raw & (f2 >> (sh1 - sh2)):
                                found = step
                                break
                        else:
                            if (nxt_raw >> (sh2 - sh1)) & f2:
                                found = step
                                break
                        nxt = nxt_raw & om1
                        nxt ^= nxt & p1
                        if not nxt:
                            break
                        p1, f1 = f1, nxt

                        step += 1
                        if sh2 and (f2 & row_mask):
                            drop = step_bits if sh2 >= step_bits else sh2
                            sh2 -= drop
                            om2 = open_rem >> sh2
                            f2 <<= drop
                            p2 <<= drop
                        nxt_raw = (f2 << 1) | (f2 >> 1) | (f2 << w) | (f2 >> w)
                        if sh1 == sh2:
                            if nxt_raw & f1:
                                found = step
                                break
                        elif sh2 > sh1:
                            if nxt_raw & (f1 >> (sh2 - sh1)):
                                found = step
                                break
                        else:
                            if (nxt_raw >> (sh1 - sh2)) & f1:
                                found = step
                                break
                        nxt = nxt_raw & om2
                        nxt ^= nxt & p2
                        if not nxt:
                            break
                        p2, f2 = f2, nxt
                break

            if lq1 == 1:
                # 1-cell corridor fast-stepping without list allocations
                u = q1[0]
                d = 0
                while True:
                    if d:
                        v = u + d
                        if g[v] == 46:
                            if d == 1 or d == -1:
                                if g[u + w] <= 35 and g[u - w] <= 35:
                                    step += 1
                                    g[v] = m1
                                    u = v
                                    continue
                            else:
                                if g[u + 1] <= 35 and g[u - 1] <= 35:
                                    step += 1
                                    g[v] = m1
                                    u = v
                                    continue

                    step += 1
                    n_next = 0
                    next_u = 0

                    v = u + 1
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = m1
                            next_u = v
                            n_next = 1
                        elif val == m2:
                            found = step
                            break

                    v = u - 1
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = m1
                            if n_next == 0:
                                next_u = v
                                n_next = 1
                            else:
                                nq = [next_u, v]
                                n_next = 2
                        elif val == m2:
                            found = step
                            break

                    v = u + w
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = m1
                            if n_next == 0:
                                next_u = v
                                n_next = 1
                            elif n_next == 1:
                                nq = [next_u, v]
                                n_next = 2
                            else:
                                nq.append(v)
                        elif val == m2:
                            found = step
                            break

                    v = u - w
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = m1
                            if n_next == 0:
                                next_u = v
                                n_next = 1
                            elif n_next == 1:
                                nq = [next_u, v]
                                n_next = 2
                            else:
                                nq.append(v)
                        elif val == m2:
                            found = step
                            break

                    if n_next == 1:
                        d = next_u - u
                        u = next_u
                        continue
                    elif n_next == 0:
                        q1 = []
                    else:
                        q1 = nq
                    break
                if found != -1:
                    break
                continue

            step += 1
            nq = []
            nq_app = nq.append
            if m1 == 45:
                # Side 1: m1=45, '.'=46, m2=47 -> single check val > 45 skips walls, border, and self
                for u in q1:
                    v = u + 1
                    val = g[v]
                    if val > 45:
                        if val == 46:
                            g[v] = 45
                            nq_app(v)
                        else:
                            found = step
                            break
                    v = u - 1
                    val = g[v]
                    if val > 45:
                        if val == 46:
                            g[v] = 45
                            nq_app(v)
                        else:
                            found = step
                            break
                    v = u + w
                    val = g[v]
                    if val > 45:
                        if val == 46:
                            g[v] = 45
                            nq_app(v)
                        else:
                            found = step
                            break
                    v = u - w
                    val = g[v]
                    if val > 45:
                        if val == 46:
                            g[v] = 45
                            nq_app(v)
                        else:
                            found = step
                            break
            else:
                for u in q1:
                    v = u + 1
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = 47
                            nq_app(v)
                        elif val == 45:
                            found = step
                            break
                    v = u - 1
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = 47
                            nq_app(v)
                        elif val == 45:
                            found = step
                            break
                    v = u + w
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = 47
                            nq_app(v)
                        elif val == 45:
                            found = step
                            break
                    v = u - w
                    val = g[v]
                    if val > 35:
                        if val == 46:
                            g[v] = 47
                            nq_app(v)
                        elif val == 45:
                            found = step
                            break
            if found != -1:
                break
            q1 = nq

        out_app(str(found))

    return ("\n".join(out) + "\n").encode("ascii")


def main() -> None:
    inp_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    if os.path.isdir(inp_dir):
        names = [n for n in os.listdir(inp_dir) if n.endswith(".in")]
        if names:
            os.makedirs(out_dir, exist_ok=True)
            for name in names:
                with open(os.path.join(inp_dir, name), "rb") as f:
                    data = f.read()
                res = solve_batch(data)
                with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
                    f.write(res)
            return

    import sys

    data = sys.stdin.buffer.read()
    if data:
        sys.stdout.buffer.write(solve_batch(data))


if __name__ == "__main__":
    main()
