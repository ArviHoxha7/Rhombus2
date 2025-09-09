import numpy as np
from rhombus_py.he_context import HEContext, Ciphertext
from rhombus_py.pack import pack_rlwes, pack_rlwes_direct

def make_cts(ctx, m, seed=0):
    rng = np.random.default_rng(seed)
    return [Ciphertext(rng.standard_normal(ctx.nslots).tolist()) for _ in range(m)]

def test_pack_matches_direct_small():
    for nslots in [256, 512, 1024]:
        ctx = HEContext(nslots=nslots)
        for m in [2, 4, 8]:
            for h in [0, 1, 2, 3]:
                if (m << h) > nslots:
                    continue
                cts = make_cts(ctx, m, seed=42 + m + h)
                got = pack_rlwes(ctx, cts, h)
                ref = pack_rlwes_direct(ctx, cts, h)
                assert np.allclose(got.data, ref.data, atol=1e-9)

