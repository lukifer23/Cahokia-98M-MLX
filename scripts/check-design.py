"""Check Cahokia II design arithmetic without loading MLX or campaign state."""

from fractions import Fraction

WIDTH, KV, VOCAB = 768, 192, 16_384
STEM = "CSCGS"  # first five positions
SHARED = "DG"
TAIL = "SCGCG"
PARAMETERS = 97_536_768


def matrices(ffn):
    # All four sequence operators have the same projection sizes.
    return 2 * WIDTH**2 + 2 * WIDTH * KV + 3 * WIDTH * ffn


def main():
    tied = WIDTH * VOCAB
    outer = (len(STEM) + len(TAIL)) * matrices(2432)
    recurrent = len(SHARED) * matrices(2304)
    # A convolution replaces the 64 x 12 gate with four taps per channel.
    assert 4 * KV == 64 * 12 == 2 * 32 * 12 == WIDTH
    small = 12 * (WIDTH + WIDTH) + WIDTH  # mixer, FFN scales and final norm
    slots = 8
    writer = slots * (8 + 2 * (32 + slots))
    extra = WIDTH * (writer + 48 + 15 + 1)
    total = tied + outer + recurrent + small + extra
    if total != PARAMETERS:
        raise ValueError(f"parameter discrepancy: {total - PARAMETERS:+,}")
    print(f"{tied=:,} {outer=:,} {recurrent=:,} {small=:,} {extra=:,} {total=:,}")

    mib = 2**20
    for depth in (1, 2, 3):
        layout = STEM + SHARED * depth + TAIL
        # Batch one, BF16. Count ring capacity, not just valid history.
        state = {"G": 2 * KV * 8192 * 2, "S": 2 * KV * 256 * 2, "C": 3 * KV * 2, "D": 12 * 64**2 * 4}
        cache = sum(state[op] for op in layout)
        print(f"{layout}: {cache / mib:.4f} MiB")

    print(f"Delta state per pass: {state['D'] * 8192 / mib:.0f} MiB for every step, "
          f"{state['D'] * (8192 // 128) / mib:.0f} MiB for chunk boundaries")

    # One edge format. A BF16 scale and offset per group, even if one
    # of the four possible 2-bit codes is unused.
    assert all(width % 128 == 0 for width in (WIDTH, 2432, 2304))
    payload = outer * Fraction(9, 4) + (recurrent + tied) * Fraction(9, 2)
    payload += (small + extra) * 16
    print(f"BF16 {total * 2 / mib:.3f} MiB, packed payload {float(payload / (8 * mib)):.3f} MiB")

    seconds = 86 * 3600 - 119818.63793429502  # broad time left at the freeze
    for percent in (100, 85):
        rate = 3099 * percent / 100
        targets = rate * seconds
        print(f"{percent}% historical speed: {targets / 1e6:.2f}M, {targets / total:.3f} targets/parameter")


if __name__ == "__main__":
    main()
