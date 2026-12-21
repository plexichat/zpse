#ifndef ZPSE_TX_H
#define ZPSE_TX_H

/* One-shot whole-block transforms (verified standalone modules) glued into
 * the block codec. IDs 12..14 are length-preserving pre-transforms: the
 * encoder applies the forward map once, the ordinary block ladder encodes
 * the transformed bytes as an identity-shape block, and the decoder applies
 * the inverse once after the envelope has been decoded and checked.
 *
 * The encoder's forward map and its selection arms were measurement scaffolding
 * and had no caller left; only the inverse and the 16-bit probe the whole-frame
 * decision uses are live. */

#include <stdint.h>

/* The whole-frame decision's arm: 1 = MRD's existing 16-bit delta gate. */
#ifndef ZPSE_TX_SIGNAL
#define ZPSE_TX_SIGNAL 1
#endif

/* Cheap O(1) content probe for that decision: 256 evenly spaced adjacent
 * 16-bit deltas after a fixed header skip. Mirrors MRD's gate shape without
 * its 8 K-sample pass. */
int zpse_tx_mr_probe(const uint8_t *in, uint32_t n);

/* Inverse. Returns 1 on success, 0 when the transform cannot be applied to
 * this n (e.g. a bitshuffle tail that would change the length).
 * `dst` must hold at least n bytes. */
int zpse_tx_inverse(int tid, const uint8_t *src, uint32_t n, uint8_t *dst);

#endif /* ZPSE_TX_H */
