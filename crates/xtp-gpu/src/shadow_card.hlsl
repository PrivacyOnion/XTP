// The card's passes over title buffer copies in its memory: `CARD_PASS` in
// shadow.rs, which documents its four ways.

#define RS "RootConstants(num32BitConstants=3, b0), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Way : register(b0) {
    uint mode;
    uint first;  // the dispatch's first record (mode 3: the mark's word)
    uint size;   // the copy's bytes on the card (mode 3: the ticket)
};
RWByteAddressBuffer card : register(u0);
RWByteAddressBuffer after : register(u1);
RWByteAddressBuffer records : register(u2);
groupshared uint4 lanes[256];
groupshared uint changed;

uint4 mix(uint4 s) {
    s *= uint4(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu);
    s ^= s >> 15;
    s.x += s.w;
    s.y += s.x;
    s.z += s.y;
    s.w += s.z;
    return s;
}

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    if (mode == 3u) {
        if (group.x == 0u && t == 0u) after.Store(first * 4u, size);
        return;
    }
    uint at = (first + group.x) * 32u;
    uint lo = records.Load(at) & ~15u;
    uint hi = min((records.Load(at + 4u) + 15u) & ~15u, size);
    if (mode != 2u) {
        uint4 h = uint4(t, t ^ 0x6A09E667u, 0xBB67AE85u - t, 0x3C6EF372u);
        for (uint b = lo + t * 16u; b < hi; b += 4096u) {
            h = mix(h ^ card.Load4(b));
        }
        lanes[t] = mix(h);
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint n = 128u; n > 0u; n >>= 1u) {
            if (t < n) {
                lanes[t] ^= lanes[t + n];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        uint4 sum = lanes[0];
        if (mode == 0u) {
            if (t == 0u) records.Store4(at + 16u, sum);
            return;
        }
        if (t == 0u) {
            changed = any(sum != records.Load4(at + 16u)) ? 1u : 0u;
            records.Store(at + 8u, changed);
        }
        GroupMemoryBarrierWithGroupSync();
        if (changed == 0u) return;
    }
    for (uint c = lo + t * 16u; c < hi; c += 4096u) {
        after.Store4(c, card.Load4(c));
    }
}
