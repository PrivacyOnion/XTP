// Scatters short dirty word runs into a copy on the card: `SCATTER_PASS` in
// shadow.rs.

#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Head : register(b0) {
    uint first;
    uint count;
};
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2((first + id.x) * 8u);
    card.Store(p.x, p.y);
}
