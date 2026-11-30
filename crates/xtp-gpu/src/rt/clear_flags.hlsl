// SPDX-License-Identifier: GPL-3.0-or-later

cbuffer Count : register(b0) { uint count; };
ByteAddressBuffer offsets : register(t0);
RWByteAddressBuffer built : register(u0);

[RootSignature("RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * (65535 * 64);
    if (i < count) {
        built.Store(offsets.Load(i * 4), 0);
    }
}
