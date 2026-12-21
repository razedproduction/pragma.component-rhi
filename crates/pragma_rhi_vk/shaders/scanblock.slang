// Inclusive prefix sum (wrapping) inside each 256-word block; block totals to sums.
struct Params { uint n; uint pad0; uint pad1; uint pad2; };
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> data;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> sums;
[[vk::binding(2, 0)]] ConstantBuffer<Params> params;
groupshared uint shared[256];
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    uint count;
    uint stride;
    data.GetDimensions(count, stride);
    uint i = id.x;
    uint l = lane.x;
    bool live = i < params.n && i < count;
    shared[l] = live ? data[i] : 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint offset = 1u; offset < 256u; offset <<= 1u)
    {
        uint add = l >= offset ? shared[l - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        shared[l] = shared[l] + add;
        GroupMemoryBarrierWithGroupSync();
    }
    if (live)
        data[i] = shared[l];
    uint blocks;
    sums.GetDimensions(blocks, stride);
    if (l == 255u && group.x < blocks)
        sums[group.x] = shared[255];
}
