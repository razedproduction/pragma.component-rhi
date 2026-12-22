// Sum of n words (wrapping) per 256-word block. Reviewed for V5a (DECISIONS #53).
struct Params { uint n; uint pad0; uint pad1; uint pad2; };
[[vk::binding(0, 0)]] StructuredBuffer<uint> input;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> partials;
[[vk::binding(2, 0)]] ConstantBuffer<Params> params;
groupshared uint shared[256];
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    uint count;
    uint stride;
    input.GetDimensions(count, stride);
    uint i = id.x;
    uint l = lane.x;
    shared[l] = (i < params.n && i < count) ? input[i] : 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (l < s)
            shared[l] = shared[l] + shared[l + s];
        GroupMemoryBarrierWithGroupSync();
    }
    uint blocks;
    partials.GetDimensions(blocks, stride);
    if (l == 0u && group.x < blocks)
        partials[group.x] = shared[0];
}
