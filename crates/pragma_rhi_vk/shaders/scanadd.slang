// Adds the inclusive total of all earlier blocks to every word of a 256-word block.
struct Params { uint n; uint pad0; uint pad1; uint pad2; };
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> data;
[[vk::binding(1, 0)]] StructuredBuffer<uint> sums;
[[vk::binding(2, 0)]] ConstantBuffer<Params> params;
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID)
{
    uint count;
    uint blocks;
    uint stride;
    data.GetDimensions(count, stride);
    sums.GetDimensions(blocks, stride);
    uint i = id.x;
    if (group.x > 0u && group.x <= blocks && i < params.n && i < count)
        data[i] = data[i] + sums[group.x - 1u];
}
