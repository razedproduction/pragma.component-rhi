// Test shader: resources in sets 0 and 2, with nothing in the set between them
// (tests/empty_groups.rs).
struct Value { uint4 value; };
[[vk::binding(0, 0)]] ConstantBuffer<Value> first;
[[vk::binding(0, 2)]] ConstantBuffer<Value> last;
[[vk::binding(1, 2)]] RWStructuredBuffer<uint> result;

[shader("compute")]
[numthreads(1, 1, 1)]
void add()
{
    result[0] = first.value.x + last.value.x;
}

[shader("vertex")]
float4 cover(uint index : SV_VulkanVertexID) : SV_Position
{
    float2 corner = float2((index << 1) & 2, index & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 mix_sets() : SV_Target
{
    return float4(float(first.value.x) / 255.0, float(last.value.x) / 255.0, 0.0, 1.0);
}
