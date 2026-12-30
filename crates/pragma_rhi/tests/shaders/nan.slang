// Comparisons of floats, whose result for a NaN is defined: `!=` is true, and so is the negation of
// every other one. The operands come from a buffer, so that no compiler folds them.
[[vk::binding(0, 0)]] StructuredBuffer<float2> input;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output;

[shader("compute")]
[numthreads(1, 1, 1)]
void nan(uint3 id : SV_DispatchThreadID)
{
    float a = input[id.x].x, b = input[id.x].y;
    uint bits = 0;
    bits |= a != b ? 1u : 0u;
    bits |= a == b ? 2u : 0u;
    bits |= a < b ? 4u : 0u;
    bits |= a > b ? 8u : 0u;
    bits |= a <= b ? 16u : 0u;
    bits |= a >= b ? 32u : 0u;
    bits |= !(a < b) ? 64u : 0u;
    bits |= !(a > b) ? 128u : 0u;
    bits |= !(a <= b) ? 256u : 0u;
    bits |= !(a >= b) ? 512u : 0u;
    // Each component on its own.
    bool3 parts = float3(a, 1.0, b) != float3(b, 1.0, a);
    bits |= parts.x ? 1024u : 0u;
    bits |= parts.y ? 2048u : 0u;
    bits |= any(float2(a, b) != input[id.x].yx) ? 4096u : 0u;
    bits |= any(select(float2(a, 0.0) != float2(b, 0.0), float2(1.0), float2(0.0)) == float2(1.0)) ? 8192u : 0u;
    // The end of a loop: it turns eight times if they differ.
    uint turns = 0;
    while (a != b && turns < 8u)
        ++turns;
    bits |= turns << 16;
    output[id.x] = bits;
}
