// Test shader: every operation whose result SPIR-V leaves undefined for some operands. The
// operands come from a buffer, so that no compiler folds them.
struct In { uint a; uint b; float f; uint index; };
[[vk::binding(0, 0)]] StructuredBuffer<In> input;
static const uint RESULTS = 16;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output;
groupshared uint shared[4];

[shader("compute")]
[numthreads(1, 1, 1)]
void edge(uint3 id : SV_DispatchThreadID)
{
    In i = input[id.x];
    uint at = id.x * RESULTS;
    int a = int(i.a), b = int(i.b);
    output[at + 0] = i.a << i.b;
    output[at + 1] = i.a >> i.b;
    output[at + 2] = uint(a >> i.b);
    output[at + 3] = i.a / i.b;
    output[at + 4] = i.a % i.b;
    output[at + 5] = uint(a / b);
    output[at + 6] = uint(a % b);
    output[at + 7] = uint(int(i.f));
    output[at + 8] = uint(i.f);
    int3 v = int3(float3(i.f, 1.5, -i.f));
    output[at + 9] = uint(v.x);
    output[at + 10] = uint(v.y);
    output[at + 11] = uint(v.z);
    uint2 s = uint2(i.a, 1) << uint2(i.b, 33);
    output[at + 12] = s.x + s.y;
    // Out of range in every kind of memory: some element of the same array, never more.
    uint local[4] = { 100, 101, 102, 103 };
    for (uint k = 0; k < 4; k++)
        shared[k] = 200 + k;
    local[i.index] = 104;
    shared[i.index] = 204;
    output[at + 13] = local[i.index];
    output[at + 14] = shared[i.index];
    float4 vector = float4(1, 2, 3, 4);
    output[at + 15] = uint(vector[i.index]) ^ input[i.index].a;
}
