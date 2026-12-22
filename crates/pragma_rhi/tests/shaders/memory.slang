// Test shader: structures and arrays in every kind of memory. The same structure is read from
// a buffer, kept in local, static and workgroup variables, changed by functions and copied
// whole, which is what a layout in SPIR-V must not leak into.
struct Part { uint2 range; uint weight; };
struct Item { uint key; uint4 values; Part parts[3]; row_major float2x3 turn; };
[[vk::binding(0, 0)]] StructuredBuffer<Item> input;
[[vk::binding(1, 0)]] RWStructuredBuffer<Item> output;
groupshared Item shared[2];
groupshared uint counts[4];
static Item last;
static uint totals[4];
static const uint primes[5] = { 2, 3, 5, 7, 11 };

void scale(inout Part part, uint by)
{
    part.range *= by;
    part.weight += by;
}

uint classify(uint key)
{
    switch (key % 4)
    {
    case 0: return primes[key % 5];
    case 1:
        for (uint i = 0; i < 5; i++)
            if (primes[i] > key)
                return i;
        return 100;
    case 2: return totals[key % 4];
    default: break;
    }
    return key;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void memory(uint3 id : SV_DispatchThreadID)
{
    Item item = input[id.x];
    uint sorted[4] = { item.values.x, item.values.y, item.values.z, item.values.w };
    for (uint i = 0; i < 3; i++)
        for (uint j = 0; j + i < 3; j++)
        {
            if (sorted[j] > sorted[j + 1])
            {
                uint swap = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = swap;
            }
        }
    for (uint k = 0; k < 4; k++)
    {
        totals[k] = sorted[k] + primes[k];
        counts[k] = totals[k];
    }
    Part parts[3] = item.parts;
    for (uint n = 0; n < 3; n++)
        scale(parts[n], n + 2);
    item.parts = parts;
    item.values = uint4(sorted[0], counts[1], totals[2], classify(item.key));
    shared[0] = item;
    last = shared[0];
    last.turn[1] = mul(float3(1, 2, 3), float3x3(1, 0, 0, 0, 2, 0, 0, 0, 3)) + last.turn[0];
    shared[item.key % 2] = last;
    output[id.x] = shared[item.key % 2];
}
