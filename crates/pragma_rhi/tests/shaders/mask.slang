// Test shader: a half-size average packed four texels to a word, reduced from the mip kernels
// of pragma.component-renderer.
[[vk::binding(0, 0)]] Texture2D<float4> source;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> packed;

uint2 half_size()
{
    uint width, height;
    source.GetDimensions(width, height);
    return max(uint2(width, height) / 2, 1);
}

float4 average(uint2 p)
{
    uint width, height;
    source.GetDimensions(width, height);
    uint2 s = uint2(width, height), d = half_size();
    uint2 a = p * s / d, b = (p + 1) * s / d;
    float4 sum = 0;
    for (uint y = a.y; y < b.y; y++)
        for (uint x = a.x; x < b.x; x++)
            sum += source.Load(int3(x, y, 0));
    return sum / float((b.x - a.x) * (b.y - a.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void mask(uint3 id : SV_DispatchThreadID)
{
    uint2 size = half_size();
    if (id.x * 4 >= size.x || id.y >= size.y)
        return;
    float4 v = 0;
    for (uint i = 0; i < 4; i++)
        v[i] = average(uint2(min(id.x * 4 + i, size.x - 1), id.y)).x;
    packed[id.y * (size.x / 4) + id.x] = packUnorm4x8(v);
}
