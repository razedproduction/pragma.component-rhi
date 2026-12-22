// Test shader: the selection outline over an id target, reduced from pragma.component-renderer.
[[vk::binding(0, 0)]] Texture2D<uint> ids;
struct Head { float4 colors[4]; float4 widths; uint4 counts; };
[[vk::binding(1, 0)]] StructuredBuffer<Head> head;
[[vk::binding(2, 0)]] StructuredBuffer<uint> groups;

[shader("vertex")]
float4 vs(uint v : SV_VulkanVertexID) : SV_Position
{
    return float4(float((v << 1) & 2) * 2 - 1, float(v & 2) * 2 - 1, 0, 1);
}

uint group_at(int2 p, int2 last)
{
    uint id = ids.Load(int3(clamp(p, int2(0), last), 0));
    if (id == 0 || id >= head[0].counts.x)
        return 0;
    return groups[id];
}

[shader("fragment")]
float4 fs(float4 position : SV_Position) : SV_Target
{
    uint width, height;
    ids.GetDimensions(width, height);
    int2 last = int2(width, height) - 1;
    int2 pixel = int2(position.xy);
    uint own = group_at(pixel, last);
    int radius = int(min(head[0].counts.y, 9));
    int side = 2 * radius + 1;
    uint best = 0;
    float coverage = 0;
    for (int i = 0; i < side * side; i++)
    {
        int2 d = int2(i % side, i / side) - radius;
        uint g = group_at(pixel + d, last);
        if (g != 0 && g != own)
        {
            float a = clamp(head[0].widths[g - 1] + 0.5 - length(float2(d)), 0, 1);
            if (a > 0 && (best == 0 || g < best || (g == best && a > coverage)))
            {
                best = g;
                coverage = a;
            }
        }
    }
    if (best == 0)
        discard;
    return float4(head[0].colors[best - 1].rgb, coverage);
}
