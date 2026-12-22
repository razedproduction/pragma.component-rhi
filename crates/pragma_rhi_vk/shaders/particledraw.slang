// Draws the particle kernel's buffer: one triangle per particle, three vertices each, at
// (px, py) / 65536 in clip space. SV_VulkanVertexID is the raw vertex index (first vertex
// included), so no DrawParameters capability is needed. Reviewed for V5b part B (#59).
[[vk::binding(0, 0)]] StructuredBuffer<int4> particles;
struct Out { float4 position : SV_Position; float4 color : COLOR0; };
[shader("vertex")]
Out particleVS(uint v : SV_VulkanVertexID) {
    uint count;
    uint stride;
    particles.GetDimensions(count, stride);
    uint i = v / 3u;
    int4 p = int4(0, 0, 0, 0);
    if (i < count)
        p = particles[i];
    uint corner = v % 3u;
    float2 offset = float2(corner == 1u ? 0.0625 : (corner == 2u ? 0.0 : -0.0625),
                           corner == 2u ? 0.0625 : -0.0625);
    float2 center = float2(p.xy) / 65536.0;
    return { float4(center + offset, 0.0, 1.0), float4((i & 1u) != 0u ? 1.0 : 0.0, 1.0, (i & 2u) != 0u ? 1.0 : 0.0, 1.0) };
}
[shader("fragment")]
float4 particlePS(Out v) : SV_Target { return v.color; }
