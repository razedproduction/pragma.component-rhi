// Samples mip 0 of a 2D view at every texel centre and packs each result into one word of
// rgba8. Texels outside the view and words outside the buffer are skipped. A 2D view, not an
// array: the facade's SPIR-V front end cannot read an array's size query.
[[vk::binding(0, 0)]] Texture2D<float4> source;
[[vk::binding(1, 0)]] SamplerState nearest;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> texels;
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width;
    uint height;
    source.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;
    uint count;
    uint stride;
    texels.GetDimensions(count, stride);
    uint i = id.y * width + id.x;
    if (i >= count)
        return;
    float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
    float4 colour = source.SampleLevel(nearest, uv, 0);
    uint4 q = uint4(round(saturate(colour) * 255.0));
    texels[i] = q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}
