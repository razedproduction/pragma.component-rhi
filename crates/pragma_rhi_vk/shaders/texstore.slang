// Writes one rgba8 word per texel of a 2D storage image. Texels outside the image or the
// buffer are skipped.
[[vk::binding(0, 0)]] StructuredBuffer<uint> texels;
[[vk::binding(1, 0)]] [[vk::image_format("rgba8")]] WTexture2D<float4> image;
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width;
    uint height;
    image.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;
    uint count;
    uint stride;
    texels.GetDimensions(count, stride);
    uint i = id.y * width + id.x;
    if (i >= count)
        return;
    uint v = texels[i];
    image.Store(id.xy, float4(v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24) / 255.0);
}
