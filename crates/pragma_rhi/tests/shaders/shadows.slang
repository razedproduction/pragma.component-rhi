// Test shaders: a depth texture that is read and compared with in one shader (DECISIONS.md #110).
[[vk::binding(0, 0)]] Texture2D<float> map;
[[vk::binding(1, 0)]] SamplerComparisonState compare;
[[vk::binding(2, 0)]] SamplerState point;
// Of the same type in SPIR-V as `map`, but no depth.
[[vk::binding(3, 0)]] Texture2D<float4> color;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> output;
[[vk::binding(5, 0)]] Texture2DArray<float4> layers;
[[vk::binding(6, 0)]] TextureCube<float> cube;

[shader("vertex")]
float4 cover(uint vertex : SV_VulkanVertexID) : SV_Position
{
    return float4(vertex == 1 ? 3 : -1, vertex == 2 ? 3 : -1, 0.5, 1);
}

[noinline] float nearest(Texture2D<float> from, int2 at)
{
    float depth = 1;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            depth = min(depth, from.Load(int3(clamp(at + int2(x, y), 0, 7), 0)));
    return depth;
}

// A shadow whose casters are searched by reading and then compared with: red is what is lit,
// green the nearest caster around the pixel, blue the pixel's own depth, alpha the other texture.
[shader("fragment")]
float4 soft(float4 position : SV_Position) : SV_Target
{
    int2 at = int2(position.xy);
    float2 uv = position.xy / 8;
    float lit = map.SampleCmpLevelZero(compare, uv, 0.5);
    return float4(lit, nearest(map, at), map.Sample(point, uv), color.Load(int3(at, 0)).y);
}

// Every way to read what is also compared with, at a texel for each row.
[shader("compute")] [numthreads(8, 1, 1)]
void ways(uint3 id : SV_DispatchThreadID)
{
    uint width, height, levels;
    map.GetDimensions(0, width, height, levels);
    int2 at = int2(id.x, 3);
    float2 uv = (float2(at) + 0.5) / float2(width, height);
    int level = int(id.x) % int(levels);
    float4 gathered = map.Gather(point, uv);
    output[4 * id.x] = float4(map.Load(int3(at, 0)), map.SampleLevel(point, uv, 0),
        map.SampleLevel(point, uv, float(level)), map.SampleGrad(point, uv, float2(0), float2(0)));
    output[4 * id.x + 1] = gathered;
    output[4 * id.x + 2] = map.GatherCmp(compare, uv, 0.5);
    output[4 * id.x + 3] = float4(map.SampleCmpLevelZero(compare, uv, 0.5),
        color.SampleLevel(point, uv, 0).z, float(levels), map.Load(int3(at, 0), int2(-1, 0)));
}

// All components of an array of depth textures, and a cube.
[shader("compute")] [numthreads(1, 1, 1)]
void shapes()
{
    output[0] = layers.Load(int4(1, 2, 1, 0));
    output[1] = layers.SampleLevel(point, float3(0.1, 0.1, 1), 0);
    output[2] = float4(layers.SampleCmpLevelZero(compare, float3(0.1, 0.1, 1), 0.5),
        cube.SampleCmpLevelZero(compare, float3(1, 0, 0), 0.5),
        cube.SampleLevel(point, float3(1, 0, 0), 0), cube.Gather(point, float3(-1, 0, 0)).x);
}

// What cannot be translated is refused.
[shader("compute")] [numthreads(1, 1, 1)]
void between()
{
    output[0] = float4(map.SampleLevel(point, float2(0.5), 0.5),
        map.SampleCmpLevelZero(compare, float2(0.5), 0.5), 0, 0);
}
[shader("compute")] [numthreads(1, 1, 1)]
void alpha()
{
    output[0] = layers.GatherAlpha(point, float3(0.5))
        + layers.SampleCmpLevelZero(compare, float3(0.5), 0.5);
}
[shader("fragment")]
float4 bias(float4 position : SV_Position) : SV_Target
{
    return map.SampleBias(point, position.xy, 1) + map.SampleCmpLevelZero(compare, position.xy, 0.5);
}
[shader("fragment")]
float4 level(float4 position : SV_Position) : SV_Target
{
    return map.Load(int3(0)) + map.SampleCmpLevel(compare, position.xy, 0.5, 1);
}

// Texels beside a coordinate (#111), of a texture and of an array.
[shader("compute")] [numthreads(1, 1, 1)]
void beside()
{
    output[0] = color.Load(int3(2, 3, 0), int2(3, -1));
    output[1] = layers.Load(int4(0, 0, 4, 0), int2(1, 2));
    output[2] = map.Load(int3(2, 3, 0), int2(-2, 4)) + map.SampleCmpLevelZero(compare, float2(0.5), 2);
}
