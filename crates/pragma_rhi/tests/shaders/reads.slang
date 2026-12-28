// Test shaders: what the native provider admits since the renderer asked for it (DECISIONS.md
// #95 to #98): single samples of a multisampled texture, a bound on the written depth, halves
// packed in a word, and the number of layers of an array.
[[vk::binding(0, 0)]] StructuredBuffer<int4> asked;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> output;
[[vk::binding(2, 0)]] Texture2DMS<float4> colors;
[[vk::binding(3, 0)]] Texture2DMS<float> depths;
[[vk::binding(4, 0)]] Texture2DArray<float4> layered;

// `asked`: a texel and a sample, which may not exist. The first element is the size.
[shader("compute")] [numthreads(1, 1, 1)]
void samples(uint3 id : SV_DispatchThreadID)
{
    uint width, height, count, depth_count;
    colors.GetDimensions(width, height, count);
    depths.GetDimensions(width, height, depth_count);
    output[0] = float4(width, height, count, depth_count);
    int4 at = asked[id.x];
    output[1 + 2 * id.x] = colors.Load(at.xy, at.z);
    output[2 + 2 * id.x] = float4(depths.Load(at.xy, at.z), 0, 0, 0);
}

[shader("vertex")]
float4 cover(uint vertex : SV_VulkanVertexID) : SV_Position
{
    return float4(vertex == 1 ? 3 : -1, vertex == 2 ? 3 : -1, 0.5, 1);
}

// A resolve that a pass does on its own: the largest depth of a pixel and the mean color.
[shader("fragment")]
float4 resolve(float4 position : SV_Position) : SV_Target
{
    float3 color = float3(0);
    float depth = 0;
    for (int i = 0; i < 4; i++)
    {
        color += colors.Load(int2(position.xy), i).xyz / 4;
        depth = max(depth, depths.Load(int2(position.xy), i));
    }
    return float4(color, depth);
}

[shader("fragment")]
float4 less(float4 position : SV_Position, out float depth : SV_DepthLessEqual) : SV_Target
{
    depth = position.z * 0.5;
    return float4(1);
}

[shader("fragment")]
float4 greater(float4 position : SV_Position, out float depth : SV_DepthGreaterEqual) : SV_Target
{
    depth = position.z * 1.5;
    return float4(1);
}

// Two floats from a word and back, and the relatives of 8 and 16 bits.
[shader("compute")] [numthreads(1, 1, 1)]
void halves(uint3 id : SV_DispatchThreadID)
{
    uint word = uint(asked[id.x].x);
    float2 two = unpackHalf2x16ToFloat(word);
    output[2 * id.x] = float4(two, asfloat(packHalf2x16(two)), 0);
    output[2 * id.x + 1] = float4(
        asfloat(packUnorm4x8(unpackUnorm4x8ToFloat(word))),
        asfloat(packSnorm4x8(unpackSnorm4x8ToFloat(word))),
        asfloat(packUnorm2x16(unpackUnorm2x16ToFloat(word))),
        asfloat(packSnorm2x16(unpackSnorm2x16ToFloat(word))));
}

[shader("compute")] [numthreads(1, 1, 1)]
void layers()
{
    uint width, height, count, levels;
    layered.GetDimensions(width, height, count);
    output[0] = float4(width, height, count, 0);
    layered.GetDimensions(1, width, height, count, levels);
    output[1] = float4(width, height, count, levels);
}
