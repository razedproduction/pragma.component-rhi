// Test shader: the texture kinds a renderer uses, each read in a way whose result is known.
[[vk::binding(0, 0)]] RWStructuredBuffer<float> output;
[[vk::binding(1, 0)]] SamplerState nearest;
[[vk::binding(2, 0)]] SamplerComparisonState compare;
[[vk::binding(3, 0)]] Texture2D<float> depth;
[[vk::binding(4, 0)]] TextureCube<float4> cube;
[[vk::binding(5, 0)]] Texture2DArray<float4> layers;
[[vk::binding(6, 0)]] Texture2DArray<float> depth_layers;
[[vk::binding(7, 0)]] Texture2D<float4> color;
[[vk::binding(8, 0)]] [vk::image_format("rgba8")] WTexture2D<float4> image;

[shader("compute")] [numthreads(1, 1, 1)]
void read_depth()
{
    output[0] = depth.Load(int3(1, 1, 0));
    output[1] = depth.SampleLevel(nearest, float2(0.5), 0);
}

[shader("compute")] [numthreads(1, 1, 1)]
void compare_depth()
{
    output[0] = depth.SampleCmpLevelZero(compare, float2(0.5), 0.25);
    output[1] = depth.SampleCmpLevelZero(compare, float2(0.5), 0.75);
}

[shader("compute")] [numthreads(1, 1, 1)]
void compare_layers()
{
    output[0] = depth_layers.SampleCmpLevelZero(compare, float3(0.5, 0.5, 0), 0.6);
    output[1] = depth_layers.SampleCmpLevelZero(compare, float3(0.5, 0.5, 1), 0.6);
}

// naga types a compared texture as depth, whose texels are scalars, and then reads a vector:
// the facade declares it as depth first (#110).
[shader("compute")] [numthreads(1, 1, 1)]
void compare_and_read()
{
    output[0] = depth.SampleCmpLevelZero(compare, float2(0.5), 0.25);
    output[1] = depth.Load(int3(1, 1, 0));
}

[shader("compute")] [numthreads(1, 1, 1)]
void read_cube()
{
    output[0] = cube.SampleLevel(nearest, float3(1, 0, 0), 0).x;
    output[1] = cube.SampleLevel(nearest, float3(0, 0, -1), 0).x;
}

[shader("compute")] [numthreads(1, 1, 1)]
void read_layers(uint3 id : SV_DispatchThreadID)
{
    output[0] = layers.SampleLevel(nearest, float3(0.5, 0.5, 1), 0).x;
    output[1] = layers.Load(int4(int2(id.xy), 2, 0)).x;
}

// naga expects the module to have the type int2, which constant coordinates do not give it:
// the facade adds the type (#111).
[shader("compute")] [numthreads(1, 1, 1)]
void read_layers_constant()
{
    output[0] = layers.Load(int4(0, 0, 2, 0)).x;
}

// Texels outside the image, by coordinate and by level, read zero; writes there do nothing.
[shader("compute")] [numthreads(1, 1, 1)]
void outside(uint3 id : SV_DispatchThreadID)
{
    int far = int(id.x) + 1000000;
    float4 sum = color.Load(int3(far, 0, 0)) + color.Load(int3(0, -far, 0)) + color.Load(int3(0, 0, far));
    image.Store(uint2(far, 0), float4(1));
    image.Store(uint2(0, 2), float4(1));
    image.Store(uint2(1, 1), float4(0, 1, 0, 1));
    output[0] = dot(sum, float4(1));
    output[1] = color.Load(int3(int2(id.xy), 0)).x;
}
