// Test shaders: an array of cube maps read in every way the native provider admits, by rows of
// numbers from a buffer, in compute and fragment stages.
struct Row
{
    // The direction, and the cube as a float: SPIR-V has no other form of a layer.
    float4 at;
    // The level, or the reference value of a comparison.
    float4 value;
    float4 ddx;
    float4 ddy;
};
[[vk::binding(0, 0)]] StructuredBuffer<Row> rows;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> output;
[[vk::binding(2, 0)]] SamplerState filtered;
[[vk::binding(3, 0)]] TextureCubeArray<float4> cubes;
[[vk::binding(4, 0)]] SamplerComparisonState compared;
[[vk::binding(5, 0)]] TextureCubeArray<float> depths;

[shader("compute")] [numthreads(1, 1, 1)]
void level(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = cubes.SampleLevel(filtered, rows[id.x].at, rows[id.x].value.x);
}

[shader("compute")] [numthreads(1, 1, 1)]
void gradient(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = cubes.SampleGrad(filtered, rows[id.x].at, rows[id.x].ddx.xyz, rows[id.x].ddy.xyz);
}

[shader("compute")] [numthreads(1, 1, 1)]
void gather(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = cubes.GatherRed(filtered, rows[id.x].at);
}

[shader("compute")] [numthreads(1, 1, 1)]
void compare(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = float4(depths.SampleCmpLevelZero(compared, rows[id.x].at, rows[id.x].value.x));
}

// The size of a side at two levels, and the number of levels.
[shader("compute")] [numthreads(1, 1, 1)]
void size()
{
    uint2 first, second;
    uint unused, levels;
    cubes.GetDimensions(first.x, first.y, unused);
    cubes.GetDimensions(1, second.x, second.y, unused, levels);
    output[0] = float4(first, second);
    output[1] = float4(levels);
}

// naga has no name for the third component of an array's size, on any provider.
[shader("compute")] [numthreads(1, 1, 1)]
void count()
{
    uint width, height, layers;
    cubes.GetDimensions(width, height, layers);
    output[0] = float4(layers);
}

[shader("vertex")]
float4 cover(uint vertex : SV_VulkanVertexID) : SV_Position
{
    return float4(vertex == 1 ? 3 : -1, vertex == 2 ? 3 : -1, 0, 1);
}

// A pixel of the first line for each row.
[shader("fragment")]
float4 level_pixel(float4 position : SV_Position) : SV_Target
{
    Row row = rows[uint(position.x)];
    return cubes.SampleLevel(filtered, row.at, row.value.x);
}

[shader("fragment")]
float4 compare_pixel(float4 position : SV_Position) : SV_Target
{
    Row row = rows[uint(position.x)];
    return float4(depths.SampleCmp(compared, row.at, row.value.x));
}

// The level comes from the derivatives. A tile of 8 by 8 pixels for each row: a corner of a side,
// and what a pixel to the right and one down add to the direction. As many pixels as `value.x`
// cover the side each way; the others are black.
[shader("fragment")]
float4 implicit_pixel(float4 position : SV_Position) : SV_Target
{
    Row row = rows[uint(position.x) / 8];
    float2 pixel = float2(fmod(position.x, 8), position.y);
    float3 direction = row.at.xyz + pixel.x * row.ddx.xyz + pixel.y * row.ddy.xyz;
    float4 color = cubes.Sample(filtered, float4(direction, row.at.w));
    return all(pixel < row.value.x) ? color : float4(0);
}
