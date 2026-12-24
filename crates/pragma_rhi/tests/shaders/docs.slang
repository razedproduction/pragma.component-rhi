// The module of the examples in the documentation: a triangle without vertex buffers, a mesh
// with positions at location 0, a white fragment and an empty kernel.
[shader("vertex")]
float4 vs() : SV_Position
{
    return float4(0.0, 0.0, 0.0, 1.0);
}

[shader("vertex")]
float4 vs_mesh([[vk::location(0)]] float2 position) : SV_Position
{
    return float4(position, 0.0, 1.0);
}

[shader("fragment")]
float4 fs() : SV_Target0
{
    return float4(1.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs()
{
}
