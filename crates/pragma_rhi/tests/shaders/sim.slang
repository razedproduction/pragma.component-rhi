// The shaders of examples/rhi_sim.rs: particles moved by a kernel, and coloured triangles.
struct Particle { float2 position; float2 velocity; };
[[vk::binding(0, 0)]] RWStructuredBuffer<Particle> particles;

[shader("compute")]
[numthreads(64, 1, 1)]
void simulate(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    particles.GetDimensions(count, stride);
    if (id.x >= count)
        return;
    Particle particle = particles[id.x];
    particle.position += particle.velocity;
    particle.velocity *= 0.5;
    particles[id.x] = particle;
}

struct VertexOut
{
    float4 position : SV_Position;
    [[vk::location(0)]] float4 color;
};

[shader("vertex")]
VertexOut vs([[vk::location(0)]] float2 position, [[vk::location(1)]] float4 color)
{
    VertexOut output;
    output.position = float4(position, 0.0, 1.0);
    output.color = color;
    return output;
}

[shader("fragment")]
float4 fs(VertexOut input) : SV_Target0
{
    return input.color;
}
