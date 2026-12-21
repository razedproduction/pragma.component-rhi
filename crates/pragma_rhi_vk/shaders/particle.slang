// One fixed-point particle step: velocity integrates gravity, position integrates velocity,
// and a particle below y = 0 is reflected. Each particle is (px, py, vx, vy) in wrapping int32.
struct Params { uint n; int gravity; uint pad1; uint pad2; };
[[vk::binding(0, 0)]] RWStructuredBuffer<int4> particles;
[[vk::binding(1, 0)]] ConstantBuffer<Params> params;
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint count;
    uint stride;
    particles.GetDimensions(count, stride);
    uint i = id.x;
    if (i >= params.n || i >= count)
        return;
    int4 p = particles[i];
    p.w = p.w - params.gravity;
    p.x = p.x + p.z;
    p.y = p.y + p.w;
    if (p.y < 0)
    {
        p.y = -p.y;
        p.w = -p.w;
    }
    particles[i] = p;
}
