// Indirect dispatch arguments: a triple with any count above 65535 (the Vulkan-guaranteed
// minimum of maxComputeWorkGroupCount and the facade limit) becomes (0, 0, 0), so the
// dispatch does nothing. Reviewed for V5a (DECISIONS #53).
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> args;
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint count;
    uint stride;
    args.GetDimensions(count, stride);
    uint i = id.x;
    if (i >= count / 3u)
        return;
    uint b = i * 3u;
    if (args[b] > 65535u || args[b + 1u] > 65535u || args[b + 2u] > 65535u)
    {
        args[b] = 0u;
        args[b + 1u] = 0u;
        args[b + 2u] = 0u;
    }
}
