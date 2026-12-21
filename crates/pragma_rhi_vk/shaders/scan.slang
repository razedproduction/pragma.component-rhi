[[vk::binding(0, 0)]] RWStructuredBuffer<uint> arena;
[[vk::constant_id(0)]] const uint phase = 0;
[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    uint n = min(arena[0], 256u);
    if (phase == 0)
    {
        if (i == 0)
        {
            arena[5] = (n + 31) / 32;
            arena[6] = 1;
            arena[7] = 1;
        }
        uint keep = i < n ? arena[8 + i] & 1u : 0u;
#if USE_WAVE
        uint count = WaveActiveSum(keep);
        if (WaveIsFirstLane()) InterlockedAdd(arena[1], count);
#else
        InterlockedAdd(arena[1], keep);
#endif
        if (i >= n) return;
        uint prefix = 0;
        for (uint j = 0; j < i; ++j) prefix += arena[8 + j] & 1u;
        arena[264 + i] = prefix;
        if (keep != 0)
        {
            InterlockedMin(arena[2], i);
            InterlockedMax(arena[3], i);
            uint prior;
            InterlockedCompareExchange(arena[4], 0u, 1u, prior);
        }
    }
    else if (i < n && (arena[8 + i] & 1u) != 0)
    {
        arena[520 + min(arena[264 + i], 255u)] = arena[8 + i];
    }
}
