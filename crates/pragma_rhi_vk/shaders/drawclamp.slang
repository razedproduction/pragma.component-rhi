// Indirect draw arguments, copied into private slots of 16 words with the limits of the
// buffers bound at that draw. A draw that would read past them, or starts at an instance
// other than 0, becomes empty. Reviewed for V5b part B (#59).
// Slot: [0..5] the arguments, [8] vertex limit, [9] index limit, [10] instance limit,
// [11] 1 for an indexed draw. Every comparison subtracts only after the bound check, so no
// addition can overflow.
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> slots;
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint count;
    uint stride;
    slots.GetDimensions(count, stride);
    uint i = id.x;
    if (i >= count / 16u)
        return;
    uint b = i * 16u;
    uint elements = slots[b];
    uint instances = slots[b + 1u];
    uint first = slots[b + 2u];
    uint vertices = slots[b + 8u];
    uint indices = slots[b + 9u];
    bool indexed = slots[b + 11u] != 0u;
    uint firstInstance = slots[b + (indexed ? 4u : 3u)];
    bool fits = firstInstance == 0u && instances <= slots[b + 10u];
    if (indexed)
    {
        // Index values cannot be checked here (robustBufferAccess covers the fetches); the
        // offset added to them must lie within the vertex limit.
        uint offset = slots[b + 3u];
        uint magnitude = (offset & 0x80000000u) != 0u ? (~offset) + 1u : offset;
        fits = fits && first <= indices && elements <= indices - first && magnitude <= vertices;
    }
    else
    {
        fits = fits && first <= vertices && elements <= vertices - first;
    }
    if (!fits)
    {
        for (uint word = 0u; word < 5u; word++)
            slots[b + word] = 0u;
    }
}
