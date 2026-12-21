import arithmetic;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> values;
[shader("compute")]
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    values[id.x] = transform(values[id.x]);
}
