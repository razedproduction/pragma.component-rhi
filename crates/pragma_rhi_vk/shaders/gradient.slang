[[vk::binding(3)]] [vk::image_format("rgba8")] RWTexture2D<float4> image;
[[vk::binding(4)]] RWStructuredBuffer<uint> hashes;
[shader("compute")]
[numthreads(8,8,1)]
void gradient(uint3 id : SV_DispatchThreadID) {
    uint i = id.y*64 + id.x;
    uint h = i*0x9e3779b9u;
    h = (h ^ (h >> 16))*0x85ebca6bu;
    h ^= h >> 13;
    image[id.xy] = float4(float(id.x)/63, float(id.y)/63, float(h & 255)/255, 1);
    hashes[i] = h;
}
