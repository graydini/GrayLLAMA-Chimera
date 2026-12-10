// Wave-size compatibility for the Millie 2 Vulkan kernels.
//
// The kernels were written for 32-lane subgroups: one row per subgroup, a lane
// index in [0, 32), and subgroup reductions/broadcasts over exactly those 32
// lanes. AMD GCN (gfx6-gfx9, including the MI25) exposes 64-lane subgroups and
// cannot select a smaller size, so each hardware subgroup is treated as two
// virtual 32-lane subgroups. Clustered operations reduce inside one half, and
// shuffles are offset to the caller's half. Build with
// -DMILLIE_SUBGROUP_SIZE=64 and the matching runtime check.
//
// On 32-lane devices the macros collapse to the original instructions.

#ifndef MILLIE_SUBGROUP_GLSL
#define MILLIE_SUBGROUP_GLSL

#ifndef MILLIE_SUBGROUP_SIZE
#define MILLIE_SUBGROUP_SIZE 32
#endif

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

#if MILLIE_SUBGROUP_SIZE == 32

#define MILLIE_LANE gl_SubgroupInvocationID
#define MILLIE_VSG gl_SubgroupID
#define MILLIE_SG_ADD(v) subgroupAdd(v)
#define MILLIE_SG_EXCLUSIVE_ADD(v) subgroupExclusiveAdd(v)
#define MILLIE_SG_MAX(v) subgroupMax(v)
#define MILLIE_SG_MIN(v) subgroupMin(v)
#define MILLIE_SG_OR(v) subgroupOr(v)
#define MILLIE_SG_SHUFFLE(v, i) subgroupShuffle((v), (i))
#define MILLIE_SG_SHUFFLE_XOR(v, m) subgroupShuffleXor((v), (m))

#elif MILLIE_SUBGROUP_SIZE == 64

#extension GL_KHR_shader_subgroup_clustered : require

#define MILLIE_HALF (gl_SubgroupInvocationID / 32u)
#define MILLIE_LANE (gl_SubgroupInvocationID % 32u)
#define MILLIE_VSG (gl_SubgroupID * 2u + MILLIE_HALF)
// Butterfly reductions over each virtual 32-lane half. RADV's clustered
// arithmetic is not reliable for every gfx9 kernel, while XOR shuffles with
// offsets < 32 provably stay inside the caller's 32-lane half.
float millie_sg_add(float v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v += subgroupShuffleXor(v, m);
    return v;
}
float millie_sg_max(float v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v = max(v, subgroupShuffleXor(v, m));
    return v;
}
float millie_sg_min(float v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v = min(v, subgroupShuffleXor(v, m));
    return v;
}
uint millie_sg_or(uint v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v |= subgroupShuffleXor(v, m);
    return v;
}
uint millie_sg_max(uint v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v = max(v, subgroupShuffleXor(v, m));
    return v;
}
uint millie_sg_min(uint v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v = min(v, subgroupShuffleXor(v, m));
    return v;
}
uint millie_sg_add(uint v) {
    for (uint m = 16u; m > 0u; m >>= 1u) v += subgroupShuffleXor(v, m);
    return v;
}
uint millie_sg_add(int v) { return millie_sg_add(uint(v)); }
uint millie_sg_max(int v) { return millie_sg_max(uint(v)); }
uint millie_sg_min(int v) { return millie_sg_min(uint(v)); }
#define MILLIE_SG_ADD(v) millie_sg_add(v)
#define MILLIE_SG_EXCLUSIVE_ADD(v) (millie_sg_add(v) - (v))
#define MILLIE_SG_MAX(v) millie_sg_max(v)
#define MILLIE_SG_MIN(v) millie_sg_min(v)
#define MILLIE_SG_OR(v) millie_sg_or(v)
#define MILLIE_SG_SHUFFLE(v, i) subgroupShuffle((v), (i) + MILLIE_HALF * 32u)
#define MILLIE_SG_SHUFFLE_XOR(v, m) subgroupShuffleXor((v), (m))

#else
#error "MILLIE_SUBGROUP_SIZE must be 32 or 64"
#endif

#endif
