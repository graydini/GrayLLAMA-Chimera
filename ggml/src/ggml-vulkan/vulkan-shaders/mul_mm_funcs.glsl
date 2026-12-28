// k_pair is the K coordinate measured in FLOAT_TYPEV2 elements.
uint a_shmem_index(uint m, uint k_pair) {
    if (APPLY_SLM_A_RESHAPE) {
        const uint tile_width = TK / 2;
        return (k_pair / tile_width) * BM * tile_width
             + m * tile_width
             + k_pair % tile_width;
    }
#ifdef LDS_SWIZZLE
    // Wave64 reads a column at a time; XOR the row with the K slot so the lanes rotate
    // through the banks instead of hitting a fixed even-word stride.
    return (m ^ (k_pair & 15u)) * SHMEM_STRIDE + k_pair;
#else
    return m * SHMEM_STRIDE + k_pair;
#endif
}

uint b_shmem_index(uint col, uint k_pair) {
#ifdef LDS_SWIZZLE
    return (col ^ (k_pair & 15u)) * SHMEM_STRIDE + k_pair;
#else
    return col * SHMEM_STRIDE + k_pair;
#endif
}

uint a_shmem_stride() {
    return APPLY_SLM_A_RESHAPE ? TK / 2 : SHMEM_STRIDE;
}

void store_a(uint m, uint k_pair, FLOAT_TYPEV2 value) {
#ifdef A_PACKED16
    buf_a16[a_shmem_index(m, k_pair)] = packHalf2x16(vec2(value));
#else
    buf_a[a_shmem_index(m, k_pair)] = value;
#endif
}

// Base-3 digit of one ternary byte: (byte * 3^plane mod 256) * 3 >> 8, the CPU
// extraction, with the uint8 wrap kept explicit.
int ptq1_digit(const uint v, const uint p3) {
    const uint m = ((v & 0xFFu) * p3) & 0xFFu;
    return int((m * 3u) >> 8u);
}

// Fork ternary types: digit n (0..4) of a trit byte, and T3/U9 scale grid.
uint tn_digit(const uint b, const uint n) {
    const uint p3 = n == 0u ? 1u : n == 1u ? 3u : n == 2u ? 9u : n == 3u ? 27u : 81u;
    return ((((b & 0xFFu) * p3) & 0xFFu) * 3u) >> 8u;
}

FLOAT_TYPE tn_grid(const uint k) {
    return k == 0u ? FLOAT_TYPE(0.0f) : FLOAT_TYPE(exp2((float(k) - 328.0f) / 32.0f));
}

void load_a_to_shmem(const uint pos_a, const uint row, const uint col, const uint idx_m, const uint block, const uint end_k) {
#if defined(DATA_A_F32) || defined(DATA_A_F16)
#if LOAD_VEC_A == 8
    if (ALIGNED != 0) {
        const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        const bool valid = ALIGNED != ALIGNED_K_TAIL || block + row * LOAD_VEC_A < end_k;
        FLOAT_TYPEV8 aa = valid ? FLOAT_TYPEV8(data_a[idx]) : FLOAT_TYPEV8(0.0);
        store_a(col, k_pair,     aa[0].xy);
        store_a(col, k_pair + 1, aa[0].zw);
        store_a(col, k_pair + 2, aa[1].xy);
        store_a(col, k_pair + 3, aa[1].zw);
        return;
    }
#elif LOAD_VEC_A == 4
    if (ALIGNED != 0) {
        const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        const bool valid = ALIGNED != ALIGNED_K_TAIL || block + row * LOAD_VEC_A < end_k;
        FLOAT_TYPEV4 aa = valid ? FLOAT_TYPEV4(data_a[idx]) : FLOAT_TYPEV4(0.0);
        store_a(col, k_pair,     aa.xy);
        store_a(col, k_pair + 1, aa.zw);
        return;
    }
#endif
    const uint idx = pos_a + col * p.stride_a + row * 2;
    if (idx_m < p.M && block + row * 2 + 1 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(data_a_scalar[idx],
                                       data_a_scalar[idx + 1]));
    } else if (idx_m < p.M && block + row * 2 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(data_a_scalar[idx], 0.0f));
    } else {
        store_a(col, row, FLOAT_TYPEV2(0.0f));
    }
#elif defined(DATA_A_Q1_SYM32K)
            const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
            const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_A / 2;

            const uint ib = idx / 64;            // 4 values per idx
            const uint iqs = (idx % 64) * 4;
            const uint s = iqs / 32;

            const uint scb = uint(data_a[ib].scales[s >> 1]);
            const float sc = float((s & 1) != 0 ? (scb >> 4) : (scb & 0xF));
            const uint b = uint(data_a[ib].qs[iqs / 8]);
            const uint sh = iqs % 8; // 0 or 4
            const vec4 v = (float(data_a[ib].d) * sc) * (vec4((b >> sh) & 1, (b >> (sh + 1)) & 1, (b >> (sh + 2)) & 1, (b >> (sh + 3)) & 1) - 0.5f);

            buf_a[buf_idx    ] = FLOAT_TYPEV2(v.xy);
            buf_a[buf_idx + 1] = FLOAT_TYPEV2(v.zw);
#elif defined(DATA_A_Q4_SYM16K)
            const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
            const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_A / 2;

            const uint ib = idx / 32;            // 4 values per idx, 128 per block
            const uint iqs = (idx % 32) * 4;

            const float sc = float(data_a[ib].scales[iqs / 16]);
            const uint u = uint(data_a_packed16[ib].qs[iqs / 4]); // pairwise nibbles: sequential
            const vec4 v = (float(data_a[ib].d) * sc) * (vec4(u & 0xF, (u >> 4) & 0xF, (u >> 8) & 0xF, (u >> 12) & 0xF) - 7.5f);

            buf_a[buf_idx    ] = FLOAT_TYPEV2(v.xy);
            buf_a[buf_idx + 1] = FLOAT_TYPEV2(v.zw);
#elif defined(DATA_A_BF16)
#if LOAD_VEC_A == 4
    if (ALIGNED != 0) {
        const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV4 aa = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_a[idx]));
        store_a(col, k_pair,     aa.xy);
        store_a(col, k_pair + 1, aa.zw);
        return;
    }
#endif
    const uint idx = pos_a + col * p.stride_a + row * 2;
    if (idx_m < p.M && block + row * 2 + 1 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_a_scalar[idx]),
                                       TO_FLOAT_TYPE(data_a_scalar[idx + 1])));
    } else if (idx_m < p.M && block + row * 2 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_a_scalar[idx]), 0.0f));
    } else {
        store_a(col, row, FLOAT_TYPEV2(0.0f));
    }
#elif defined(DATA_A_IQ1_S)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 32;

    const float d = float(data_a[ib].d);
    const uint qh = data_a[ib].qh[ib32];
    const uint qs = data_a[ib].qs[ib8];
    const float dl = d * (2 * bitfieldExtract(qh, 12, 3) + 1);
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | (bitfieldExtract(qh, 3 * int(ib8 & 3), 3) << 8)]);

    [[unroll]] for (int k = 0; k < 4; ++k) {
        store_a(col, k_pair + k, FLOAT_TYPEV2(dl * (bitfieldExtract(grid, 4 * k    , 2) + delta),
                                            dl * (bitfieldExtract(grid, 4 * k + 2, 2) + delta)));

    }
#elif defined(DATA_A_IQ1_M)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib8 = idx % 32;
    const uint ib16 = ib8 / 2;

    const uint16_t[4] scales = data_a[ib].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);
    const uint sc = scales[ib8 / 8];
    const uint qs = data_a[ib].qs[ib8];
    const uint qh = data_a[ib].qh[ib16] >> (4 * (ib8 & 1));
    const float dl = d * (2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1);
    const float delta = ((qh & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7) << 8)]);

    [[unroll]] for (int k = 0; k < 4; ++k) {
        store_a(col, k_pair + k, FLOAT_TYPEV2(dl * (bitfieldExtract(grid, 4 * k    , 2) + delta),
                                            dl * (bitfieldExtract(grid, 4 * k + 2, 2) + delta)));

    }
#elif defined(DATA_A_IQ2_XXS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 4;

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[8 * ib32 + ib8];
    const uint signs = pack32(u8vec4(
        data_a[ib].qs[8*ib32 + 4],
        data_a[ib].qs[8*ib32 + 5],
        data_a[ib].qs[8*ib32 + 6],
        data_a[ib].qs[8*ib32 + 7]
    ));
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + (signs >> 28)));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    const uint sign = sign7 | (bitCount(sign7) << 7);
    const uvec2 grid = iq2xxs_grid[qs];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ2_XS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 4;

    const float d = float(data_a[ib].d);
    const uint scale = (data_a[ib].scales[ib32] >> (2 * (ib8 & 2))) & 0xf;
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + scale));
    const uint qs = data_a[ib].qs[4 * ib32 + ib8];
    const uint sign7 = qs >> 9;
    const uint sign = sign7 | (bitCount(sign7) << 7);
    const uvec2 grid = iq2xs_grid[qs & 511];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ2_S)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib8 = idx % 32;
    const uint ib32 = ib8 / 4;

    const uint scale = (data_a[ib].scales[ib32] >> (2 * (ib8 & 2))) & 0xf;
    const uint qs = data_a[ib].qs[ib8];
    const uint qh = data_a[ib].qh[ib32];
    const uint qhshift = 2 * (ib8 % 4);
    const uint sign = data_a[ib].qs[QUANT_K_IQ2_S / 8 + ib8];

    const float d = float(data_a[ib].d);
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + scale));
    const uvec2 grid = iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ3_XXS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

#if LOAD_VEC_A == 8
    const uint ib = idx / 32;
    const uint iqs = idx % 32;
    const uint ib32 = iqs / 4;
    const uint iqs_in32 = iqs & 3;

    const uint qs16 = uint(data_a_packed16[ib].qs[iqs]);
    const uint signs = pack32(u16vec2(
        data_a_packed16[ib].qs[32 + 2 * ib32],
        data_a_packed16[ib].qs[33 + 2 * ib32]
    ));
    const float db = float(data_a_packed16[ib].d) * 0.5 * (0.5 + float(signs >> 28));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * int(iqs_in32), 7);
    const uint sign8 = sign7 | (uint(bitCount(sign7)) << 7);
    const ivec4 vals0 = ivec4(unpack8(iq3xxs_grid[qs16 & 0xFFu]));
    const ivec4 vals1 = ivec4(unpack8(iq3xxs_grid[qs16 >> 8]));
    const ivec4 m0 = -(ivec4(sign8,      sign8 >> 1, sign8 >> 2, sign8 >> 3) & 1);
    const ivec4 m1 = -(ivec4(sign8 >> 4, sign8 >> 5, sign8 >> 6, sign8 >> 7) & 1);
    const vec4 v0 = db * vec4((vals0 ^ m0) - m0);
    const vec4 v1 = db * vec4((vals1 ^ m1) - m1);

    store_a(col, k_pair + 0, FLOAT_TYPEV2(v0.xy));
    store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
    store_a(col, k_pair + 2, FLOAT_TYPEV2(v1.xy));
    store_a(col, k_pair + 3, FLOAT_TYPEV2(v1.zw));
#else
    const uint ib = idx / 64;
    const uint iqs = idx % 64;
    const uint is = QUANT_K_IQ3_XXS / 4 + 4 * (iqs / 8);

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[iqs];
    const uint signs = pack32(u16vec2(
        data_a_packed16[ib].qs[is/2],
        data_a_packed16[ib].qs[is/2+1]
    ));
    const float db = d * 0.5 * (0.5 + (signs >> 28));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * (int(iqs / 2) % 4), 7);
    const uint sign = (sign7 | (bitCount(sign7) << 7)) >> (4 * (idx % 2));
    const uint grid = iq3xxs_grid[qs];
    const vec4 v = db * vec4(unpack8(grid));

    store_a(col, k_pair, FLOAT_TYPEV2((sign &   1) != 0 ? -v.x : v.x,
                                        (sign &   2) != 0 ? -v.y : v.y));

    store_a(col, k_pair + 1, FLOAT_TYPEV2((sign &   4) != 0 ? -v.z : v.z,
                                        (sign &   8) != 0 ? -v.w : v.w));
#endif

#elif defined(DATA_A_IQ3_S)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

#if LOAD_VEC_A == 8
    const uint ib = idx / 32;
    const uint iqs = idx % 32;
    const uint ib32 = iqs / 4;
    const uint iqs_in32 = iqs & 3;

    const uint qs16 = uint(data_a_packed16[ib].qs[iqs]);
    const uint qh = uint(data_a_packed16[ib].qh[ib32 >> 1]) >> ((ib32 & 1) * 8 + 2 * iqs_in32);
    const uint signs = uint(data_a_packed16[ib].signs[ib32 * 2 + (iqs_in32 >> 1)]) >> ((iqs_in32 & 1) * 8);
    const uint scale = (uint(data_a_packed16[ib].scales[ib32 >> 2]) >> ((ib32 & 3) * 4)) & 0xFu;
    const float db = float(data_a_packed16[ib].d) * float(1 + 2 * scale);
    const ivec4 vals0 = ivec4(unpack8(iq3s_grid[( qs16       & 0xFFu) | ((qh & 1u) << 8)]));
    const ivec4 vals1 = ivec4(unpack8(iq3s_grid[((qs16 >> 8) & 0xFFu) | ((qh & 2u) << 7)]));
    const ivec4 m0 = -(ivec4(signs,      signs >> 1, signs >> 2, signs >> 3) & 1);
    const ivec4 m1 = -(ivec4(signs >> 4, signs >> 5, signs >> 6, signs >> 7) & 1);
    const vec4 v0 = db * vec4((vals0 ^ m0) - m0);
    const vec4 v1 = db * vec4((vals1 ^ m1) - m1);

    store_a(col, k_pair + 0, FLOAT_TYPEV2(v0.xy));
    store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
    store_a(col, k_pair + 2, FLOAT_TYPEV2(v1.xy));
    store_a(col, k_pair + 3, FLOAT_TYPEV2(v1.zw));
#else
    const uint ib = idx / 64;
    const uint iqs = idx % 64;
    const uint iqh = iqs / 8;

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[iqs];
    const uint qh = data_a[ib].qh[iqh];
    const int8_t sign = int8_t(data_a[ib].signs[iqs / 2] >> (4 * (idx % 2)));
    const uint scale = data_a[ib].scales[iqs / 16];
    const float db = d * (1 + 2 * ((scale >> (4 * (iqh & 1))) & 0xf));
    const uint32_t grid = iq3s_grid[qs | ((qh << (8 - (iqs % 8))) & 256)];
    const vec4 v = db * vec4(unpack8(grid));

    store_a(col, k_pair, FLOAT_TYPEV2((sign &   1) != 0 ? -v.x : v.x,
                                        (sign &   2) != 0 ? -v.y : v.y));

    store_a(col, k_pair + 1, FLOAT_TYPEV2((sign &   4) != 0 ? -v.z : v.z,
                                        (sign &   8) != 0 ? -v.w : v.w));
#endif

#elif defined(DATA_A_IQ4_XS)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint iq = 4 * ib32 + (idx % 4);

    const uint sl = (data_a[ib].scales_l[ib32/2] >> (4 * (ib32 & 1))) & 0xF;
    const uint sh = ((data_a[ib].scales_h) >> (2 * ib32)) & 3;
    const float d = float(data_a[ib].d);
    const float dl = d * float(int(sl | (sh << 4)) - 32);
    const uint vui = uint(data_a_packed32[ib].qs[iq]);

    const u8vec4 qs0 = unpack8( vui       & 0x0F0F0F0F);
    const u8vec4 qs1 = unpack8((vui >> 4) & 0x0F0F0F0F);
    const vec4 v0 = dl * vec4(kvalues_iq4nl[qs0.x], kvalues_iq4nl[qs0.y], kvalues_iq4nl[qs0.z], kvalues_iq4nl[qs0.w]);
    const vec4 v1 = dl * vec4(kvalues_iq4nl[qs1.x], kvalues_iq4nl[qs1.y], kvalues_iq4nl[qs1.z], kvalues_iq4nl[qs1.w]);

    store_a(col, k_pair,     FLOAT_TYPEV2(v0.xy));
    store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
    store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
    store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));

#elif defined(DATA_A_IQ4_NL)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 8;
    const uint iqs = idx & 0x07;

    const FLOAT_TYPE d = FLOAT_TYPE(data_a_packed16[ib].d);
    const uint vui = uint(data_a_packed16[ib].qs[iqs]);

    store_a(col, k_pair, d * FLOAT_TYPEV2(kvalues_iq4nl[vui & 0xF],
                                            kvalues_iq4nl[bitfieldExtract(vui, 8, 4)]));

    store_a(col, k_pair + 8, d * FLOAT_TYPEV2(kvalues_iq4nl[bitfieldExtract(vui, 4, 4)],
                                            kvalues_iq4nl[vui >> 12]));

#elif defined(DATA_A_MXFP4)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 8;
    const uint iqs = (idx & 0x07) * 2;

    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);

#ifdef USE_OCP_FP4
    const float d = e8m0_to_fp32(data_a[ib].e);
    const u8vec2 packed = u8vec2(vui, vui2);
    store_a(col, k_pair, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 0u)) * FLOAT_TYPE(d));
    store_a(col, k_pair + 8, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 4u)) * FLOAT_TYPE(d));
#else
    const float d = e8m0_to_fp32(data_a[ib].e) * 0.5;
    store_a(col, k_pair, FLOAT_TYPEV2(kvalues_mxfp4[vui  & 0xF] * d,
                                        kvalues_mxfp4[vui2 & 0xF] * d));

    store_a(col, k_pair + 8, FLOAT_TYPEV2(kvalues_mxfp4[vui  >>  4] * d,
                                        kvalues_mxfp4[vui2 >>  4] * d));

#endif
#elif defined(DATA_A_NVFP4)
    const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
    const uint eff_row = (row & 3) + (row & ~3) * 2;

    const uint ib = idx / 16u;
    const uint sub = (idx & 0xC) >> 2;
    const uint iqs = (idx & 0xF) * 2;
    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);

#ifdef USE_OCP_FP4
    const FLOAT_TYPE d = FLOAT_TYPE(ue4m3_from_bits(data_a[ib].d[sub]));
    const u8vec2 packed = u8vec2(vui, vui2);
    store_a(col, eff_row,     FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 0u)) * d);
    store_a(col, eff_row + 4, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 4u)) * d);
#else
    const float d = ue4m3_to_fp32(data_a[ib].d[sub]) * 0.5;
    store_a(col, eff_row,     FLOAT_TYPEV2(kvalues_mxfp4[vui  & 0xF] * d,
                                            kvalues_mxfp4[vui2 & 0xF] * d));
    store_a(col, eff_row + 4, FLOAT_TYPEV2(kvalues_mxfp4[vui  >>  4] * d,
                                            kvalues_mxfp4[vui2 >>  4] * d));
#endif
#elif defined(DATA_A_F8_E4M3)
#if LOAD_VEC_A == 4
            if (ALIGNED != 0) {
                const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
                const uint k_pair = row * LOAD_VEC_A / 2;
#if defined(FLOAT16)
                FLOAT_TYPEV4 aa = FLOAT_TYPEV4(e4m3_to_f16(data_a_packed32[idx]));
#else
                FLOAT_TYPEV4 aa = FLOAT_TYPEV4(e4m3_to_fp32(data_a_packed32[idx]));
#endif
                store_a(col, k_pair,     aa.xy);
                store_a(col, k_pair + 1, aa.zw);
                return;
            }
#endif
            const uint idx = pos_a + col * p.stride_a + row * 2;
#if defined(FLOAT16)
            if (idx_m < p.M && block + row * 2 + 1 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_f16(data_a_scalar[idx], data_a_scalar[idx + 1])));
            } else if (idx_m < p.M && block + row * 2 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_f16(data_a_scalar[idx]), 0.0f));
#else
            if (idx_m < p.M && block + row * 2 + 1 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_fp32(data_a_scalar[idx]),
                                               e4m3_to_fp32(data_a_scalar[idx + 1])));
            } else if (idx_m < p.M && block + row * 2 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_fp32(data_a_scalar[idx]), 0.0f));
#endif
            } else {
                store_a(col, row, FLOAT_TYPEV2(0.0f));
            }
#else
    if (MmTypeA == GGML_TYPE_Q4_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        const uint ib = idx / 4;
        const uint iqs = idx & 0x03;

        const float d = float(a_q4_0_p16.data[ib].d);
        const uint vui = uint(a_q4_0_p16.data[ib].qs[2*iqs]) | (uint(a_q4_0_p16.data[ib].qs[2*iqs + 1]) << 16);
        const vec4 v0 = (vec4(unpack8(vui & 0x0F0F0F0F)) - 8.0f) * d;
        const vec4 v1 = (vec4(unpack8((vui >> 4) & 0x0F0F0F0F)) - 8.0f) * d;

        store_a(col, k_pair, FLOAT_TYPEV2(v0.xy));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
        store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
        store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));
    } else if (MmTypeA == GGML_TYPE_Q4_1) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        const uint ib = idx / 4;
        const uint iqs = idx & 0x03;

        const vec2 dm = vec2(a_q4_1_p32.data[ib].dm);
        const uint vui = a_q4_1_p32.data[ib].qs[iqs];
        const vec4 v0 = vec4(unpack8(vui & 0x0F0F0F0F)) * dm.x + dm.y;
        const vec4 v1 = vec4(unpack8((vui >> 4) & 0x0F0F0F0F)) * dm.x + dm.y;

        store_a(col, k_pair, FLOAT_TYPEV2(v0.xy));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
        store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
        store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));
    } else if (MmTypeA == GGML_TYPE_Q5_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        const uint ib = idx / 8;
        const uint iqs = idx & 0x07;

        const float d = float(a_q5_0_p16.data[ib].d);
        const uint uint_qh = uint(a_q5_0_p16.data[ib].qh[1]) << 16 | uint(a_q5_0_p16.data[ib].qh[0]);
        const ivec2 qh0 = ivec2(((uint_qh >> 2*iqs) << 4) & 0x10, (uint_qh >> (2*iqs + 12)) & 0x10);
        const ivec2 qh1 = ivec2(((uint_qh >> (2*iqs + 1)) << 4) & 0x10, (uint_qh >> (2*iqs + 13)) & 0x10);

        const uint vui = uint(a_q5_0_p16.data[ib].qs[iqs]);
        const vec4 v = (vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y) - 16.0f) * d;

        store_a(col, k_pair, FLOAT_TYPEV2(v.xz));
        store_a(col, k_pair + 8, FLOAT_TYPEV2(v.yw));
    } else if (MmTypeA == GGML_TYPE_Q5_1) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 4;

        const uint ib = idx / 4;
        const uint iqs = idx & 0x03;

        const vec2 dm = vec2(a_q5_1_p32.data[ib].dm);
        const uint uint_qh = a_q5_1_p32.data[ib].qh;
        const uvec2 qh0 = uvec2(((uint_qh >> 4*iqs) << 4) & 0x10, (uint_qh >> (4*iqs + 12)) & 0x10);
        const uvec2 qh1 = uvec2(((uint_qh >> (4*iqs + 1)) << 4) & 0x10, (uint_qh >> (4*iqs + 13)) & 0x10);
        const uvec2 qh2 = uvec2(((uint_qh >> (4*iqs + 2)) << 4) & 0x10, (uint_qh >> (4*iqs + 14)) & 0x10);
        const uvec2 qh3 = uvec2(((uint_qh >> (4*iqs + 3)) << 4) & 0x10, (uint_qh >> (4*iqs + 15)) & 0x10);

        const uint vui = a_q5_1_p32.data[ib].qs[iqs];
        const vec4 v0 = vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, ((vui >> 12) & 0xF) | qh1.y) * dm.x + dm.y;
        const vec4 v1 = vec4(((vui >> 16) & 0xF) | qh2.x, ((vui >> 20) & 0xF) | qh2.y, ((vui >> 24) & 0xF) | qh3.x, ((vui >> 28) & 0xF) | qh3.y) * dm.x + dm.y;

        store_a(col, k_pair, FLOAT_TYPEV2(v0.xz));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(v1.xz));
        store_a(col, k_pair + 8, FLOAT_TYPEV2(v0.yw));
        store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.yw));
    } else if (MmTypeA == GGML_TYPE_Q8_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 8;
        const uint iqs = idx & 0x07;

        const float d = float(a_q8_0_p16.data[ib].d);
        const i8vec2 v0 = unpack8(int32_t(a_q8_0_p16.data[ib].qs[2*iqs])).xy; // vec4 used due to #12147
        const i8vec2 v1 = unpack8(int32_t(a_q8_0_p16.data[ib].qs[2*iqs + 1])).xy;
        const vec4 v = vec4(v0.x, v0.y, v1.x, v1.y) * d;

        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(v.zw));
    } else if (MmTypeA == GGML_TYPE_Q1_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 16;
        const uint iqs = idx & 0xfu;

        const float d = float(a_q1_0.data[ib].d);
        const uint bits = uint(a_q1_0.data[ib].qs[iqs]);

        store_a(col, k_pair, FLOAT_TYPEV2((bits & 0x01u) != 0u ? d : -d, (bits & 0x02u) != 0u ? d : -d));
        store_a(col, k_pair + 1, FLOAT_TYPEV2((bits & 0x04u) != 0u ? d : -d, (bits & 0x08u) != 0u ? d : -d));
        store_a(col, k_pair + 2, FLOAT_TYPEV2((bits & 0x10u) != 0u ? d : -d, (bits & 0x20u) != 0u ? d : -d));
        store_a(col, k_pair + 3, FLOAT_TYPEV2((bits & 0x40u) != 0u ? d : -d, (bits & 0x80u) != 0u ? d : -d));
    } else if (MmTypeA == GGML_TYPE_Q2_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 16;
        const uint iqs = idx & 0xfu;

        const FLOAT_TYPE d = FLOAT_TYPE(a_q2_0.data[ib].d);
        const uint bits = uint(a_q2_0.data[ib].qs[iqs]);

        store_a(col, k_pair, d * (FLOAT_TYPEV2(bits & 3u, (bits >> 2u) & 3u) - FLOAT_TYPEV2(1.0f)));
        store_a(col, k_pair + 1, d * (FLOAT_TYPEV2((bits >> 4u) & 3u, bits >> 6u) - FLOAT_TYPEV2(1.0f)));
    } else if (MmTypeA == GGML_TYPE_PQ2_0) {
        // Ternary at group 128: one byte carries four 2-bit codes, w = (code - 1) * d.
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib  = idx / 32u;   // 128 values, 4 per idx
        const uint iqs = idx & 31u;   // one byte == one 4-value idx

        const FLOAT_TYPE d = FLOAT_TYPE(a_pq2_0.data[ib].d);
        const uint bits = uint(a_pq2_0.data[ib].qs[iqs]);

        store_a(col, k_pair,     d * (FLOAT_TYPEV2(bits & 3u, (bits >> 2u) & 3u) - FLOAT_TYPEV2(1.0f)));
        store_a(col, k_pair + 1, d * (FLOAT_TYPEV2((bits >> 4u) & 3u, bits >> 6u) - FLOAT_TYPEV2(1.0f)));
    } else if (MmTypeA == GGML_TYPE_PTQ1_0) {
        // Ternary, group 128, five trits per byte. A 4-value idx never straddles a
        // trit plane, so its four weights are four consecutive bytes of one base-3
        // plane: one aligned read of the packed16 view covers the whole run
        // (b is a multiple of 4 in the 16-byte chunk and even in the 8-byte chunk).
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib  = idx / 32u;    // 128 values, 4 per idx
        const uint iqs = (idx & 31u) * 4u;

        const FLOAT_TYPE d = FLOAT_TYPE(a_ptq1_0_p16.data[ib].d);
        vec4 w;
        if (iqs < 120u) {
            // 0..79 use the 16-byte chunk, 80..119 the 8-byte chunk (4-byte aligned).
            const uint b  = iqs < 80u ? (iqs & 15u) : 16u + ((iqs - 80u) & 7u);
            const uint p  = iqs < 80u ? (iqs >> 4u) : ((iqs - 80u) >> 3u);
            const uint p3 = p == 0u ? 1u : p == 1u ? 3u : p == 2u ? 9u : p == 3u ? 27u : 81u;

            const u16vec2 q = u16vec2(a_ptq1_0_p16.data[ib].qs[b >> 1u],
                                      a_ptq1_0_p16.data[ib].qs[(b >> 1u) + 1u]);
            const uint v = uint(q.x) | (uint(q.y) << 16u);

            w = vec4(ptq1_digit(v,         p3),
                     ptq1_digit(v >>  8u,  p3),
                     ptq1_digit(v >> 16u,  p3),
                     ptq1_digit(v >> 24u,  p3)) - 1.0f;
        } else {
            // 120..127: the two high bytes hold four trits each, one aligned u16 read.
            const uint p   = (iqs - 120u) >> 1u;
            const uint p3  = p == 0u ? 1u : p == 1u ? 3u : p == 2u ? 9u : 27u;
            const uint p3n = p3 * 3u;

            const uint vh = uint(a_ptq1_0_p16.data[ib].qs[12]);

            w = vec4(ptq1_digit(vh,        p3),
                     ptq1_digit(vh >> 8u, p3),
                     ptq1_digit(vh,        p3n),
                     ptq1_digit(vh >> 8u, p3n)) - 1.0f;
        }

        store_a(col, k_pair,     d * FLOAT_TYPEV2(w.x, w.y));
        store_a(col, k_pair + 1, d * FLOAT_TYPEV2(w.z, w.w));
    } else if (MmTypeA == GGML_TYPE_T3_2) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;
        const uint ib = idx / 128u;
        const uint li = idx % 128u;
        const uint s = li >> 5u;
        const uint si = li & 31u;
        const uint c = si >> 3u;
        const uint ii = si & 7u;
        const uint qso = 12u + 24u * s;
        uvec4 dg;
        if (ii < 5u) {
            dg = uvec4(tn_digit(uint(a_t3_2.data[ib].b[qso + 4u*c + 0u]), ii),
                       tn_digit(uint(a_t3_2.data[ib].b[qso + 4u*c + 1u]), ii),
                       tn_digit(uint(a_t3_2.data[ib].b[qso + 4u*c + 2u]), ii),
                       tn_digit(uint(a_t3_2.data[ib].b[qso + 4u*c + 3u]), ii));
        } else if (ii == 5u) {
            const uint x0 = uint(a_t3_2.data[ib].b[qso + 16u + 2u*c]);
            dg = uvec4(tn_digit(x0, 0u), tn_digit(x0, 1u), tn_digit(x0, 2u), tn_digit(x0, 3u));
        } else if (ii == 6u) {
            const uint x1 = uint(a_t3_2.data[ib].b[qso + 17u + 2u*c]);
            dg = uvec4(tn_digit(x1, 0u), tn_digit(x1, 1u), tn_digit(x1, 2u), tn_digit(x1, 3u));
        } else {
            const uint x0 = uint(a_t3_2.data[ib].b[qso + 16u + 2u*c]);
            const uint x1 = uint(a_t3_2.data[ib].b[qso + 17u + 2u*c]);
            const uint qh = uint(a_t3_2.data[ib].b[4u + 2u*s + (c >> 1u)]);
            const uint p = 2u * (c & 1u);
            dg = uvec4(tn_digit(x0, 4u), tn_digit(x1, 4u), tn_digit(qh, p), tn_digit(qh, p + 1u));
        }
        const FLOAT_TYPE d = tn_grid(uint(a_t3_2.data[ib].b[s]));
        const vec4 w = (vec4(dg) - 1.0f) * float(d);
        store_a(col, k_pair,     FLOAT_TYPEV2(w.x, w.y));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(w.z, w.w));
    } else if (MmTypeA == GGML_TYPE_T3_4) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;
        const uint ib = idx / 64u;
        const uint li = idx % 64u;
        const uint s = li >> 5u;
        const uint si = li & 31u;
        const uint c = si >> 3u;
        const uint ii = si & 7u;
        const uint qso = 6u + 24u * s;
        uvec4 dg;
        if (ii < 5u) {
            dg = uvec4(tn_digit(uint(a_t3_4.data[ib].b[qso + 4u*c + 0u]), ii),
                       tn_digit(uint(a_t3_4.data[ib].b[qso + 4u*c + 1u]), ii),
                       tn_digit(uint(a_t3_4.data[ib].b[qso + 4u*c + 2u]), ii),
                       tn_digit(uint(a_t3_4.data[ib].b[qso + 4u*c + 3u]), ii));
        } else if (ii == 5u) {
            const uint x0 = uint(a_t3_4.data[ib].b[qso + 16u + 2u*c]);
            dg = uvec4(tn_digit(x0, 0u), tn_digit(x0, 1u), tn_digit(x0, 2u), tn_digit(x0, 3u));
        } else if (ii == 6u) {
            const uint x1 = uint(a_t3_4.data[ib].b[qso + 17u + 2u*c]);
            dg = uvec4(tn_digit(x1, 0u), tn_digit(x1, 1u), tn_digit(x1, 2u), tn_digit(x1, 3u));
        } else {
            const uint x0 = uint(a_t3_4.data[ib].b[qso + 16u + 2u*c]);
            const uint x1 = uint(a_t3_4.data[ib].b[qso + 17u + 2u*c]);
            const uint qh = uint(a_t3_4.data[ib].b[2u + 2u*s + (c >> 1u)]);
            const uint p = 2u * (c & 1u);
            dg = uvec4(tn_digit(x0, 4u), tn_digit(x1, 4u), tn_digit(qh, p), tn_digit(qh, p + 1u));
        }
        const FLOAT_TYPE d = tn_grid(uint(a_t3_4.data[ib].b[s]));
        const vec4 w = (vec4(dg) - 1.0f) * float(d);
        store_a(col, k_pair,     FLOAT_TYPEV2(w.x, w.y));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(w.z, w.w));
    } else if (MmTypeA == GGML_TYPE_U9_2) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;
        const uint ib = idx / 64u;
        const uint li = idx % 64u;
        const uint s = li >> 5u;
        const uint si = li & 31u;
        const uint c = si >> 3u;
        const uint ii = si & 7u;
        const uint base = 2u + 52u * s;
        const uint qao = base + 2u;
        const uint qbo = base + 26u;
        const uint qhao = base;
        const uint qhbo = base + 50u;
        uvec4 da;
        uvec4 db;
        if (ii < 5u) {
            da = uvec4(tn_digit(uint(a_u9_2.data[ib].b[qao + 4u*c + 0u]), ii),
                       tn_digit(uint(a_u9_2.data[ib].b[qao + 4u*c + 1u]), ii),
                       tn_digit(uint(a_u9_2.data[ib].b[qao + 4u*c + 2u]), ii),
                       tn_digit(uint(a_u9_2.data[ib].b[qao + 4u*c + 3u]), ii));
            db = uvec4(tn_digit(uint(a_u9_2.data[ib].b[qbo + 4u*c + 0u]), ii),
                       tn_digit(uint(a_u9_2.data[ib].b[qbo + 4u*c + 1u]), ii),
                       tn_digit(uint(a_u9_2.data[ib].b[qbo + 4u*c + 2u]), ii),
                       tn_digit(uint(a_u9_2.data[ib].b[qbo + 4u*c + 3u]), ii));
        } else if (ii == 5u) {
            const uint xa = uint(a_u9_2.data[ib].b[qao + 16u + 2u*c]);
            const uint xb = uint(a_u9_2.data[ib].b[qbo + 16u + 2u*c]);
            da = uvec4(tn_digit(xa, 0u), tn_digit(xa, 1u), tn_digit(xa, 2u), tn_digit(xa, 3u));
            db = uvec4(tn_digit(xb, 0u), tn_digit(xb, 1u), tn_digit(xb, 2u), tn_digit(xb, 3u));
        } else if (ii == 6u) {
            const uint xa = uint(a_u9_2.data[ib].b[qao + 17u + 2u*c]);
            const uint xb = uint(a_u9_2.data[ib].b[qbo + 17u + 2u*c]);
            da = uvec4(tn_digit(xa, 0u), tn_digit(xa, 1u), tn_digit(xa, 2u), tn_digit(xa, 3u));
            db = uvec4(tn_digit(xb, 0u), tn_digit(xb, 1u), tn_digit(xb, 2u), tn_digit(xb, 3u));
        } else {
            const uint xa0 = uint(a_u9_2.data[ib].b[qao + 16u + 2u*c]);
            const uint xa1 = uint(a_u9_2.data[ib].b[qao + 17u + 2u*c]);
            const uint xb0 = uint(a_u9_2.data[ib].b[qbo + 16u + 2u*c]);
            const uint xb1 = uint(a_u9_2.data[ib].b[qbo + 17u + 2u*c]);
            const uint qha = uint(a_u9_2.data[ib].b[qhao + (c >> 1u)]);
            const uint qhb = uint(a_u9_2.data[ib].b[qhbo + (c >> 1u)]);
            const uint p = 2u * (c & 1u);
            da = uvec4(tn_digit(xa0, 4u), tn_digit(xa1, 4u), tn_digit(qha, p), tn_digit(qha, p + 1u));
            db = uvec4(tn_digit(xb0, 4u), tn_digit(xb1, 4u), tn_digit(qhb, p), tn_digit(qhb, p + 1u));
        }
        const FLOAT_TYPE d = tn_grid(uint(a_u9_2.data[ib].b[s]));
        const vec4 w = (vec4(3u * da + db) - 4.0f) * float(d);
        store_a(col, k_pair,     FLOAT_TYPEV2(w.x, w.y));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(w.z, w.w));
    } else if (MmTypeA == GGML_TYPE_U27_1) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;
        const uint ib = idx / 32u;
        const uint si = idx & 31u;
        const uint c = si >> 3u;
        const uint ii = si & 7u;
        const uint qao = 2u;  const uint qhao = 0u;
        const uint qbo = 26u; const uint qhbo = 50u;
        const uint qco = 54u; const uint qhco = 52u;
        uvec4 da;
        uvec4 db;
        uvec4 dc;
        if (ii < 5u) {
            da = uvec4(tn_digit(uint(a_u27_1.data[ib].b[qao + 4u*c + 0u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qao + 4u*c + 1u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qao + 4u*c + 2u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qao + 4u*c + 3u]), ii));
            db = uvec4(tn_digit(uint(a_u27_1.data[ib].b[qbo + 4u*c + 0u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qbo + 4u*c + 1u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qbo + 4u*c + 2u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qbo + 4u*c + 3u]), ii));
            dc = uvec4(tn_digit(uint(a_u27_1.data[ib].b[qco + 4u*c + 0u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qco + 4u*c + 1u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qco + 4u*c + 2u]), ii),
                       tn_digit(uint(a_u27_1.data[ib].b[qco + 4u*c + 3u]), ii));
        } else if (ii == 5u) {
            const uint xa = uint(a_u27_1.data[ib].b[qao + 16u + 2u*c]);
            const uint xb = uint(a_u27_1.data[ib].b[qbo + 16u + 2u*c]);
            const uint xc = uint(a_u27_1.data[ib].b[qco + 16u + 2u*c]);
            da = uvec4(tn_digit(xa, 0u), tn_digit(xa, 1u), tn_digit(xa, 2u), tn_digit(xa, 3u));
            db = uvec4(tn_digit(xb, 0u), tn_digit(xb, 1u), tn_digit(xb, 2u), tn_digit(xb, 3u));
            dc = uvec4(tn_digit(xc, 0u), tn_digit(xc, 1u), tn_digit(xc, 2u), tn_digit(xc, 3u));
        } else if (ii == 6u) {
            const uint xa = uint(a_u27_1.data[ib].b[qao + 17u + 2u*c]);
            const uint xb = uint(a_u27_1.data[ib].b[qbo + 17u + 2u*c]);
            const uint xc = uint(a_u27_1.data[ib].b[qco + 17u + 2u*c]);
            da = uvec4(tn_digit(xa, 0u), tn_digit(xa, 1u), tn_digit(xa, 2u), tn_digit(xa, 3u));
            db = uvec4(tn_digit(xb, 0u), tn_digit(xb, 1u), tn_digit(xb, 2u), tn_digit(xb, 3u));
            dc = uvec4(tn_digit(xc, 0u), tn_digit(xc, 1u), tn_digit(xc, 2u), tn_digit(xc, 3u));
        } else {
            const uint xa0 = uint(a_u27_1.data[ib].b[qao + 16u + 2u*c]);
            const uint xa1 = uint(a_u27_1.data[ib].b[qao + 17u + 2u*c]);
            const uint xb0 = uint(a_u27_1.data[ib].b[qbo + 16u + 2u*c]);
            const uint xb1 = uint(a_u27_1.data[ib].b[qbo + 17u + 2u*c]);
            const uint xc0 = uint(a_u27_1.data[ib].b[qco + 16u + 2u*c]);
            const uint xc1 = uint(a_u27_1.data[ib].b[qco + 17u + 2u*c]);
            const uint qha = uint(a_u27_1.data[ib].b[qhao + (c >> 1u)]);
            const uint qhb = uint(a_u27_1.data[ib].b[qhbo + (c >> 1u)]);
            const uint qhc = uint(a_u27_1.data[ib].b[qhco + (c >> 1u)]);
            const uint p = 2u * (c & 1u);
            da = uvec4(tn_digit(xa0, 4u), tn_digit(xa1, 4u), tn_digit(qha, p), tn_digit(qha, p + 1u));
            db = uvec4(tn_digit(xb0, 4u), tn_digit(xb1, 4u), tn_digit(qhb, p), tn_digit(qhb, p + 1u));
            dc = uvec4(tn_digit(xc0, 4u), tn_digit(xc1, 4u), tn_digit(qhc, p), tn_digit(qhc, p + 1u));
        }
        const FLOAT_TYPE d = FLOAT_TYPE(a_u27_1.data[ib].d);
        const vec4 w = (vec4(9u * da + 3u * db + dc) - 13.0f) * float(d);
        store_a(col, k_pair,     FLOAT_TYPEV2(w.x, w.y));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(w.z, w.w));
    } else if (MmTypeA == GGML_TYPE_Q2_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 64;                          // 4 values per idx
        const uint iqs = (idx % 64) * 2;                   // 0,2,4..126

        const uint qsi = (iqs / 64) * 16 + (iqs % 16);     // 0..15
        const uint scalesi = iqs / 8;                      // 0..15
        const uint qsshift = ((iqs % 64) / 16) * 2;        // 0,2,4,6

        const vec4 qs = vec4(unpack8((a_q2_k_p32.data[ib].qs[qsi / 2] >> qsshift) & 0x03030303));
        const uint scales = a_q2_k.data[ib].scales[scalesi];
        const vec2 dm = vec2(a_q2_k.data[ib].dm);

        const vec4 v = dm.x * float(scales & 0xF) * qs - dm.y * float(scales >> 4);

        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(v.zw));
    } else if (MmTypeA == GGML_TYPE_Q3_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 128;                   // 2 values per idx
        const uint iqs = idx % 128;                  // 0..127

        const uint n = iqs / 64;                     // 0,1
        const uint qsi = n * 32 + (iqs % 16) * 2;    // 0,2,4..62
        const uint hmi =          (iqs % 16) * 2;    // 0,2,4..30
        const uint j = (iqs % 64) / 4;               // 0..3
        const uint is = iqs / 8;                     // 0..15
        const uint halfsplit = ((iqs % 64) / 16);    // 0,1,2,3
        const uint qsshift = halfsplit * 2;          // 0,2,4,6

        const int8_t us = int8_t(((a_q3_k.data[ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                                | (((a_q3_k.data[ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
        const float dl = float(a_q3_k.data[ib].d) * float(us - 32);

        const vec2 qs = vec2(unpack8((uint(a_q3_k_p16.data[ib].qs[qsi / 2]) >> qsshift) & 0x0303).xy);
        const vec2 hm = vec2(unpack8(((uint(a_q3_k_p16.data[ib].hmask[hmi / 2]) >> (4 * n + halfsplit)) & 0x0101 ^ 0x0101) << 2).xy);

        store_a(col, k_pair, FLOAT_TYPEV2(dl * (qs.x - hm.x),
                                        dl * (qs.y - hm.y)));

    } else if (MmTypeA == GGML_TYPE_Q4_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 64;                  // 4 values per idx
        const uint iqs = (idx % 64) * 2;           // 0,2,4..126

        const uint n = iqs / 32;                   // 0,1,2,3
        const uint b = (iqs % 32) / 16;            // 0,1
        const uint is = 2 * n + b;                 // 0..7
        const uint qsi = n * 32 + (iqs % 16) * 2;  // 0,2,4..126

        const vec2 loadd = vec2(a_q4_k.data[ib].dm);

        const uvec3 scales = uvec3(a_q4_k_p32.data[ib].scales[0],
                                    a_q4_k_p32.data[ib].scales[1],
                                    a_q4_k_p32.data[ib].scales[2]);
        const uint scalesoffs = (is & 3) * 8;

        const uint scidx0 = (is < 4) ? 0 : 2;
        const uint scidxshift0 = scalesoffs;
        const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
        const uint mbidx0 = (is < 4) ? 1 : 2;
        const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;
        const uint mbidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;

        const uint8_t sc    = uint8_t(((scales[scidx0] >> scidxshift0) & 0xF) | ((scales[0] >> scidxshift1) & 0x30));
        const uint8_t mbyte = uint8_t(((scales[mbidx0] >> mbidxshift0) & 0xF) | ((scales[1] >> mbidxshift1) & 0x30));

        const float d = loadd.x * sc;
        const float m = -loadd.y * mbyte;

        const vec4 q = vec4(unpack8((a_q4_k_p32.data[ib].qs[qsi / 4] >> (b * 4)) & 0x0F0F0F0F));

        store_a(col, k_pair, FLOAT_TYPEV2(fma(d, q.x, m), fma(d, q.y, m)));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(fma(d, q.z, m), fma(d, q.w, m)));
    } else if (MmTypeA == GGML_TYPE_Q5_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 64;                  // 4 values per idx
        const uint iqs = (idx % 64) * 2;           // 0,2,4..126

        const uint n = iqs / 32;                   // 0,1,2,3
        const uint b = (iqs % 32) / 16;            // 0,1
        const uint is = 2 * n + b;                 // 0..7
        const uint qsi = n * 32 + (iqs % 16) * 2;  // 0,2,4..126
        const uint qhi = (iqs % 16) * 2;           // 0,2,4..30

        const vec2 loadd = vec2(a_q5_k.data[ib].dm);

        const uvec3 scales = uvec3(a_q5_k_p32.data[ib].scales[0],
                                    a_q5_k_p32.data[ib].scales[1],
                                    a_q5_k_p32.data[ib].scales[2]);
        const uint scalesoffs = (is & 3) * 8;

        const uint scidx0 = (is < 4) ? 0 : 2;
        const uint scidxshift0 = scalesoffs;
        const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
        const uint mbidx0 = (is < 4) ? 1 : 2;
        const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;
        const uint mbidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;

        const uint8_t sc    = uint8_t(((scales[scidx0] >> scidxshift0) & 0xF) | ((scales[0] >> scidxshift1) & 0x30));
        const uint8_t mbyte = uint8_t(((scales[mbidx0] >> mbidxshift0) & 0xF) | ((scales[1] >> mbidxshift1) & 0x30));

        const float d = loadd.x * sc;
        const float m = -loadd.y * mbyte;

        const uint qs = (a_q5_k_p32.data[ib].qs[qsi / 4] >> (b * 4)) & 0x0F0F0F0F;
        const uint qh = ((a_q5_k_p32.data[ib].qh[qhi / 4] >> (iqs / 16)) & 0x01010101) << 4;
        const vec4 q = vec4(unpack8(qs | qh));

        store_a(col, k_pair, FLOAT_TYPEV2(fma(d, q.x, m), fma(d, q.y, m)));
        store_a(col, k_pair + 1, FLOAT_TYPEV2(fma(d, q.z, m), fma(d, q.w, m)));
    } else if (MmTypeA == GGML_TYPE_Q6_K) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 128;                  // 2 values per idx
        const uint iqs = idx % 128;                 // 0..127

        const uint n = iqs / 64;                    // 0,1
        const uint b = ((iqs % 64) / 32) * 4;       // 0,4
        const uint is_b = (iqs % 16) / 8;           // 0,1
        const uint qhshift = ((iqs % 64) / 16) * 2; // 0,2,4,6
        const uint is = 8 * n + qhshift + is_b;     // 0..15
        const uint qsi = n * 32 + (iqs % 32);       // 0..63
        const uint qhi = n * 16 + (iqs % 16);       // 0..31

        const float dscale = float(a_q6_k.data[ib].d) * float(a_q6_k.data[ib].scales[is]);

        const uint ql = (uint(a_q6_k_p16.data[ib].ql[qsi]) >> b) & 0x0F0F;
        const uint qh = (uint(a_q6_k_p16.data[ib].qh[qhi]) >> qhshift) & 0x0303;
        const vec2 q = (vec2(unpack8(ql | (qh << 4)).xy) - 32) * dscale;

        store_a(col, k_pair, FLOAT_TYPEV2(q.x, q.y));
    } else if (MmTypeA == GGML_TYPE_TQ1_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;

        const uint ib  = idx / 128;                        // 2 values per idx
        const uint iqs = (idx % 128) * 2;                  // elem 0,2,4..254

        const float d = float(a_tq1_0.data[ib].d);
        vec2 v;
        for (uint kk = 0u; kk < 2u; ++kk) {
            const uint e = iqs + kk;
            const uint bidx = tq1_0_byte_of(e);
            const uint qbyte = uint(bidx < 48u ? a_tq1_0.data[ib].qs[bidx]
                                               : a_tq1_0.data[ib].qh[bidx - 48u]);
            v[kk] = d * (float(tq1_0_trit(qbyte, tq1_0_digit_of(e))) - 1.0);
        }

        const uint k_pair = row * mm_load_vec_a() / 2;
        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
    } else if (MmTypeA == GGML_TYPE_TQ2_0) {
        const uint idx = pos_a + col * p.stride_a / mm_load_vec_a() + row;

        const uint ib = idx / 128;                         // 2 values per idx
        const uint iqs = (idx % 128) * 2;                  // elem 0,2,4..254

        const uint qsi   = (iqs / 128) * 32 + (iqs % 32);  // byte pair start
        const uint shift = 2 * ((iqs % 128) / 32);         // 0,2,4,6

        const uvec2 qs = uvec2(a_tq2_0.data[ib].qs[qsi], a_tq2_0.data[ib].qs[qsi + 1]);
        const float d = float(a_tq2_0.data[ib].d);

        const vec2 v = d * (vec2((qs >> shift) & 3) - 1.0);

        const uint k_pair = row * mm_load_vec_a() / 2;
        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
    }
#endif
}

#if defined(ACT8_QUANT)
// Prefill-only activation quantization (INT8 with a fixed power-of-two scale: step 1/16,
// range [-7.9, 7.9]). The activation tile is rounded onto that grid before it ever
// reaches shared memory, so the inner product reads coarser values for the whole pass
// while the residual stream and the decode path keep full precision. Chosen with
// GGML_VK_ACT8 at device init, so the same binary can be measured both ways.
vec2 act8_quant(vec2 v) {
    return round(clamp(v, vec2(-7.9375f), vec2(7.9375f)) * 16.0f) * 0.0625f;
}
#define BQ2(v) FLOAT_TYPEV2(act8_quant(vec2(v)))
#define BQ4(v) FLOAT_TYPEV4(act8_quant(vec2((v).xy)), act8_quant(vec2((v).zw)))
#else
#define BQ2(v) (v)
#define BQ4(v) (v)
#endif

#ifdef B_PACKED16
// One staged B slot == one packed f16 pair (see buf_b16 in mul_mm.comp).
#define STORE_B(idx, v) (buf_b16[(idx)] = packHalf2x16(vec2(v)))
#else
#define STORE_B(idx, v) (buf_b[(idx)] = FLOAT_TYPEV2(v))
#endif

#if !defined(MUL_MAT_ID)
void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint idx_n, const uint block, const uint end_k) {
#if LOAD_VEC_B == 8
    if (ALIGNED != 0) {
        // Not supported for b_type bf16 because bf16mat2x4 does not exist
        const uint idx = pos_b + col * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = b_shmem_index(col, row * LOAD_VEC_B / 2);
        const bool valid = ALIGNED != ALIGNED_K_TAIL || block + row * LOAD_VEC_B < end_k;
        FLOAT_TYPEV8 bb = valid ? FLOAT_TYPEV8(data_b[idx]) : FLOAT_TYPEV8(0.0);
        STORE_B(buf_idx + 0, BQ2(bb[0].xy));
        STORE_B(buf_idx + 1, BQ2(bb[0].zw));
        STORE_B(buf_idx + 2, BQ2(bb[1].xy));
        STORE_B(buf_idx + 3, BQ2(bb[1].zw));
        return;
    }
#elif LOAD_VEC_B == 4
    if (ALIGNED != 0) {
        const uint idx = pos_b + col * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = b_shmem_index(col, row * LOAD_VEC_B / 2);
#if defined(DATA_B_BF16)
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_b[idx]));
#else
        const bool valid = ALIGNED != ALIGNED_K_TAIL || block + row * LOAD_VEC_B < end_k;
        FLOAT_TYPEV4 bb = valid ? FLOAT_TYPEV4(data_b[idx]) : FLOAT_TYPEV4(0.0);
#endif
        STORE_B(buf_idx + 0, BQ2(bb.xy));
        STORE_B(buf_idx + 1, BQ2(bb.zw));
        return;
    }
#endif
    const uint idx = pos_b + col * p.stride_b + row * 2;
    const uint buf_idx = b_shmem_index(col, row);
    if (idx_n < p.N && block + row * 2 + 1 < end_k) {
        STORE_B(buf_idx, BQ2(FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                                        TO_FLOAT_TYPE(data_b_scalar[idx + 1]))));
    } else if (idx_n < p.N && block + row * 2 < end_k) {
        STORE_B(buf_idx, BQ2(FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f)));
    } else {
        STORE_B(buf_idx, FLOAT_TYPEV2(0.0f));
    }
}
#else
void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint ic, const uint _ne1, const uint block, const uint end_k) {
#if LOAD_VEC_B == 8
    if (ALIGNED != 0) {
        // Not supported for b_type bf16 because bf16mat2x4 does not exist
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b / LOAD_VEC_B + (row_idx.x % p.ne11) * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = b_shmem_index(col, row * LOAD_VEC_B / 2);
        FLOAT_TYPEV8 bb = FLOAT_TYPEV8(data_b[idx]);
        STORE_B(buf_idx + 0, bb[0].xy);
        STORE_B(buf_idx + 1, bb[0].zw);
        STORE_B(buf_idx + 2, bb[1].xy);
        STORE_B(buf_idx + 3, bb[1].zw);
        return;
    }
#elif LOAD_VEC_B == 4
    if (ALIGNED != 0) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b / LOAD_VEC_B + (row_idx.x % p.ne11) * p.stride_b / LOAD_VEC_B + row;
        const uint buf_idx = b_shmem_index(col, row * LOAD_VEC_B / 2);
#if defined(DATA_B_BF16)
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_b[idx]));
#else
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(data_b[idx]);
#endif
        STORE_B(buf_idx + 0, bb.xy);
        STORE_B(buf_idx + 1, bb.zw);
        return;
    }
#endif
    const uint row_i = ic * BN + col;
    const uint buf_idx = b_shmem_index(col, row);
    if (row_i < _ne1 && block + row * 2 + 1 < end_k) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b + (row_idx.x % p.ne11) * p.stride_b + row * 2;
        STORE_B(buf_idx, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                                        TO_FLOAT_TYPE(data_b_scalar[idx + 1])));
    } else if (row_i < _ne1 && block + row * 2 < end_k) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b + (row_idx.x % p.ne11) * p.stride_b + row * 2;
        STORE_B(buf_idx, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f));
    } else {
        STORE_B(buf_idx, FLOAT_TYPEV2(0.0f));
    }
}
#endif
